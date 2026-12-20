#!/usr/bin/env python3
"""Closed-loop feasibility test of PC/BP selection on MNIST (numpy only).

One shared network (784-H-10, tanh hidden, no bias) is pretrained offline with BP and
then deployed on a stream with drift episodes. Strategies:
  frozen   : no adaptation (forward only)
  pc       : local predictive-coding update every step
  bp       : cloud backpropagation update every step
  hybrid   : PC by default, BP when the windowed free energy crosses a hysteresis band
  oracle   : like hybrid but BP exactly during drift episodes (upper bound on detection)
  periodic_<d> (with --periodic): blind switcher, BP during the first round(d*P) steps of every P = 20 steps (RQ3 baseline)
Edge cost is COUNTED (multiply-accumulates, bytes sent/received), not assumed in joules;
energy is then computed for any ratio e_byte/e_mac (sensitivity analysis).
Labels are assumed available after each prediction (prequential test-then-train).
"""
import argparse, json, struct, gzip
from pathlib import Path
import numpy as np
from scipy.ndimage import rotate

def load_idx(path):
    with open(path, 'rb') as f:
        data = f.read()
    magic = struct.unpack('>I', data[:4])[0]
    nd = magic & 0xFF
    shape = struct.unpack('>' + 'I'*nd, data[4:4+4*nd])
    return np.frombuffer(data, dtype=np.uint8, offset=4+4*nd).reshape(shape)

MEAN, STD = 0.1307, 0.3081
def prep(x01):                      # x01: (B,28,28) in [0,1] -> standardised (B,784)
    return ((x01.reshape(len(x01), -1) - MEAN) / STD)

# ---------------- corruptions (applied on raw [0,1] pixels) ----------------
def corrupt(kind, x01, rng):
    if kind == 'noise':
        return np.clip(x01 + rng.normal(0, 0.5, x01.shape), 0, 1)
    if kind == 'mask':
        return x01 * (rng.random(x01.shape) > 0.5)
    if kind == 'rotate':
        return np.stack([rotate(im, 40, reshape=False, order=1, mode='constant') for im in x01])
    return x01

# ---------------- network + learning rules ----------------
H = 64
def init(rng):
    return [rng.normal(0, 1/np.sqrt(784), (H, 784)), rng.normal(0, 1/np.sqrt(H), (10, H))]

def forward(W, x):
    h = np.tanh(x @ W[0].T)
    return h, h @ W[1].T

def bp_step(W, x, t, lr):
    h, y = forward(W, x); B = len(x)
    d2 = y - t
    d1 = (d2 @ W[1]) * (1 - h**2)
    W[1] -= lr * d2.T @ h / B
    W[0] -= lr * d1.T @ x / B

def pc_step(W, x, t, lr, T, eta):
    B = len(x)
    mu1 = x @ W[0].T
    x1 = mu1.copy()
    for _ in range(T):
        f = np.tanh(x1)
        e2 = t - f @ W[1].T                    # output clamped to target
        e1 = x1 - mu1
        x1 += eta * (-e1 + (1 - f**2) * (e2 @ W[1]))
    f = np.tanh(x1); e2 = t - f @ W[1].T; e1 = x1 - mu1
    W[1] += lr * e2.T @ f / B
    W[0] += lr * e1.T @ x / B

def free_energy0(y, t):                       # F at the feed-forward state (hidden error = 0)
    return 0.5 * np.mean(np.sum((t - y)**2, axis=1))

# ---------------- cost counting (edge side) ----------------
def macs_forward(): return 784*H + 10*H
def macs_pc_extra(T): return T*20*H + 794*H   # relaxation + local updates, per sample
N_PARAMS = 784*H + 10*H

# ---------------- stream ----------------
EPISODES = [(100, 200, 'noise'), (300, 400, 'mask'), (500, 600, 'rotate')]
def episode_of(step):
    for a, b, k in EPISODES:
        if a <= step < b: return k
    return None

def run_strategy(name, W0, stream_idx, Xtr, ytr, rng_seed, cfg):
    rng = np.random.default_rng(rng_seed)
    W = [w.copy() for w in W0]      # edge copy
    Wc = [w.copy() for w in W0]     # cloud copy (used only in BP mode)
    B, steps = cfg['B'], cfg['steps']
    state, hold, calm = 0, 0, 0      # 0 = PC/local, 1 = BP/cloud
    Fhist, rec = [], []
    mu = sd = None
    up = down = macs = 0
    bp_since_sync = 0
    prev_state = 0
    for s in range(steps):
        idx = stream_idx[s*B:(s+1)*B]
        ep = episode_of(s)
        x01 = Xtr[idx].astype(np.float64)/255.0
        x01 = corrupt(ep, x01, rng) if ep else x01
        x = prep(x01); t = np.eye(10)[ytr[idx]]
        _, y = forward(W, x)
        acc = float(np.mean(y.argmax(1) == ytr[idx]))
        F = free_energy0(y, t); Fhist.append(F)
        macs += B*macs_forward()                       # inference on edge, all strategies
        win = float(np.mean(Fhist[-cfg['win']:]))
        # ---- calibration of calm statistics (first cal steps, clean) ----
        if s == cfg['cal']:
            w = np.convolve(Fhist[:cfg['cal']], np.ones(cfg['win'])/cfg['win'], mode='valid')
            mu, sd = float(w.mean()), float(w.std() + 1e-9)
        # ---- decision ----
        if name == 'frozen': state = 0
        elif name == 'pc': state = 0
        elif name == 'bp': state = 1
        elif name == 'oracle': state = 1 if ep else 0
        elif name.startswith('periodic_'):
            P = cfg['period']; state = int(((s + cfg['phase']) % P) < round(float(name.split('_')[1]) * P))
        elif name == 'hybrid' and mu is not None:
            up_thr, lo_thr = mu + cfg['k_up']*sd, mu + cfg['k_lo']*sd
            if state == 0 and win > up_thr:
                state, hold = 1, 0
            elif state == 1:
                hold += 1
                if hold >= cfg['min_hold'] and win < lo_thr: state = 0
        # ---- state transfer costs ----
        if state == 1 and prev_state == 0:             # PC->BP: upload weights (fp16)
            Wc = [w.copy() for w in W]; up += 2*N_PARAMS; bp_since_sync = 0
        if state == 0 and prev_state == 1:             # BP->PC: final sync down
            W = [w.copy() for w in Wc]; down += 2*N_PARAMS
        prev_state = state
        # ---- learning ----
        if name == 'frozen':
            pass
        elif state == 0:
            pc_step(W, x, t, cfg['lr'], cfg['T'], cfg['eta'])
            macs += B*macs_pc_extra(cfg['T'])
        else:
            bp_step(Wc, x, t, cfg['lr'])
            up += B*784 + B                              # uint8 image + label
            bp_since_sync += 1
            if bp_since_sync >= cfg['sync_every']:       # edge receives updated weights (fp16)
                W = [w.copy() for w in Wc]; down += 2*N_PARAMS; bp_since_sync = 0
        rec.append((acc, F, win, state, ep))
    if state == 1 or prev_state == 1:
        pass
    return W if state == 0 else Wc, rec, dict(macs=macs, up=up, down=down)

def evaluate_clean(W, X, y):
    _, out = forward(W, prep(X.astype(np.float64)/255.0))
    return float(np.mean(out.argmax(1) == y))

def summarize(rec, final_acc, cost):
    acc = np.array([r[0] for r in rec]); st = np.array([r[3] for r in rec])
    ep = [r[4] for r in rec]
    in_ep = np.array([e is not None for e in ep])
    # recovery windows: 100 steps after each episode
    rec_mask = np.zeros(len(rec), bool)
    for a, b, _ in EPISODES: rec_mask[b:b+100] = True
    calm_mask = ~in_ep
    delays = []
    for a, b, _ in EPISODES:
        hit = np.where(st[a:b] == 1)[0]
        delays.append(int(hit[0]) if len(hit) else None)
    return dict(acc_all=float(acc.mean()), acc_drift=float(acc[in_ep].mean()),
                acc_recovery=float(acc[rec_mask].mean()), acc_calm=float(acc[calm_mask].mean()),
                final_clean_test=final_acc, bp_steps=int(st.sum()),
                bp_steps_in_calm=int(st[calm_mask].sum()),
                switches=int(np.abs(np.diff(st)).sum()), detect_delay=delays, **cost)

def energy(cost, e_mac, e_byte):
    return cost['macs']*e_mac + (cost['up'] + cost['down'])*e_byte

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/MNIST/raw'); ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--out', default='results'); ap.add_argument('--T', type=int, default=20); ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--periodic', action='store_true', help='add blind periodic switchers at duty cycles 0.1-0.8 (RQ3)'); a = ap.parse_args()
    d = Path(a.data)
    Xtr = load_idx(d/'train-images-idx3-ubyte'); ytr = load_idx(d/'train-labels-idx1-ubyte')
    Xte = load_idx(d/'t10k-images-idx3-ubyte');  yte = load_idx(d/'t10k-labels-idx1-ubyte')
    cfg = dict(B=48, steps=800, cal=50, win=5, k_up=3.0, k_lo=1.0, min_hold=10,
               lr=a.lr, T=a.T, eta=0.1, sync_every=5, pre_steps=1500, pre_lr=0.02, period=20, phase=0)
    strategies = ['frozen', 'pc', 'bp', 'hybrid', 'oracle'] + ([f'periodic_{d:g}' for d in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8)] if a.periodic else [])
    out = {s: [] for s in strategies}; Fcurves = {}
    for seed in range(a.seeds):
        rng = np.random.default_rng(1000+seed)
        perm = rng.permutation(60000); pre_idx, stream_idx = perm[:20000], perm[20000:]
        W0 = init(rng)
        for k in range(cfg['pre_steps']):                 # offline BP pretraining (clean)
            idx = pre_idx[(k*64) % 19900:(k*64) % 19900+64]
            bp_step(W0, prep(Xtr[idx]/255.0), np.eye(10)[ytr[idx]], cfg['pre_lr'])
        pre_acc = evaluate_clean(W0, Xte[:2000], yte[:2000]); cfg['phase'] = int(np.random.default_rng(900 + seed).integers(cfg['period']))
        for s in strategies:
            Wf, rec, cost = run_strategy(s, W0, stream_idx, Xtr, ytr, 5000+seed, cfg)
            r = summarize(rec, evaluate_clean(Wf, Xte[:2000], yte[:2000]), cost)
            r['pretrain_clean_test'] = pre_acc
            out[s].append(r)
            if seed == 0: Fcurves[s] = dict(acc=[x[0] for x in rec], win=[x[2] for x in rec], state=[x[3] for x in rec])
        print('seed', seed, 'pretrain acc', round(pre_acc, 3),
              {s: round(out[s][-1]['acc_all'], 3) for s in strategies})
    Path(a.out).mkdir(exist_ok=True)
    json.dump(dict(cfg=cfg, episodes=EPISODES, results=out, seed0_curves=Fcurves), open(Path(a.out)/'results.json', 'w'))
    # ---- summary table ----
    def ms(key, s): v = [r[key] for r in out[s]]; return np.mean(v), np.std(v)
    print('\nstrategy  acc_all  acc_drift acc_recov  final_clean  bp_steps  calm_bp  switches')
    for s in strategies:
        print(f"{s:8s}", *[f"{ms(k, s)[0]:.3f}±{ms(k, s)[1]:.3f}" for k in ['acc_all', 'acc_drift', 'acc_recovery', 'final_clean_test']],
              f"{ms('bp_steps', s)[0]:.0f}", f"{ms('bp_steps_in_calm', s)[0]:.1f}", f"{ms('switches', s)[0]:.1f}")
    print('detect delay (seed-wise, per episode):', [r['detect_delay'] for r in out['hybrid']])
    for s in strategies:
        c = out[s][0]; print(s, 'MACs %.2e  up %.2e B  down %.2e B' % (c['macs'], c['up'], c['down']))
    # ---- energy sensitivity ----
    ratios = np.logspace(0, 3, 61); e_mac = 1e-9
    E = {s: [np.mean([energy(r, e_mac, e_mac*q) for r in out[s]]) for q in ratios] for s in strategies}
    json.dump(dict(ratios=ratios.tolist(), E=E, e_mac=e_mac), open(Path(a.out)/'energy_sweep.json', 'w'))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    cols = dict(frozen='#888', pc='#1f77b4', bp='#d62728', hybrid='#2ca02c', oracle='#9467bd')
    sm = lambda v, n=10: np.convolve(v, np.ones(n)/n, mode='same')
    for s in ['frozen', 'pc', 'bp', 'hybrid']: ax[0].plot(sm(Fcurves[s]['acc']), label=s, color=cols[s])
    for a0, b0, k in EPISODES: ax[0].axvspan(a0, b0, color='k', alpha=0.07); ax[0].text(a0+3, 0.36, k, fontsize=8)
    ax[0].set_xlabel('step'); ax[0].set_ylabel('prequential accuracy (10-step mean)'); ax[0].set_title('Accuracy on the drifting stream (seed 0)'); ax[0].legend(fontsize=8)
    ax[1].plot(Fcurves['hybrid']['win'], color='k', label='windowed free energy')
    ax[1].plot(np.array(Fcurves['hybrid']['state'])*max(Fcurves['hybrid']['win'])*0.9, color=cols['hybrid'], alpha=.6, label='mode (high = BP)')
    for a0, b0, k in EPISODES: ax[1].axvspan(a0, b0, color='k', alpha=0.07)
    ax[1].set_xlabel('step'); ax[1].set_title('Hybrid controller (seed 0)'); ax[1].legend(fontsize=8)
    for s in strategies: ax[2].plot(ratios, np.array(E[s])*1e3, label=s, color=cols.get(s, '#bbbbbb'), lw=1 if s not in cols else 1.5)
    ax[2].set_xscale('log'); ax[2].set_yscale('log'); ax[2].set_xlabel('e_byte / e_mac (energy of moving 1 byte relative to 1 MAC)')
    ax[2].set_ylabel('edge energy for the stream (mJ, with e_mac = 1 nJ)'); ax[2].set_title('Energy vs. assumed cost ratio'); ax[2].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(Path(a.out)/'closed_loop_mnist.png', dpi=150)
    # break-even ratios
    def cross(s1, s2):
        d = np.array(E[s1]) - np.array(E[s2]); i = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]
        return float(ratios[i[0]]) if len(i) else None
    print('break-even e_byte/e_mac  hybrid=pc:', cross('hybrid', 'pc'), ' hybrid=bp:', cross('hybrid', 'bp'), ' pc=bp:', cross('pc', 'bp'))
if __name__ == '__main__': main()
