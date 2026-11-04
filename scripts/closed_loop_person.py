r"""Closed-loop test on the PERSON task: always-PC vs always-BP vs hybrid, with damage episodes. numpy only.

Same design as the MNIST feasibility test (experiments/mnist_closed_loop), now on real COCO val2017 photos:
  Head      : 256 -> 64 (tanh) -> 2, no bias, 0.5*||onehot - out||^2, SGD (same as server/azure_server.py), shared by every strategy
  Pretrain  : BP on clean TRAIN features (1200 photos), then deployed on a stream built from held-out VAL+TEST photos (800)
  Stream    : 250 steps of 8 photos; damage episodes at steps 50-99 and 150-199 (one damage type and severity per scenario)
  Strategies: frozen | pc (local) | bp (cloud) | hybrid (label-free PC free energy, hysteresis) | hybrid_lab (output-error signal, needs labels) | oracle
  Signals   : label-free = free energy of a small generative PC layer (256-64) fitted on clean train features, windowed over 5 steps
              (the signal of the real-data pilot); labelled = 0.5*||t-y||^2 of the head, only usable when labels arrive
  Cost      : COUNTED, not assumed: multiply-accumulates on the edge (incl. the detector) and bytes sent/received (features fp16,
              weights fp16 synced every 5 BP steps and at each switch). Energy = MACs*e_mac + bytes*e_byte, swept over e_byte/e_mac.
              The YOLO forward pass is identical for all strategies and therefore left out.
  Labels    : assumed to be revealed after each prediction (test-then-train) -- a limitation to state in the thesis.
Usage (project root):
  python scripts\closed_loop_person.py --clean logs\val2017_person.npz --damaged logs\val2017_person_damaged.npz --out logs\closed_loop
Options: --T 20 --lr 0.01 --seeds 5 --kinds noise,blur,dark,fog --sevs 3,5
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

H, K_OUT, D = 64, 2, 256
N_PARAMS = D * H + H * K_OUT
STEPS, B = 250, 8
EPISODES = [(50, 100), (150, 200)]
STRATS = ["frozen", "pc", "bp", "hybrid", "hybrid_lab", "oracle"]

# ------------------------------------------------------------ head and learning rules
def init(rng): return [rng.normal(0, 1 / np.sqrt(D), (H, D)), rng.normal(0, 1 / np.sqrt(H), (K_OUT, H))]
def forward(W, x): h = np.tanh(x @ W[0].T); return h, h @ W[1].T
def bp_step(W, x, t, lr):
    h, y = forward(W, x); n = len(x); d2 = y - t; d1 = (d2 @ W[1]) * (1 - h ** 2)
    W[1] -= lr * d2.T @ h / n; W[0] -= lr * d1.T @ x / n
def pc_step(W, x, t, lr, T, eta):
    n = len(x); mu1 = x @ W[0].T; x1 = mu1.copy()
    for _ in range(T):
        f = np.tanh(x1); e2 = t - f @ W[1].T; e1 = x1 - mu1
        x1 += eta * (-e1 + (1 - f ** 2) * (e2 @ W[1]))
    f = np.tanh(x1); e2 = t - f @ W[1].T; e1 = x1 - mu1
    W[1] += lr * e2.T @ f / n; W[0] += lr * e1.T @ x / n
def F0(y, t): return 0.5 * np.mean(np.sum((t - y) ** 2, axis=1))

# ------------------------------------------------------------ label-free detector (generative PC layer, as in extract_real_features.py)
class PCLayer:
    def __init__(self, d=D, k=64, K=5, eta_z=0.3, lam=0.02, seed=0):
        self.W = np.random.default_rng(seed).standard_normal((d, k)) / np.sqrt(d); self.K, self.eta_z, self.lam = K, eta_z, lam
    def infer(self, X):                                    # batch version of the same relaxation
        Z = np.zeros((len(X), self.W.shape[1]))
        for _ in range(self.K): Z = Z + self.eta_z * ((X - Z @ self.W.T) @ self.W - self.lam * Z)
        return X - Z @ self.W.T
    def fit(self, X, epochs=30, eta_w=0.005, seed=0):
        r = np.random.default_rng(seed)
        for _ in range(epochs):
            for i in r.permutation(len(X)):
                x = X[i:i + 1]; z = np.zeros((1, self.W.shape[1]))
                for _ in range(20): z = z + self.eta_z * ((x - z @ self.W.T) @ self.W - self.lam * z)
                self.W += eta_w * np.outer((x - z @ self.W.T)[0], z[0]) / np.sqrt(D)
                self.W /= np.maximum(1.0, np.linalg.norm(self.W, axis=0, keepdims=True))
    def free_energy(self, X): e = self.infer(X); return 0.5 * np.sum(e ** 2, axis=1)

MACS_FWD = D * H + H * K_OUT
def macs_pc_extra(T): return T * 4 * H + D * H + H * K_OUT
MACS_DET = 5 * 2 * D * 64                                   # K=5 relaxation steps, two matvecs each

def episode_of(s, kind):
    return kind if any(a <= s < b for a, b in EPISODES) else None

def run(name, W0, order, feats, sig, y, kind, sev, cfg, seed):
    W = [w.copy() for w in W0]; Wc = [w.copy() for w in W0]
    state, hold, prev = 0, 0, 0; up = down = macs = 0; since = 0; mu = sd = None
    hist_free, hist_lab, rec = [], [], []
    for s in range(STEPS):
        idx = order[(s * B) % len(order):(s * B) % len(order) + B]
        if len(idx) < B: idx = np.concatenate([idx, order[:B - len(idx)]])
        ep = episode_of(s, kind); key = f"{kind}_{sev}" if ep else "clean"
        x = feats[key][idx]; t = np.eye(K_OUT)[y[idx]]
        _, out = forward(W, x); acc = float(np.mean(out.argmax(1) == y[idx]))
        hist_lab.append(F0(out, t)); hist_free.append(float(sig[key][idx[:cfg["det_k"]]].mean())); macs += B * MACS_FWD
        if name in ("hybrid",): macs += cfg["det_k"] * MACS_DET
        wl = float(np.mean(hist_lab[-cfg["win"]:])); wf = float(np.mean(hist_free[-cfg["win"]:]))
        if s == cfg["cal"]:
            k = cfg["win"]; cf = np.convolve(hist_free[:cfg["cal"]], np.ones(k) / k, "valid"); cl = np.convolve(hist_lab[:cfg["cal"]], np.ones(k) / k, "valid")
            mu = {"free": cf.mean(), "lab": cl.mean()}; sd = {"free": cf.std() + 1e-9, "lab": cl.std() + 1e-9}
        if name in ("frozen", "pc"): state = 0
        elif name == "bp": state = 1
        elif name == "oracle": state = 1 if ep else 0
        elif mu is not None:
            sg = "free" if name == "hybrid" else "lab"; w = wf if sg == "free" else wl
            if state == 0 and w > mu[sg] + cfg["k_up"] * sd[sg]: state, hold = 1, 0
            elif state == 1:
                hold += 1
                if hold >= cfg["min_hold"] and w < mu[sg] + cfg["k_lo"] * sd[sg]: state = 0
        if state == 1 and prev == 0: Wc = [w.copy() for w in W]; up += 2 * N_PARAMS; since = 0
        if state == 0 and prev == 1: W = [w.copy() for w in Wc]; down += 2 * N_PARAMS
        prev = state
        if name == "frozen": pass
        elif state == 0: pc_step(W, x, t, cfg["lr"], cfg["T"], cfg["eta"]); macs += B * macs_pc_extra(cfg["T"])
        else:
            bp_step(Wc, x, t, cfg["lr"]); up += B * (2 * D + 1); since += 1
            if since >= cfg["sync_every"]: W = [w.copy() for w in Wc]; down += 2 * N_PARAMS; since = 0
        rec.append((acc, wf, wl, state, ep))
    return (W if state == 0 else Wc), rec, dict(macs=macs, up=up, down=down)

def auroc(score, pos):
    s = np.asarray(score); p = np.asarray(pos, bool); n1, n0 = p.sum(), (~p).sum()
    if n1 == 0 or n0 == 0: return float("nan")
    r = np.argsort(np.argsort(s)) + 1; return float((r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def summarize(rec, final_acc, cost):
    acc = np.array([r[0] for r in rec]); st = np.array([r[3] for r in rec]); epm = np.array([r[4] is not None for r in rec])
    recm = np.zeros(len(rec), bool)
    for a, b in EPISODES: recm[b:b + 50] = True
    recm &= ~epm
    calm = ~epm; delays = []
    for a, b in EPISODES:
        hit = np.where(st[a:b] == 1)[0]; delays.append(int(hit[0]) if len(hit) else None)
    trans = np.zeros(len(rec), bool)
    for a, b in EPISODES: trans[a:a + 5] = True; trans[b:b + 5] = True
    sel = ~trans
    return dict(acc_all=float(acc.mean()), acc_drift=float(acc[epm].mean()), acc_recovery=float(acc[recm].mean()), acc_calm=float(acc[calm].mean()),
                retention_train=final_acc, bp_steps=int(st.sum()), bp_in_calm=int(st[calm].sum()), switches=int(np.abs(np.diff(st)).sum()),
                detect_delay=delays, auroc_free=auroc(np.array([r[1] for r in rec])[sel], epm[sel]), auroc_lab=auroc(np.array([r[2] for r in rec])[sel], epm[sel]), **cost)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="logs/val2017_person.npz"); ap.add_argument("--damaged", default="logs/val2017_person_damaged.npz")
    ap.add_argument("--out", default="logs/closed_loop"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--T", type=int, default=20); ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--kinds", default="noise,blur,dark,fog"); ap.add_argument("--sevs", default="3,5")
    ap.add_argument("--det-samples", type=int, default=B, help="photos per step the label-free detector looks at (cost scales with it)")
    ap.add_argument("--pre-epochs", type=int, default=30); ap.add_argument("--pre-lr", type=float, default=0.02)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = dict(win=5, cal=30, k_up=3.0, k_lo=1.0, min_hold=10, lr=a.lr, T=a.T, eta=0.1, sync_every=5, det_k=a.det_samples)
    c = np.load(a.clean, allow_pickle=False); dm = np.load(a.damaged, allow_pickle=False)
    Xc, yc, spc = c["feature"].astype(np.float64), c["label"].astype(int), c["split"]
    tr = np.where(spc == "train")[0]; mu_f, sd_f = Xc[tr].mean(0), Xc[tr].std(0) + 1e-6
    names = {str(n): i for i, n in enumerate(dm["image"])}; y = dm["label"].astype(int)
    kinds, sevs = a.kinds.split(","), [int(s) for s in a.sevs.split(",")]
    raw = {k: dm[k].astype(np.float64) for k in dm.files if k == "clean" or k.rsplit("_", 1)[0] in kinds}
    feats = {k: (v - mu_f) / sd_f for k, v in raw.items()}
    print("training the label-free detector (generative PC layer) on clean train features ...")
    det = PCLayer(); det.fit((Xc[tr] - mu_f) / sd_f)
    sig = {k: det.free_energy(v) for k, v in feats.items()}
    print(f"detector free energy (mean): clean {sig['clean'].mean():.2f}  " + "  ".join(f'{k} {v.mean():.2f}' for k, v in sig.items() if k != "clean"))
    results = {}; curves = {}
    for seed in range(a.seeds):
        rng = np.random.default_rng(100 + seed)
        W0 = init(rng); Yt = np.eye(K_OUT)[yc[tr]]; Xt = (Xc[tr] - mu_f) / sd_f
        for _ in range(a.pre_epochs):                                   # offline BP pretraining on clean train photos
            for i in rng.permutation(len(tr)): bp_step(W0, Xt[i:i + 1], Yt[i:i + 1], a.pre_lr)
        pre = float(np.mean(forward(W0, feats["clean"])[1].argmax(1) == y)); pre_tr = float(np.mean(forward(W0, Xt)[1].argmax(1) == yc[tr]))
        for kind in kinds:
            for sev in sevs:
                order = np.random.default_rng(500 + seed).permutation(len(y))
                for s in STRATS:
                    Wf, rec, cost = run(s, W0, order, feats, sig, y, kind, sev, cfg, seed)
                    r = summarize(rec, float(np.mean(forward(Wf, Xt)[1].argmax(1) == yc[tr])), cost); r["pretrain_clean"] = pre; r["pretrain_train"] = pre_tr
                    results.setdefault(f"{kind}_{sev}", {}).setdefault(s, []).append(r)
                    if seed == 0: curves.setdefault(f"{kind}_{sev}", {})[s] = dict(acc=[x[0] for x in rec], wf=[x[1] for x in rec], wl=[x[2] for x in rec], state=[x[3] for x in rec])
        print(f"seed {seed} done (pretrained head, clean accuracy on the stream photos: {pre:.3f})")
    json.dump(dict(cfg=cfg, episodes=EPISODES, steps=STEPS, batch=B, results=results, seed0_curves=curves), open(out / "results.json", "w"))
    M = lambda sc, s, k: float(np.mean([r[k] for r in results[sc][s]]))
    print("\nacc during damage  (mean over seeds)           frozen    pc     bp   hybrid hyb_lab oracle | detect delay (hybrid) | bp steps in calm")
    for sc in results:
        print(f"  {sc:9s}", *[f"{M(sc, s, 'acc_drift'):7.3f}" for s in STRATS], "|", [r["detect_delay"] for r in results[sc]["hybrid"]][:2], "|", f"{M(sc, 'hybrid', 'bp_in_calm'):.0f}")
    allsc = list(results)
    print("\nOVERALL (mean over scenarios and seeds)  | retention = clean accuracy on the pretraining photos after the stream (forgetting check)")
    print("strategy     acc_drift  acc_recov  retention  bp_steps  switches   MACs/1e6   KB up   KB down")
    for s in STRATS:
        g = lambda k: float(np.mean([M(sc, s, k) for sc in allsc]))
        print(f"{s:10s}   {g('acc_drift'):.3f}      {g('acc_recovery'):.3f}      {g('retention_train'):.3f}       {g('bp_steps'):5.0f}     {g('switches'):4.1f}     {g('macs')/1e6:8.1f}   {g('up')/1e3:6.0f}  {g('down')/1e3:6.0f}")
    print("detector AUROC (windowed, damaged vs clean steps):  label-free", f"{np.mean([M(sc, 'hybrid', 'auroc_free') for sc in allsc]):.3f}", " labelled", f"{np.mean([M(sc, 'hybrid_lab', 'auroc_lab') for sc in allsc]):.3f}")
    ratios = np.logspace(0, 3, 61); E = {s: [np.mean([np.mean([r["macs"] * 1e-9 + (r["up"] + r["down"]) * 1e-9 * q for r in results[sc][s]]) for sc in allsc]) * 1e3 for q in ratios] for s in STRATS}
    json.dump(dict(ratios=ratios.tolist(), E_mJ=E, e_mac=1e-9), open(out / "energy_sweep.json", "w"))
    def cross(s1, s2):
        d = np.array(E[s1]) - np.array(E[s2]); i = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]; return float(ratios[i[0]]) if len(i) else None
    print("break-even e_byte/e_mac:  pc=bp", cross("pc", "bp"), "| hybrid=pc", cross("hybrid", "pc"), "| hybrid=bp", cross("hybrid", "bp"), "| hybrid_lab=pc", cross("hybrid_lab", "pc"))
    cols = dict(frozen="#888", pc="#1f77b4", bp="#d62728", hybrid="#2ca02c", hybrid_lab="#17becf", oracle="#9467bd")
    show = "fog_5" if "fog_5" in curves else next(iter(curves)); cv = curves[show]; sm = lambda v, n=5: np.convolve(v, np.ones(n) / n, "same")
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    for s in ["frozen", "pc", "bp", "hybrid"]: ax[0].plot(sm(cv[s]["acc"]), label=s, color=cols[s])
    for a0, b0 in EPISODES: ax[0].axvspan(a0, b0, color="k", alpha=.07)
    ax[0].set_title(f"Person task, damage '{show}' (seed 0)"); ax[0].set_xlabel("step"); ax[0].set_ylabel("prequential accuracy (5-step mean)"); ax[0].legend(fontsize=8)
    ax[1].plot(cv["hybrid"]["wf"], "k", label="windowed free energy (label-free)"); ax[1].plot(np.array(cv["hybrid"]["state"]) * max(cv["hybrid"]["wf"]) * .9, color=cols["hybrid"], alpha=.6, label="mode (high = BP)")
    for a0, b0 in EPISODES: ax[1].axvspan(a0, b0, color="k", alpha=.07)
    ax[1].set_title("Hybrid controller"); ax[1].set_xlabel("step"); ax[1].legend(fontsize=8)
    for s in STRATS: ax[2].plot(ratios, E[s], label=s, color=cols[s])
    ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel("e_byte / e_mac"); ax[2].set_ylabel("edge energy per stream (mJ, e_mac = 1 nJ)"); ax[2].set_title("Energy vs assumed cost ratio"); ax[2].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(out / "closed_loop_person.png", dpi=150); print("saved", out)
if __name__ == "__main__": main()