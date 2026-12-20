r"""RQ3 on the PERSON task: does the free-energy controller beat a blind switcher that uses the cloud just as often?

Same stream, head, pretraining, learning rules and cost counting as scripts/closed_loop_person.py (imported from there).
New strategies, all label-free and blind to the scene:
  periodic(d)  : cloud BP during the first round(d*P) steps of every period of P steps, local PC otherwise (phase random per seed)
  random(d)    : each step is a cloud BP step with probability d, in runs of at least min_hold steps (like the controller)
The duty cycle d is swept from 0 (always-PC) to 1 (always-BP), which draws each switcher's energy-vs-accuracy curve.
The controllers (hybrid = label-free PC free energy, hybrid_maha = label-free Mahalanobis distance of the feature,
hybrid_shift = label-free window mean-shift test of the feature (best signal of RQ1), hybrid_lab = output error, needs labels)
and the oracle are single points.
RQ3 holds if a controller point lies ABOVE the switchers' curves: more accuracy at the same energy.

Energy uses the Raspberry Pi 5 measurements (docs/ENERGY_MODEL.md, section 8): e_mac = 20.86 nJ per MAC, and the camera's cost of
one cloud byte as measured on Wi-Fi (effective rho = e_byte / e_mac = 59). The ratio is also swept, as before.

Usage (project root):
  python scripts/periodic_switcher_person.py --damaged logs/val2017_person_damaged.npz --out logs/periodic_switcher
"""
import argparse, importlib.util, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("clp", ROOT / "scripts" / "closed_loop_person.py")
clp = importlib.util.module_from_spec(spec); spec.loader.exec_module(clp)
B, K_OUT, N_PARAMS, STEPS, EPISODES = clp.B, clp.K_OUT, clp.N_PARAMS, clp.STEPS, clp.EPISODES
E_MAC = 20.86e-9                      # J per MAC, measured (Pi 5, PC step at T = 20)
RHO_MEASURED = 59.0                   # camera cost of one cloud byte / one MAC, measured on Wi-Fi (Ethernet: 56)


def run_schedule(W0, order, feats, y, kind, sev, cfg, sched):
    """One stream with a fixed BP/PC schedule (1 = cloud BP step). Cost counting identical to clp.run."""
    W = [w.copy() for w in W0]; Wc = [w.copy() for w in W0]
    prev = 0; up = down = macs = 0; since = 0; rec = []
    for s in range(STEPS):
        idx = order[(s * B) % len(order):(s * B) % len(order) + B]
        if len(idx) < B: idx = np.concatenate([idx, order[:B - len(idx)]])
        ep = clp.episode_of(s, kind); key = f"{kind}_{sev}" if ep else "clean"
        x = feats[key][idx]; t = np.eye(K_OUT)[y[idx]]
        _, out = clp.forward(W, x); acc = float(np.mean(out.argmax(1) == y[idx])); macs += B * clp.MACS_FWD
        state = int(sched[s])
        if state == 1 and prev == 0: Wc = [w.copy() for w in W]; up += 2 * N_PARAMS; since = 0
        if state == 0 and prev == 1: W = [w.copy() for w in Wc]; down += 2 * N_PARAMS
        prev = state
        if state == 0: clp.pc_step(W, x, t, cfg["lr"], cfg["T"], cfg["eta"]); macs += B * clp.macs_pc_extra(cfg["T"])
        else:
            clp.bp_step(Wc, x, t, cfg["lr"]); up += B * (2 * clp.D + 1); since += 1
            if since >= cfg["sync_every"]: W = [w.copy() for w in Wc]; down += 2 * N_PARAMS; since = 0
        rec.append((acc, 0.0, 0.0, state, ep))
    return (W if prev == 0 else Wc), rec, dict(macs=macs, up=up, down=down)


def run_shift(W0, order, feats, y, kind, sev, cfg, Cinv, m0):
    """Controller with the window mean-shift trigger (RQ1): T^2 of the mean feature of the last `win` steps
    (win*B photos) against the clean train mean, same hysteresis and calibration as clp.run. Cost per step:
    B*D additions for the running mean + one D x D quadratic form."""
    W = [w.copy() for w in W0]; Wc = [w.copy() for w in W0]
    state, hold, prev = 0, 0, 0; up = down = macs = 0; since = 0; mu = sd = None; hist, sums, rec = [], [], []
    for s in range(STEPS):
        idx = order[(s * B) % len(order):(s * B) % len(order) + B]
        if len(idx) < B: idx = np.concatenate([idx, order[:B - len(idx)]])
        ep = clp.episode_of(s, kind); key = f"{kind}_{sev}" if ep else "clean"
        x = feats[key][idx]; t = np.eye(K_OUT)[y[idx]]
        _, out = clp.forward(W, x); acc = float(np.mean(out.argmax(1) == y[idx])); macs += B * clp.MACS_FWD
        sums.append(x.sum(0)); n = min(len(sums), cfg["win"]); d = np.sum(sums[-n:], 0) / (n * B) - m0
        w = float(d @ Cinv @ d) * n * B; hist.append(w); macs += B * clp.D + clp.D * clp.D + clp.D
        if s == cfg["cal"]:
            cf = np.array(hist[cfg["win"]:cfg["cal"]]); mu, sd = cf.mean(), cf.std() + 1e-9
        if mu is not None:
            if state == 0 and w > mu + cfg["k_up"] * sd: state, hold = 1, 0
            elif state == 1:
                hold += 1
                if hold >= cfg["min_hold"] and w < mu + cfg["k_lo"] * sd: state = 0
        if state == 1 and prev == 0: Wc = [w_.copy() for w_ in W]; up += 2 * N_PARAMS; since = 0
        if state == 0 and prev == 1: W = [w_.copy() for w_ in Wc]; down += 2 * N_PARAMS
        prev = state
        if state == 0: clp.pc_step(W, x, t, cfg["lr"], cfg["T"], cfg["eta"]); macs += B * clp.macs_pc_extra(cfg["T"])
        else:
            clp.bp_step(Wc, x, t, cfg["lr"]); up += B * (2 * clp.D + 1); since += 1
            if since >= cfg["sync_every"]: W = [w_.copy() for w_ in Wc]; down += 2 * N_PARAMS; since = 0
        rec.append((acc, w, 0.0, state, ep))
    return (W if state == 0 else Wc), rec, dict(macs=macs, up=up, down=down)


def periodic(d, P, phase):
    on = int(round(d * P)); return np.array([((s + phase) % P) < on for s in range(STEPS)], int)


def random_runs(d, hold, rng):
    """Blocks of `hold` steps, each block BP with probability d (same minimum run length as the controller)."""
    nb = -(-STEPS // hold); return np.repeat(rng.random(nb) < d, hold)[:STEPS].astype(int)


def energy_J(r, rho, e_mac=E_MAC): return r["macs"] * e_mac + (r["up"] + r["down"]) * rho * e_mac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="logs/val2017_person.npz"); ap.add_argument("--damaged", default="logs/val2017_person_damaged.npz")
    ap.add_argument("--out", default="logs/periodic_switcher"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--T", type=int, default=20); ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--kinds", default="noise,blur,dark,fog"); ap.add_argument("--sevs", default="3,5")
    ap.add_argument("--period", type=int, default=20); ap.add_argument("--duties", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.8,1")
    ap.add_argument("--pre-epochs", type=int, default=30); ap.add_argument("--pre-lr", type=float, default=0.02)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = dict(win=5, cal=30, k_up=3.0, k_lo=1.0, min_hold=10, lr=a.lr, T=a.T, eta=0.1, sync_every=5, det_k=B)
    duties = [float(v) for v in a.duties.split(",")]
    c = np.load(a.clean, allow_pickle=False); dm = np.load(a.damaged, allow_pickle=False)
    Xc, yc, spc = c["feature"].astype(np.float64), c["label"].astype(int), c["split"]
    tr = np.where(spc == "train")[0]; mu_f, sd_f = Xc[tr].mean(0), Xc[tr].std(0) + 1e-6
    y = dm["label"].astype(int); kinds, sevs = a.kinds.split(","), [int(s) for s in a.sevs.split(",")]
    feats = {k: (dm[k].astype(np.float64) - mu_f) / sd_f for k in dm.files if k == "clean" or k.rsplit("_", 1)[0] in kinds}
    det = clp.PCLayer(); det.fit((Xc[tr] - mu_f) / sd_f); sig = {k: det.free_energy(v) for k, v in feats.items()}
    # second label-free signal: Mahalanobis distance of the feature to the clean train features (scripts/trigger_signals_person.py)
    Xt0 = (Xc[tr] - mu_f) / sd_f; Cm = np.cov(Xt0, rowvar=False); Cm = 0.9 * Cm + 0.1 * np.trace(Cm) / clp.D * np.eye(clp.D)
    Ci, m0 = np.linalg.inv(Cm), Xt0.mean(0)
    sig_maha = {k: np.einsum("ij,jk,ik->i", v - m0, Ci, v - m0) for k, v in feats.items()}
    MACS_MAHA = clp.D * clp.D + clp.D
    Cfi = np.linalg.inv(np.cov(Xt0, rowvar=False) + 0.1 * np.eye(clp.D))
    res = {}                                            # strategy -> list of summaries (all seeds x scenarios)
    for seed in range(a.seeds):
        rng = np.random.default_rng(100 + seed)
        W0 = clp.init(rng); Yt = np.eye(K_OUT)[yc[tr]]; Xt = (Xc[tr] - mu_f) / sd_f
        for _ in range(a.pre_epochs):
            for i in rng.permutation(len(tr)): clp.bp_step(W0, Xt[i:i + 1], Yt[i:i + 1], a.pre_lr)
        phase = int(np.random.default_rng(900 + seed).integers(a.period))
        for kind in kinds:
            for sev in sevs:
                order = np.random.default_rng(500 + seed).permutation(len(y))
                for s in ["hybrid", "hybrid_maha", "hybrid_shift", "hybrid_lab", "oracle", "pc", "bp"]:
                    if s == "hybrid_shift":
                        Wf, rec, cost = run_shift(W0, order, feats, y, kind, sev, cfg, Cfi, m0)
                    elif s == "hybrid_maha":
                        Wf, rec, cost = clp.run("hybrid", W0, order, feats, sig_maha, y, kind, sev, cfg, seed)
                        cost["macs"] -= STEPS * cfg["det_k"] * (clp.MACS_DET - MACS_MAHA)     # cheaper detector than the PC layer
                    else:
                        Wf, rec, cost = clp.run(s, W0, order, feats, sig, y, kind, sev, cfg, seed)
                    res.setdefault(s, []).append(clp.summarize(rec, float(np.mean(clp.forward(Wf, Xt)[1].argmax(1) == yc[tr])), cost))
                for d in duties:
                    for nm, sched in [(f"periodic_{d:g}", periodic(d, a.period, phase)),
                                      (f"random_{d:g}", random_runs(d, cfg["min_hold"], np.random.default_rng(7000 + 97 * seed + int(100 * d))))]:
                        Wf, rec, cost = run_schedule(W0, order, feats, y, kind, sev, cfg, sched)
                        res.setdefault(nm, []).append(clp.summarize(rec, float(np.mean(clp.forward(Wf, Xt)[1].argmax(1) == yc[tr])), cost))
        print(f"seed {seed} done")
    M = lambda s, k: float(np.mean([r[k] for r in res[s]]))
    SD = lambda s, k: float(np.std([r[k] for r in res[s]]))
    summ = {s: dict(acc_drift=M(s, "acc_drift"), acc_drift_sd=SD(s, "acc_drift"), acc_all=M(s, "acc_all"), retention=M(s, "retention_train"),
                    duty=M(s, "bp_steps") / STEPS, bp_steps=M(s, "bp_steps"), bp_in_drift=M(s, "bp_steps") - M(s, "bp_in_calm"),
                    macs=M(s, "macs"), bytes=M(s, "up") + M(s, "down"),
                    E_mJ_measured=float(np.mean([energy_J(r, RHO_MEASURED) for r in res[s]])) * 1e3) for s in res}
    # paired comparison at matched duty cycle: interpolate each switcher's curve at the controller's duty cycle
    def curve(prefix, key): xs = [summ[f"{prefix}_{d:g}"]["duty"] for d in duties]; ys = [summ[f"{prefix}_{d:g}"][key] for d in duties]; o = np.argsort(xs); return np.array(xs)[o], np.array(ys)[o]
    cmp = {}
    for ctrl in ["hybrid", "hybrid_maha", "hybrid_shift", "hybrid_lab", "oracle"]:
        dc = summ[ctrl]["duty"]; row = dict(duty=dc, acc_drift=summ[ctrl]["acc_drift"], acc_all=summ[ctrl]["acc_all"], E_mJ=summ[ctrl]["E_mJ_measured"])
        for pre in ["periodic", "random"]:
            xs, ya = curve(pre, "acc_drift"); _, yall = curve(pre, "acc_all"); xe, ye = curve(pre, "E_mJ_measured")
            row[f"{pre}_acc_drift_at_duty"] = float(np.interp(dc, xs, ya)); row[f"{pre}_acc_all_at_duty"] = float(np.interp(dc, xs, yall))
            row[f"{pre}_E_mJ_at_duty"] = float(np.interp(dc, xe, ye))
            # equal-energy comparison: the switcher's accuracy at the controller's energy
            ee, aa = curve(pre, "E_mJ_measured")[1], curve(pre, "acc_drift")[1]; oo = np.argsort(ee)
            row[f"{pre}_acc_drift_at_energy"] = float(np.interp(summ[ctrl]["E_mJ_measured"], ee[oo], aa[oo]))
        cmp[ctrl] = row
    # paired differences per run (seed x scenario): controller minus the periodic switcher interpolated at its own duty cycle
    pairs = {}
    for ctrl in cmp:
        dcs = np.array([r["bp_steps"] / STEPS for r in res[ctrl]]); diffs = []
        for i, r in enumerate(res[ctrl]):
            xs = np.array([res[f"periodic_{d:g}"][i]["bp_steps"] / STEPS for d in duties]); ys = np.array([res[f"periodic_{d:g}"][i]["acc_drift"] for d in duties]); o = np.argsort(xs)
            diffs.append(r["acc_drift"] - float(np.interp(dcs[i], xs[o], ys[o])))
        dd = np.array(diffs); pairs[ctrl] = dict(mean=float(dd.mean()), se=float(dd.std(ddof=1) / np.sqrt(len(dd))), n=len(dd), wins=int((dd > 0).sum()))
    print("\npaired: controller minus periodic switcher at the same duty cycle, accuracy during damage (mean +- s.e. over runs, runs won):")
    for ctrl, v in pairs.items(): print(f"  {ctrl:12s} {v['mean']:+.4f} +- {v['se']:.4f}   ({v['wins']}/{v['n']})")
    json.dump(dict(paired_vs_periodic=pairs, cfg=cfg, period=a.period, duties=duties, e_mac=E_MAC, rho=RHO_MEASURED, summary=summ, comparison=cmp,
                   raw={s: [{k: v for k, v in r.items() if k != "detect_delay"} for r in res[s]] for s in res}), open(out / "results.json", "w"), indent=1)
    print("\nstrategy          duty   BP steps (in damage)  acc_drift   acc_all  retention   edge energy (mJ, measured Pi values)")
    for s in summ:
        v = summ[s]; print(f"{s:16s} {v['duty']:.2f}   {v['bp_steps']:6.1f} ({v['bp_in_drift']:5.1f})       {v['acc_drift']:.4f}    {v['acc_all']:.4f}   {v['retention']:.3f}     {v['E_mJ_measured']:8.1f}")
    print("\ncontroller vs blind switchers at the SAME duty cycle (acc during damage):")
    for ctrl, r in cmp.items():
        print(f"  {ctrl:10s} duty {r['duty']:.2f}: controller {r['acc_drift']:.4f} | periodic {r['periodic_acc_drift_at_duty']:.4f} | random {r['random_acc_drift_at_duty']:.4f}"
              f"   || at equal energy ({r['E_mJ']:.0f} mJ): periodic {r['periodic_acc_drift_at_energy']:.4f}, random {r['random_acc_drift_at_energy']:.4f}")
    # figure: accuracy during damage vs edge energy
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for pre, col in [("periodic", "#7f7f7f"), ("random", "#bcbd22")]:
        xe, ye = curve(pre, "E_mJ_measured"); _, ya = curve(pre, "acc_drift"); xd, yd = curve(pre, "acc_drift")
        ax[0].plot(xe, ya, "o-", color=col, label=f"{pre} switcher (duty 0 to 1)"); ax[1].plot(xd, yd, "o-", color=col, label=f"{pre} switcher")
    for s, col, mk in [("hybrid", "#2ca02c", "*"), ("hybrid_maha", "#d62728", "P"), ("hybrid_shift", "#ff7f0e", "X"), ("hybrid_lab", "#17becf", "D"), ("oracle", "#9467bd", "s")]:
        ax[0].plot(summ[s]["E_mJ_measured"], summ[s]["acc_drift"], mk, ms=13, color=col, label=s)
        ax[1].plot(summ[s]["duty"], summ[s]["acc_drift"], mk, ms=13, color=col, label=s)
    ax[0].set_xlabel("edge energy per stream (mJ, Pi 5 measured: e_mac 20.9 nJ, rho 59)"); ax[0].set_ylabel("accuracy during damage")
    ax[1].set_xlabel("fraction of steps sent to the cloud (duty cycle)"); ax[1].set_ylabel("accuracy during damage")
    ax[0].set_title("Person task: energy vs accuracy"); ax[1].set_title("Same data against duty cycle")
    for x in ax: x.grid(alpha=.3); x.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(out / "periodic_switcher_person.png", dpi=150); print("saved", out)


if __name__ == "__main__": main()
