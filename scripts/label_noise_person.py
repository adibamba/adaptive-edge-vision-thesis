r"""How much accuracy is lost when the labels are NOT perfect? (person task, closed loop)

The closed-loop test (scripts/closed_loop_person.py) assumed the true label of every photo is revealed after each
prediction: an upper bound. Agreed with the supervisor: in the real world the labels come from a larger TEACHER model
in the cloud. This script repeats the same closed loop (same head, stream, damage episodes, seeds, PC and BP settings)
and changes only where the labels come from:

  oracle          true COCO labels for every photo (what the thesis assumed so far)
  teacher_good    a cloud teacher that is wrong  2 % of the time on clean photos, up to 10 % at damage severity 5
  teacher_medium  wrong  5 % on clean photos, up to 25 % at severity 5
  teacher_poor    wrong 10 % on clean photos, up to 45 % at severity 5
  wrong_10..40    labels wrong 10 / 20 / 30 / 40 % of the time, whatever the damage (a plain sweep of label quality)
  delayed_5/25    the true label arrives 5 or 25 learning steps (40 / 200 photos) late
  sparse_10/30    only 10 % or 30 % of photos get a label (the teacher checks only some photos)
  self            no teacher: the head learns from its own confident predictions (margin > 0.5)

Accuracy is always measured against the TRUE labels. Teacher errors are simulated as random flips whose rate grows
with the damage severity; a real teacher's errors are correlated with hard photos, so this is a simplification
(replace the simulated teacher by real teacher predictions when available).

Usage (project root; needs the damaged features, which are not on GitHub because of their size):
  python scripts/label_noise_person.py --damaged <path>\val2017_person_damaged.npz
Writes logs/label_noise/results.json, logs/label_noise/summary.txt and docs/figures/label_noise.png
"""
import argparse, importlib.util, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("clp", HERE / "closed_loop_person.py")
clp = importlib.util.module_from_spec(spec); spec.loader.exec_module(clp)
B, STEPS, K_OUT = clp.B, clp.STEPS, clp.K_OUT

TEACHERS = {"teacher_good": (0.02, 0.08), "teacher_medium": (0.05, 0.20), "teacher_poor": (0.10, 0.35)}  # (clean error, extra at sev 5)
MODES = ["oracle", "teacher_good", "teacher_medium", "teacher_poor", "wrong_10", "wrong_20", "wrong_30", "wrong_40",
         "delayed_5", "delayed_25", "sparse_10", "sparse_30", "self"]

def labels_for(mode, s, idx, y, sev_now, out, rng):
    """Return (indices to learn from, labels for them) for this step; None if nothing to learn from."""
    yt = y[idx].copy()
    if mode == "oracle": return idx, yt
    if mode in TEACHERS:
        e0, ex = TEACHERS[mode]; eps = e0 + ex * (sev_now / 5.0)
        flip = rng.random(len(yt)) < eps; yt[flip] = 1 - yt[flip]; return idx, yt
    if mode.startswith("wrong_"):
        eps = int(mode.split("_")[1]) / 100; flip = rng.random(len(yt)) < eps; yt[flip] = 1 - yt[flip]; return idx, yt
    if mode.startswith("sparse_"):
        f = int(mode.split("_")[1]) / 100; keep = rng.random(len(yt)) < f
        return (idx[keep], yt[keep]) if keep.any() else None
    if mode == "self":
        margin = np.abs(out[:, 1] - out[:, 0]); keep = margin > 0.5
        return (idx[keep], out[keep].argmax(1)) if keep.any() else None
    raise ValueError(mode)

def run(mode, learner, W0, order, feats, y, kind, sev, T, lr, seed):
    W = [w.copy() for w in W0]; rng = np.random.default_rng(10_000 + seed); acc, dmg = [], []
    queue = []                                                   # for delayed labels: (x, true labels) of past steps
    for s in range(STEPS):
        idx = order[(s * B) % len(order):(s * B) % len(order) + B]
        if len(idx) < B: idx = np.concatenate([idx, order[:B - len(idx)]])
        ep = clp.episode_of(s, kind); key = f"{kind}_{sev}" if ep else "clean"
        x = feats[key][idx]; _, out = clp.forward(W, x)
        acc.append(float(np.mean(out.argmax(1) == y[idx]))); dmg.append(ep is not None)
        if learner == "frozen": continue
        if mode.startswith("delayed_"):
            k = int(mode.split("_")[1]); queue.append((x, y[idx]))
            if len(queue) <= k: continue
            xl, yl = queue.pop(0)
        else:
            got = labels_for(mode, s, idx, y, sev if ep else 0, out, rng)
            if got is None: continue
            sel, yl = got; xl = feats[key][sel]
        t = np.eye(K_OUT)[yl]
        if learner == "pc": clp.pc_step(W, xl, t, lr, T, 0.1)
        else: clp.bp_step(W, xl, t, lr)
    acc, dmg = np.array(acc), np.array(dmg)
    return W, dict(acc_drift=float(acc[dmg].mean()), acc_calm=float(acc[~dmg].mean()), acc_all=float(acc.mean()))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="logs/val2017_person.npz"); ap.add_argument("--damaged", default="logs/val2017_person_damaged.npz")
    ap.add_argument("--out", default="logs/label_noise"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--T", type=int, default=20); ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--kinds", default="noise,blur,dark,fog"); ap.add_argument("--sevs", default="3,5")
    ap.add_argument("--pre-epochs", type=int, default=30); ap.add_argument("--pre-lr", type=float, default=0.02)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    c = np.load(a.clean, allow_pickle=False); dm = np.load(a.damaged, allow_pickle=False)
    Xc, yc, spc = c["feature"].astype(np.float64), c["label"].astype(int), c["split"]
    tr = np.where(spc == "train")[0]; mu_f, sd_f = Xc[tr].mean(0), Xc[tr].std(0) + 1e-6
    y = dm["label"].astype(int); kinds, sevs = a.kinds.split(","), [int(s) for s in a.sevs.split(",")]
    feats = {k: (dm[k].astype(np.float64) - mu_f) / sd_f for k in dm.files if k == "clean" or k.rsplit("_", 1)[0] in kinds}
    Xt, Yt = (Xc[tr] - mu_f) / sd_f, np.eye(K_OUT)[yc[tr]]
    res = {}
    for seed in range(a.seeds):
        rng = np.random.default_rng(100 + seed); W0 = clp.init(rng)                # identical pretraining to closed_loop_person.py
        for _ in range(a.pre_epochs):
            for i in rng.permutation(len(tr)): clp.bp_step(W0, Xt[i:i + 1], Yt[i:i + 1], a.pre_lr)
        for kind in kinds:
            for sev in sevs:
                order = np.random.default_rng(500 + seed).permutation(len(y))
                _, r = run("oracle", "frozen", W0, order, feats, y, kind, sev, a.T, a.lr, seed)
                res.setdefault("frozen", []).append(r)
                for learner in ("pc", "bp"):
                    for mode in MODES:
                        _, r = run(mode, learner, W0, order, feats, y, kind, sev, a.T, a.lr, seed)
                        res.setdefault(f"{learner}:{mode}", []).append(r)
        print(f"seed {seed} done")
    S = {k: dict(acc_drift=float(np.mean([r["acc_drift"] for r in v])), sd_drift=float(np.std([r["acc_drift"] for r in v])),
                 acc_calm=float(np.mean([r["acc_calm"] for r in v])), n=len(v)) for k, v in res.items()}
    json.dump(dict(modes=MODES, teachers=TEACHERS, T=a.T, lr=a.lr, seeds=a.seeds, kinds=kinds, sevs=sevs, summary=S), open(out / "results.json", "w"), indent=1)
    lines = [f"Accuracy during damage (mean over {len(kinds)*len(sevs)} scenarios x {a.seeds} seeds), measured against TRUE labels",
             f"frozen (no learning): {S['frozen']['acc_drift']:.3f}", f"{'label source':16s} {'PC':>7s} {'loss':>7s}   {'BP':>7s} {'loss':>7s}"]
    for m in MODES:
        p, b = S[f"pc:{m}"]["acc_drift"], S[f"bp:{m}"]["acc_drift"]
        lines.append(f"{m:16s} {p:7.3f} {p - S['pc:oracle']['acc_drift']:+7.3f}   {b:7.3f} {b - S['bp:oracle']['acc_drift']:+7.3f}")
    txt = "\n".join(lines); print(txt); open(out / "summary.txt", "w").write(txt + "\n")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5"})
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8)); fr = S["frozen"]["acc_drift"]
    xs = [0, 10, 20, 30, 40]
    for learner, col, lab in (("pc", "#2a78d6", "PC (on the camera)"), ("bp", "#eb6834", "BP")):
        ys = [S[f"{learner}:oracle"]["acc_drift"]] + [S[f"{learner}:wrong_{e}"]["acc_drift"] for e in xs[1:]]
        ax[0].plot(xs, ys, "o-", color=col, lw=2, label=lab)
    ax[0].axhline(fr, color="#8a8a8a", ls="--", lw=1.5, label="no learning (frozen)")
    ax[0].set_xlabel("Share of wrong labels (%)"); ax[0].set_ylabel("Accuracy during damage (vs true labels)")
    ax[0].set_title("How label errors reduce the benefit of learning"); ax[0].legend(fontsize=8, frameon=False)
    show = ["oracle", "teacher_good", "teacher_medium", "teacher_poor", "delayed_5", "delayed_25", "sparse_30", "sparse_10", "self"]
    nice = ["perfect", "teacher\ngood", "teacher\nmedium", "teacher\npoor", "delayed\n5 steps", "delayed\n25 steps", "30 %\nlabelled", "10 %\nlabelled", "self-\nlabels"]
    xx = np.arange(len(show)); w = 0.38
    ax[1].bar(xx - w / 2, [S[f"pc:{m}"]["acc_drift"] for m in show], w, color="#2a78d6", label="PC (on the camera)")
    ax[1].bar(xx + w / 2, [S[f"bp:{m}"]["acc_drift"] for m in show], w, color="#eb6834", label="BP")
    ax[1].axhline(fr, color="#8a8a8a", ls="--", lw=1.5, label="no learning (frozen)")
    lo = min(fr, min(S[f"{l}:{m}"]["acc_drift"] for l in ("pc", "bp") for m in show)) - 0.02
    ax[1].set_ylim(lo, max(S[f"{l}:{m}"]["acc_drift"] for l in ("pc", "bp") for m in show) + 0.025)
    ax[1].set_xticks(xx); ax[1].set_xticklabels(nice, fontsize=8.5); ax[1].set_ylabel("Accuracy during damage (vs true labels)")
    ax[1].set_title("Realistic label sources"); ax[1].legend(fontsize=8, frameon=False, loc="upper right", ncol=3, bbox_to_anchor=(1, 1.0))
    fig.tight_layout(); Path("docs/figures").mkdir(parents=True, exist_ok=True); fig.savefig("docs/figures/label_noise.png", dpi=160)

if __name__ == "__main__":
    main()
