r"""RQ1 on the PERSON task: which label-free signal detects that the scene is damaged?

Compares cheap signals computed on the camera from the frozen YOLOv8n feature (256-d) and the small head, all label-free:
  pc_free_energy : free energy of the generative PC layer (256-64) fitted on clean train features (the signal used so far)
  mahalanobis    : squared Mahalanobis distance of the feature to the clean train features (mean + shrunk covariance)
  feature_norm   : distance of the feature norm from the clean mean norm (|x| - mean|x|)
  head_energy    : -logsumexp of the head outputs (the energy score of Liu et al., 2020), head trained with BP on clean train photos
  head_margin    : negative margin between the two head outputs (low confidence = high score)
  mean_shift_feat: WINDOW test: whitened distance of the window's MEAN feature from the clean mean (Hotelling-style T^2);
                   detects a shift in either direction, also photos that are "too typical" (dark, fog)
  mean_shift_head: the same test on the head's 2 outputs (almost free: 2x2 matrix)
Each is scored per photo and over windows of W photos (W = 8 = one learning step, 40 = five steps, the controller's window).
AUROC = probability that a damaged window scores higher than a clean one (0.5 = chance, 1 = perfect). Target in the thesis: 0.90.

Photos: the 800 held-out val + test photos, clean and damaged (noise, blur, dark, fog at severity 1, 3, 5), from
logs/val2017_person_damaged.npz. Windows are random draws of W different photos (2,000 clean and 2,000 damaged per condition).

Usage (project root):
  python scripts/trigger_signals_person.py --out logs/trigger_signals
"""
import argparse, importlib.util, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("clp", ROOT / "scripts" / "closed_loop_person.py")
clp = importlib.util.module_from_spec(spec); spec.loader.exec_module(clp)
D = clp.D
MACS = dict(pc_free_energy=5 * 2 * D * 64, mahalanobis=D * D + D, feature_norm=D, head_energy=0, head_margin=0,
            mean_shift_feat=D, mean_shift_head=2)   # window tests: one D-vector add per photo, one quadratic form per window  # extra MACs per photo


def auroc(neg, pos):
    s = np.concatenate([neg, pos]); r = np.argsort(np.argsort(s, kind="mergesort")) + 1.0
    n0, n1 = len(neg), len(pos); return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def window_scores(score, W, n, rng):
    idx = np.array([rng.choice(len(score), W, replace=False) for _ in range(n)]); return score[idx].mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="logs/val2017_person.npz"); ap.add_argument("--damaged", default="logs/val2017_person_damaged.npz")
    ap.add_argument("--out", default="logs/trigger_signals"); ap.add_argument("--windows", default="1,8,40"); ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); Ws = [int(w) for w in a.windows.split(",")]
    c = np.load(a.clean, allow_pickle=False); dm = np.load(a.damaged, allow_pickle=False)
    Xc, yc, spc = c["feature"].astype(np.float64), c["label"].astype(int), c["split"]
    tr = np.where(spc == "train")[0]; mu_f, sd_f = Xc[tr].mean(0), Xc[tr].std(0) + 1e-6
    Z = {k: (dm[k].astype(np.float64) - mu_f) / sd_f for k in dm.files if k == "clean" or "_" in k and k.rsplit("_", 1)[1].isdigit()}
    Xt = (Xc[tr] - mu_f) / sd_f
    # detectors fitted on clean TRAIN photos only
    det = clp.PCLayer(); det.fit(Xt)
    C = np.cov(Xt, rowvar=False); lam = 0.1; C = (1 - lam) * C + lam * np.trace(C) / D * np.eye(D); Ci = np.linalg.inv(C); m0 = Xt.mean(0)
    n0 = np.linalg.norm(Xt, axis=1).mean()
    rng = np.random.default_rng(0); W = clp.init(rng); Yt = np.eye(2)[yc[tr]]
    for _ in range(30):
        for i in rng.permutation(len(tr)): clp.bp_step(W, Xt[i:i + 1], Yt[i:i + 1], 0.02)
    def signals(X):
        y = clp.forward(W, X)[1]; d = X - m0
        return dict(pc_free_energy=det.free_energy(X), mahalanobis=np.einsum("ij,jk,ik->i", d, Ci, d),
                    feature_norm=np.abs(np.linalg.norm(X, axis=1) - n0), head_energy=-np.log(np.exp(y).sum(1)),
                    head_margin=-np.abs(y[:, 1] - y[:, 0]))
    S = {k: signals(v) for k, v in Z.items()}
    names = list(S["clean"]); conds = [k for k in Z if k != "clean"]
    # window tests on the mean: whitened by the clean covariance scaled to the window size
    Yh = {k: clp.forward(W, v)[1] for k, v in Z.items()}; Yt0 = clp.forward(W, Xt)[1]; mh, Ch = Yt0.mean(0), np.cov(Yt0, rowvar=False)
    Chi = np.linalg.inv(Ch + 1e-6 * np.eye(2)); Cfi = np.linalg.inv(np.cov(Xt, rowvar=False) + 0.1 * np.eye(D))
    def mean_shift(F, m, Cinv, Wn, n, r):
        idx = np.array([r.choice(len(F), Wn, replace=False) for _ in range(n)]) if Wn > 1 else np.arange(len(F))[:, None]
        d = F[idx].mean(1) - m; return np.einsum("ij,jk,ik->i", d, Cinv, d) * Wn
    res = {}
    for nm, F, m, Ci2 in [("mean_shift_feat", Z, m0, Cfi), ("mean_shift_head", Yh, mh, Chi)]:
        names.append(nm)
        for Wn in Ws:
            for cd in conds:
                r = np.random.default_rng(11)
                neg = mean_shift(F["clean"], m, Ci2, Wn, a.n, r); pos = mean_shift(F[cd], m, Ci2, Wn, a.n, r)
                res.setdefault(nm, {}).setdefault(str(Wn), {})[cd] = auroc(neg, pos)
    for nm in names[:5]:
        for Wn in Ws:
            for cd in conds:
                r = np.random.default_rng(11)
                neg = S["clean"][nm] if Wn == 1 else window_scores(S["clean"][nm], Wn, a.n, r)
                pos = S[cd][nm] if Wn == 1 else window_scores(S[cd][nm], Wn, a.n, r)
                res.setdefault(nm, {}).setdefault(str(Wn), {})[cd] = auroc(neg, pos)
    kinds = sorted({k.rsplit("_", 1)[0] for k in conds}); sevs = sorted({int(k.rsplit("_", 1)[1]) for k in conds})
    print("AUROC damaged vs clean (mean over the 4 damage kinds), per severity, window = photos averaged")
    print(f"{'signal':16s} {'extra MACs/photo':>16s} " + " ".join(f"{'W=' + str(w) + ' s' + str(s):>9s}" for w in Ws for s in sevs) + "   W=40 all")
    summ = {}
    for nm in names:
        row = {f"W{w}_s{s}": float(np.mean([res[nm][str(w)][f"{k}_{s}"] for k in kinds])) for w in Ws for s in sevs}
        row["W40_s35"] = float(np.mean([res[nm]["40"][f"{k}_{s}"] for k in kinds for s in sevs if s >= 3])) if 40 in Ws else None
        row["W40_all"] = float(np.mean([res[nm]["40"][c2] for c2 in conds])) if 40 in Ws else None
        summ[nm] = row
        print(f"{nm:16s} {MACS[nm]:16,d} " + " ".join(f"{row[f'W{w}_s{s}']:9.3f}" for w in Ws for s in sevs) + f"   {row['W40_all']:.3f}")
    print("\nper damage kind, W = 40, severity 3 and 5:")
    for nm in names:
        print(f"  {nm:16s} " + "  ".join(f"{k} {np.mean([res[nm]['40'][f'{k}_{s}'] for s in sevs if s >= 3]):.3f}" for k in kinds))
    json.dump(dict(auroc=res, summary=summ, macs_per_photo=MACS, kinds=kinds, sevs=sevs, windows=Ws, shrinkage=lam), open(out / "results.json", "w"), indent=1)
    fig, ax = plt.subplots(1, len(kinds), figsize=(4 * len(kinds), 3.8), sharey=True)
    for j, k in enumerate(kinds):
        for nm in names:
            ax[j].plot(sevs, [res[nm]["40"][f"{k}_{s}"] for s in sevs], "o-", label=nm)
        ax[j].axhline(0.9, color="k", ls=":", lw=1); ax[j].axhline(0.5, color="#999", ls=":", lw=1)
        ax[j].set_title(f"{k} (window of 40 photos)"); ax[j].set_xlabel("severity"); ax[j].set_ylim(0, 1.02)
    ax[0].set_ylabel("AUROC damaged vs clean"); ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(out / "trigger_signals_person.png", dpi=150)
    print("saved", out)


if __name__ == "__main__": main()
