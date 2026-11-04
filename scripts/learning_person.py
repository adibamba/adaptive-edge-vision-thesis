r"""PC vs BP on ONE task, ONE network, ONE loss, with held-out testing and the baselines in the same table. numpy only.

Task    : person present (1) / absent (0), COCO val2017 ground truth, YOLOv8n 256-d features   (logs\val2017_person.npz)
Network : 256 -> 64 (tanh) -> 2, no bias, loss 0.5*||onehot - out||^2, plain SGD (same as server/azure_server.py)
Methods : BP (chain rule)  vs  PC (settling, then local updates), identical start weights and identical photo order
Testing : every epoch the loss and accuracy are measured forward-only on train / val / test (no weight change).
          The epoch is chosen on VAL, the TEST number is read there.  Baselines: always-majority accuracy, class-frequency loss.
Usage (project root):
  python scripts\learning_person.py --npz logs\val2017_person.npz --out logs
Outputs: logs\learning_person.json and logs\learning_person.png
"""
import argparse, importlib.util, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pc_vs_bp", ROOT / "src" / "learning" / "pc_vs_bp.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ap = argparse.ArgumentParser()
ap.add_argument("--npz", default="logs/val2017_person.npz"); ap.add_argument("--out", default="logs")
ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--lr", type=float, default=0.02); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

d = np.load(a.npz, allow_pickle=False); X, y, sp = d["feature"].astype(np.float64), d["label"].astype(int), d["split"]
S = {k: np.where(sp == k)[0] for k in ("train", "val", "test")}; K = int(y.max()) + 1
mu, sd = X[S["train"]].mean(0), X[S["train"]].std(0) + 1e-6; X = (X - mu) / sd
Y = np.eye(K)[y]; prior = np.bincount(y[S["train"]], minlength=K) / len(S["train"])
base = {k: {"majority_acc": float(np.mean(y[S[k]] == prior.argmax())), "class_freq_loss": float(np.mean(0.5 * ((Y[S[k]] - prior) ** 2).sum(1)))} for k in ("val", "test")}

def measure(W1, W2, idx):
    O = np.tanh(X[idx] @ W1.T) @ W2.T
    return float(np.mean(0.5 * ((Y[idx] - O) ** 2).sum(1))), float(np.mean(O.argmax(1) == y[idx]))
def cosine_pc_bp(W1, W2, idx):
    cs = []
    for i in idx:
        u = np.concatenate([g.ravel() for g in m.bp_update(W1, W2, X[i], Y[i])]); v = np.concatenate([g.ravel() for g in m.pc_update(W1, W2, X[i], Y[i])])
        cs.append(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-30))
    return float(np.mean(cs))

W1_0, W2_0 = m.init_weights(d_in=256, d_hidden=64, d_out=K, seed=a.seed)
nets = {k: [W1_0.copy(), W2_0.copy()] for k in ("BP", "PC")}; upd = {"BP": m.bp_update, "PC": m.pc_update}
H = {k: [] for k in nets}; cos = []; rng = np.random.default_rng(a.seed)
def record(k, ep):
    W1, W2 = nets[k]; row = {"epoch": ep}
    for s in ("train", "val", "test"): row[s + "_loss"], row[s + "_acc"] = measure(W1, W2, S[s])
    row["weight_change"] = float(np.sqrt(((W1 - W1_0) ** 2).sum() + ((W2 - W2_0) ** 2).sum()) / np.sqrt((W1_0 ** 2).sum() + (W2_0 ** 2).sum())); H[k].append(row)
for k in nets: record(k, 0)
for ep in range(1, a.epochs + 1):
    cos.append(cosine_pc_bp(*nets["PC"], rng.choice(S["train"], 50, replace=False)))
    for i in rng.permutation(S["train"]):                          # same photo order for both methods
        for k in nets:
            d1, d2 = upd[k](*nets[k], X[i], Y[i]); nets[k][0] += a.lr * d1; nets[k][1] += a.lr * d2
    for k in nets: record(k, ep)
    print(f"epoch {ep:2d}  " + "   ".join(f"{k}: train {H[k][-1]['train_loss']:.3f} val {H[k][-1]['val_loss']:.3f} acc {H[k][-1]['val_acc']:.3f}" for k in nets) + f"   cos {cos[-1]:.3f}")

res = {}
for k in nets:
    b = min(range(len(H[k])), key=lambda i: H[k][i]["val_loss"]); r = H[k][b]
    res[k] = {"best_epoch_by_val_loss": b, "train_loss_at_best": r["train_loss"], "val_loss_at_best": r["val_loss"], "test_loss_at_best": r["test_loss"], "test_acc_at_best": r["test_acc"], "train_loss_last": H[k][-1]["train_loss"], "val_loss_last": H[k][-1]["val_loss"], "test_acc_last": H[k][-1]["test_acc"]}
summary = {"task": "person present/absent, COCO val2017 ground truth", "photos": {k: int(len(v)) for k, v in S.items()}, "lr": a.lr, "epochs": a.epochs, "baselines": base,
           "methods": res, "cosine_PC_vs_BP": {"first_epoch": round(cos[0], 3), "last_epoch": round(cos[-1], 3), "mean": round(float(np.mean(cos)), 3)}}
json.dump({"summary": summary, "history": H, "cosine_per_epoch": cos}, open(out / "learning_person.json", "w"), indent=1)

print("\n" + "=" * 100); print("ONE TABLE  (epoch chosen on val; test read at that epoch)")
print(f"{'':28s}{'train loss':>11s}{'val loss':>10s}{'test loss':>11s}{'test acc':>10s}{'best epoch':>12s}")
for k in nets: r = res[k]; print(f"{k + ' (256-64-2, SGD)':28s}{r['train_loss_at_best']:11.4f}{r['val_loss_at_best']:10.4f}{r['test_loss_at_best']:11.4f}{r['test_acc_at_best']:10.3f}{r['best_epoch_by_val_loss']:12d}")
print(f"{'baseline: class frequencies':28s}{'':11s}{base['val']['class_freq_loss']:10.4f}{base['test']['class_freq_loss']:11.4f}")
print(f"{'baseline: always majority':28s}{'':11s}{'':10s}{'':11s}{base['test']['majority_acc']:10.3f}")
print(f"cosine(PC update, BP gradient): first epoch {cos[0]:.3f}, last epoch {cos[-1]:.3f}, mean {np.mean(cos):.3f}"); print("=" * 100)

e = np.arange(a.epochs + 1); fig, ax = plt.subplots(1, 4, figsize=(16, 3.6)); col = {"BP": "#1f3a5f", "PC": "#17776f"}
for k in nets:
    ax[0].plot(e, [r["train_loss"] for r in H[k]], color=col[k], label=k + " train"); ax[0].plot(e, [r["val_loss"] for r in H[k]], color=col[k], ls="--", label=k + " val")
ax[0].axhline(base["val"]["class_freq_loss"], color="#5b6570", ls=":", label="class-frequency guess"); ax[0].set_title("loss: train vs held-out"); ax[0].set_xlabel("epoch"); ax[0].legend(fontsize=7)
for k in nets: ax[1].plot(e, [r["val_acc"] for r in H[k]], color=col[k], label=k)
ax[1].axhline(base["val"]["majority_acc"], color="#5b6570", ls=":", label="always majority"); ax[1].set_title("val accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend(fontsize=8)
for k in nets: ax[2].plot(e, [r["weight_change"] for r in H[k]], color=col[k], label=k)
ax[2].set_title("weights move: |W-W0|/|W0|"); ax[2].set_xlabel("epoch"); ax[2].legend(fontsize=8)
ax[3].plot(np.arange(1, a.epochs + 1), cos, color="#b26a00"); ax[3].set_ylim(0, 1.02); ax[3].axhline(1, color="#5b6570", ls=":"); ax[3].set_title("cosine(PC update, BP gradient)"); ax[3].set_xlabel("epoch")
fig.tight_layout(); fig.savefig(out / "learning_person.png", dpi=150); print("saved", out / "learning_person.json", "and .png")