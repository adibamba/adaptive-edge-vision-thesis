r"""Train the cloud BP server on real photos, one photo per request, and TEST it on held-out photos after every epoch.

What is logged each epoch (all numbers come from the server):
  online train loss   : mean loss of the training steps themselves (each measured just before its own update)
  train / val / test  : loss and accuracy from forward-only /eval calls (the weights are NOT changed by them)
  baselines           : majority-class accuracy, and the loss of the best constant guess (class frequencies)
The epoch is chosen on VAL; the TEST number is read at that epoch. Never choose the epoch on test.

Usage (server running; project root):
  python scripts\run_cloud_learning.py --url http://127.0.0.1:8000 --out logs\cloud_local.json
  python scripts\run_cloud_learning.py --url http://<VM_IP>:8000   --out logs\cloud_azure.json
Same --seed and --epochs on both => same starting weights (via /reset) and the same photo order.
"""
import argparse, json, time
from datetime import datetime
from pathlib import Path
import numpy as np
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--npz", default="logs/val2017_person.npz")
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-reset", action="store_true", help="do not call /reset first (not recommended)")
ap.add_argument("--timeout", type=float, default=60.0)
ap.add_argument("--eval-batch", type=int, default=250)
a = ap.parse_args()
base = a.url.rstrip("/")

d = np.load(a.npz, allow_pickle=False)
X, y, sp = d["feature"].astype(np.float32), d["label"].astype(int), d["split"]
assert X.shape[1] == 256
S = {k: np.where(sp == k)[0] for k in ("train", "val", "test")}
mu, sd = X[S["train"]].mean(0), X[S["train"]].std(0) + 1e-6      # standardise with TRAIN statistics only (same as learning_person.py)
X = ((X - mu) / sd).astype(np.float32)
K = int(y.max()) + 1
prior = np.bincount(y[S["train"]], minlength=K) / len(S["train"])
def const_loss(idx):                      # loss of always outputting the class-frequency vector
    return float(np.mean([0.5 * np.sum((np.eye(K)[l] - prior) ** 2) for l in y[idx]]))
baseline = {k: {"majority_accuracy": round(float(np.mean(y[S[k]] == prior.argmax())), 4), "class_frequency_loss": round(const_loss(S[k]), 4)} for k in ("val", "test")}
print({k: len(v) for k, v in S.items()}, "classes:", K, "train class frequencies:", np.round(prior, 3).tolist()); print("baselines:", baseline)

def call(method, path, **kw):
    r = requests.request(method, base + path, timeout=a.timeout, **kw)
    if r.status_code != 200:
        raise SystemExit(f"{method} {path} -> HTTP {r.status_code}: {r.text[:300]}")
    return r

try:
    print("server:", requests.get(base + "/health", timeout=a.timeout).text[:300])
except Exception as e:
    raise SystemExit(f"CANNOT REACH THE SERVER at {base}: {type(e).__name__}: {str(e)[:200]}")
if not a.no_reset:
    print("reset:", call("POST", "/api/v1/reset", json={"seed": a.seed}).text[:200])

def evaluate(idx):                        # forward-only, in batches
    tot, loss, acc = 0, 0.0, 0.0
    for i in range(0, len(idx), a.eval_batch):
        b = idx[i:i + a.eval_batch]
        j = call("POST", "/api/v1/eval", json={"features": X[b].tolist(), "labels": y[b].tolist()}).json()
        assert j.get("weights_updated") is False
        loss += j["loss"] * len(b); acc += j["accuracy"] * len(b); tot += len(b)
    return loss / tot, acc / tot

def snapshot(epoch, online, rtt):
    row = {"epoch": epoch, "online_train_loss": online, "mean_rtt_ms": rtt}
    for k in ("train", "val", "test"):
        row[k + "_loss"], row[k + "_acc"] = evaluate(S[k])
    row["weights"] = call("GET", "/api/v1/weights").json()
    return row

epochs = [snapshot(0, None, None)]; print(f"epoch  0  val loss {epochs[0]['val_loss']:.4f}  val acc {epochs[0]['val_acc']:.3f}  (before any training)")
rng = np.random.default_rng(a.seed); tele, step = [], 0
for ep in range(1, a.epochs + 1):
    losses, rtts = [], []
    for i in rng.permutation(S["train"]):
        t0 = time.perf_counter()
        r = call("POST", "/api/v1/cloud_bp_step", json={"frame_id": step, "features": X[i].tolist(), "pseudo_label": int(y[i]), "free_energy": 0.0})
        rtt = (time.perf_counter() - t0) * 1000; j = r.json()
        losses.append(j["loss"]); rtts.append(rtt)
        tele.append({"frame_idx": step, "decision": 1, "offload_success": True, "loss": j["loss"], "rtt_ms": round(rtt, 3),
                     "cloud_compute_ms": j["cloud_compute_ms"], "egress_kb": round(len(r.request.body) / 1024, 3), "epoch": ep}); step += 1
    row = snapshot(ep, float(np.mean(losses)), float(np.mean(rtts))); epochs.append(row)
    print(f"epoch {ep:2d}  online train {row['online_train_loss']:.4f} | train {row['train_loss']:.4f}  val {row['val_loss']:.4f} (acc {row['val_acc']:.3f})  test acc {row['test_acc']:.3f} | rtt {row['mean_rtt_ms']:.1f} ms")

best = min(range(len(epochs)), key=lambda i: epochs[i]["val_loss"])
summary = {"url": base, "seed": a.seed, "epochs": a.epochs, "photos": {k: int(len(v)) for k, v in S.items()}, "preprocessing": "features standardised with train-split mean/std", "train_class_frequencies": prior.round(4).tolist(),
           "baselines": baseline, "best_epoch_by_val_loss": best,
           "at_best_epoch": {k: round(epochs[best][k], 4) for k in ("train_loss", "val_loss", "val_acc", "test_loss", "test_acc")},
           "at_last_epoch": {k: round(epochs[-1][k], 4) for k in ("train_loss", "val_loss", "val_acc", "test_loss", "test_acc")},
           "total_frames": len(tele), "successful_offloads": len(tele), "hybrid_energy_j": 0.0, "total_egress_kb": round(sum(t["egress_kb"] for t in tele), 3)}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump({"generated_at": datetime.utcnow().isoformat() + "Z", "summary": summary, "epochs": epochs, "telemetry": tele}, open(a.out, "w", encoding="utf-8"))
print(json.dumps(summary, indent=1))
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    e = [r["epoch"] for r in epochs]; fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    ax[0].plot(e, [r["train_loss"] for r in epochs], color="#1f3a5f", label="train (forward-only)"); ax[0].plot(e, [r["val_loss"] for r in epochs], color="#17776f", label="val (held-out)")
    ax[0].plot(e, [r["test_loss"] for r in epochs], color="#b26a00", ls=":", label="test (held-out)"); ax[0].axhline(baseline["val"]["class_frequency_loss"], color="#5b6570", ls="--", label="class-frequency guess")
    ax[0].axvline(best, color="#b3402e", lw=0.8); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].set_title("loss: train vs held-out"); ax[0].legend(fontsize=8)
    ax[1].plot(e, [r["val_acc"] for r in epochs], color="#17776f", label="val"); ax[1].plot(e, [r["test_acc"] for r in epochs], color="#b26a00", ls=":", label="test")
    ax[1].axhline(baseline["val"]["majority_accuracy"], color="#5b6570", ls="--", label="always the majority class"); ax[1].set_xlabel("epoch"); ax[1].set_title("accuracy on held-out photos"); ax[1].legend(fontsize=8)
    ax[2].plot(e, [r["weights"]["w1_norm"] for r in epochs], label="layer 1"); ax[2].plot(e, [r["weights"]["w2_norm"] for r in epochs], label="layer 2"); ax[2].set_xlabel("epoch"); ax[2].set_title("weight norms (the weights move)"); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(Path(a.out).with_suffix(".png"), dpi=150); print("saved", Path(a.out).with_suffix(".png"))
except Exception as ex:
    print("plot skipped:", ex)