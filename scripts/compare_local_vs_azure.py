r"""Compare a run where the cloud step ran on THIS PC with a run where it ran on AZURE.

How to produce the two logs (same photos, same order, only the server location differs):
  1) start the server on your own PC, call /api/v1/reset with seed 0, then
     python scripts\\run_real_cloud_test.py --url http://127.0.0.1:8000 --out logs\\metrics_local_server.json
  2) call /api/v1/reset with seed 0 on Azure, then
     python scripts\\run_real_cloud_test.py --url http://azure-server:8000 --out logs\\metrics_azure.json
Then:
  python scripts\compare_local_vs_azure.py --local logs\metrics_local_server.json --azure logs\metrics_azure.json --out logs
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--local", required=True); ap.add_argument("--azure", required=True); ap.add_argument("--out", default="logs")
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

def load(p):
    d = json.load(open(p, encoding="utf-8")); t = d["telemetry"]
    off = [x for x in t if x.get("decision") == 1 and x.get("offload_success")]
    g = lambda k: np.array([x[k] for x in off if x.get(k) is not None], float)
    return d, t, off, g
rows = []; data = {}; eps = {}
for name, p in (("local PC", a.local), ("Azure", a.azure)):
    d, t, off, g = load(p); loss, rtt, cc = g("loss"), g("rtt_ms"), g("cloud_compute_ms")
    data[name] = (t, off, loss, rtt); eps[name] = d.get("epochs")
    rows.append((name, len(t), len(off), f"{np.median(rtt):.1f}" if len(rtt) else "-", f"{np.percentile(rtt, 95):.1f}" if len(rtt) else "-",
                 f"{np.median(cc):.2f}" if len(cc) else "-", f"{loss[0]:.3f}" if len(loss) else "-", f"{loss[-1]:.3f}" if len(loss) else "-",
                 f"{loss[-5:].mean():.3f}" if len(loss) >= 5 else "-", f"{d['summary']['hybrid_energy_j']:.2f}", f"{d['summary']['total_egress_kb']:.1f}"))
hdr = ["server", "frames", "cloud steps", "RTT median ms", "RTT p95 ms", "cloud compute ms", "first loss", "last loss", "last-5 mean", "hybrid energy J", "egress KB"]
w = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr))]
print("  ".join(h.ljust(w[i]) for i, h in enumerate(hdr)))
for r in rows: print("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))
(_, _, l1, r1), (_, _, l2, r2) = data["local PC"], data["Azure"]; n = min(len(l1), len(l2))
if n:
    print(f"\nloss difference over the first {n} cloud steps: mean |local - Azure| = {np.mean(np.abs(l1[:n] - l2[:n])):.4f}"
          "  (near 0 only if both servers started from the same weights and saw the same frames in the same order)")
have_ep = all(eps.values())
if have_ep:   # runs made with run_cloud_learning.py: compare the held-out curves too
    for nm in eps: b = min(eps[nm], key=lambda r: r["val_loss"]); print(f"{nm:9s} best epoch {b['epoch']:2d}: val loss {b['val_loss']:.4f}  val acc {b['val_acc']:.3f}  test loss {b['test_loss']:.4f}  test acc {b['test_acc']:.3f}")
    va, vb = [r["val_loss"] for r in eps["local PC"]], [r["val_loss"] for r in eps["Azure"]]; k2 = min(len(va), len(vb))
    print(f"held-out (val) loss: max |local - Azure| over {k2} epochs = {max(abs(x - y) for x, y in zip(va[:k2], vb[:k2])):.5f}")
fig, ax = plt.subplots(1, 4 if have_ep else 3, figsize=(16 if have_ep else 13, 3.4))
ax[0].plot(l1, color="#1f3a5f", label="server on local PC"); ax[0].plot(l2, color="#17776f", ls="--", label="server on Azure"); ax[0].set_xlabel("cloud step"); ax[0].set_ylabel("loss"); ax[0].set_title("loss per cloud step"); ax[0].legend(fontsize=8)
ax[1].boxplot([r1, r2], tick_labels=["local PC", "Azure"]); ax[1].set_ylabel("round trip (ms)"); ax[1].set_title("network delay")
ax[2].bar(["local PC", "Azure"], [float(rows[0][-2]), float(rows[1][-2])], color=["#1f3a5f", "#17776f"]); ax[2].set_title("hybrid energy (J)")
if have_ep:
    ax[3].plot([r["val_loss"] for r in eps["local PC"]], color="#1f3a5f", label="local PC"); ax[3].plot([r["val_loss"] for r in eps["Azure"]], color="#17776f", ls="--", label="Azure")
    ax[3].set_xlabel("epoch"); ax[3].set_title("held-out (val) loss"); ax[3].legend(fontsize=8)
fig.tight_layout(); fig.savefig(out / "compare_local_vs_azure.png", dpi=150); print("saved", out / "compare_local_vs_azure.png")