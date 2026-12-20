"""RQ3 summary for the MNIST closed loop: hybrid controller vs blind periodic switchers, energy at the Pi 5 measured values.
Reads results_periodic_T*/results.json (run with --periodic). Energy = MACs * e_mac + bytes * rho * e_mac,
e_mac = 20.86 nJ (measured PC step, Raspberry Pi 5), rho = 59 (measured camera cost of a cloud byte, Wi-Fi).
Usage: python rq3_summary.py results_periodic_T2 results_periodic_T5
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
E_MAC, RHO = 20.86e-9, 59.0
def E(r): return (r["macs"] + (r["up"] + r["down"]) * RHO) * E_MAC
dirs = sys.argv[1:] or ["results_periodic_T2", "results_periodic_T5"]
fig, ax = plt.subplots(1, len(dirs), figsize=(6 * len(dirs), 4.6), squeeze=False); summary = {}
for j, dname in enumerate(dirs):
    R = json.load(open(Path(dname) / "results.json")); res = R["results"]; steps = R["cfg"]["steps"]
    rows = {s: dict(duty=np.mean([r["bp_steps"] for r in v]) / steps, acc_drift=np.mean([r["acc_drift"] for r in v]),
                    acc_all=np.mean([r["acc_all"] for r in v]), E_J=np.mean([E(r) for r in v])) for s, v in res.items()}
    per = sorted([s for s in rows if s.startswith("periodic_")] + ["pc", "bp"], key=lambda s: rows[s]["duty"])
    xs = np.array([rows[s]["duty"] for s in per]); ya = np.array([rows[s]["acc_drift"] for s in per]); ye = np.array([rows[s]["E_J"] for s in per])
    # paired per seed at matched duty cycle
    diffs = []
    for i, r in enumerate(res["hybrid"]):
        xi = np.array([res[s][i]["bp_steps"] / steps for s in per]); yi = np.array([res[s][i]["acc_drift"] for s in per])
        diffs.append(r["acc_drift"] - float(np.interp(r["bp_steps"] / steps, xi, yi)))
    o = np.argsort(ye); acc_at_E = float(np.interp(rows["hybrid"]["E_J"], ye[o], ya[o]))
    summary[dname] = dict(T=R["cfg"]["T"], rows=rows, hybrid_minus_periodic_same_duty=dict(mean=float(np.mean(diffs)), per_seed=diffs),
                          periodic_acc_at_hybrid_energy=acc_at_E)
    print(f"\n{dname} (T = {R['cfg']['T']}), energy with e_mac 20.86 nJ, rho 59")
    print(f"{'strategy':14s} duty   acc_drift  acc_all   energy (J)")
    for s in ["pc", "bp", "hybrid", "oracle"] + [s for s in per if s.startswith("periodic")]:
        v = rows[s]; print(f"{s:14s} {v['duty']:.2f}   {v['acc_drift']:.3f}     {v['acc_all']:.3f}     {v['E_J']:7.1f}")
    print(f"hybrid minus periodic at the same duty cycle: {np.mean(diffs):+.3f} (per seed {np.round(diffs, 3).tolist()})")
    print(f"periodic accuracy at the hybrid's energy ({rows['hybrid']['E_J']:.1f} J): {acc_at_E:.3f}  vs hybrid {rows['hybrid']['acc_drift']:.3f}")
    a = ax[0][j]; a.plot(ye, ya, "o-", color="#7f7f7f", label="periodic switcher (always-PC ... always-BP)")
    for s, c, m in [("hybrid", "#2ca02c", "*"), ("oracle", "#9467bd", "s")]: a.plot(rows[s]["E_J"], rows[s]["acc_drift"], m, ms=13, color=c, label=s)
    a.annotate("always-PC", (rows["pc"]["E_J"], rows["pc"]["acc_drift"]), fontsize=8); a.annotate("always-BP", (rows["bp"]["E_J"], rows["bp"]["acc_drift"]), fontsize=8)
    a.set_title(f"MNIST closed loop, T = {R['cfg']['T']}"); a.set_xlabel("edge energy per stream (J, Pi 5 measured values)"); a.set_ylabel("accuracy during drift"); a.grid(alpha=.3); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig("rq3_mnist.png", dpi=150); json.dump(summary, open("rq3_summary.json", "w"), indent=1); print("saved rq3_mnist.png, rq3_summary.json")
