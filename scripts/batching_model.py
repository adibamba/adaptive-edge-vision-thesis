r"""Frame by frame vs in batches: energy and delay of the cloud (BP) route when the camera saves up k learning steps
and sends them in one request.

Same parameters as scripts/system_energy_model.py (person task, Wi-Fi, Azure). One learning step = 8 photos.
Per request:  bytes = k * 8 * 513 (features + labels, fp16)  +  33,024 (updated weights, fp16, sent back once)
              round trip = RTT + 8 * bytes / bandwidth + k * 8 * t_server
Wi-Fi energy per byte depends on the size of the transfer: interpolated (log-log) between Huang et al. 2012's
6 uJ/bit for 10 KB transfers and 0.1 uJ/bit for 10 MB transfers.
Delay until the improved model is back on the camera = time to collect k*8 photos at 30 fps + round trip.

Usage (project root):  python scripts/batching_model.py
Writes logs/system_energy/batching.json and docs/figures/energy_batching.png
"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

B, D, H, K = 8, 256, 64, 2
N_PARAMS = D * H + H * K
# rtt, bandwidth and e_mac MEASURED on the Raspberry Pi 5 (20 Dec 2026, see docs/ENERGY_MODEL.md section 8);
# the Wi-Fi energy per byte below is still the published size-dependent curve (Huang et al. 2012).
P = dict(rtt=0.0782, t_server=1.10e-3, bandwidth=41.95e6, p_wait=0.12, e_net=3.6e-6,
         p_max=3.76, p_min=0.78, pue=1.185, e_mac=3.6095e-3 / (B * (20 * 4 * H + D * H + H * K)), fps=30)

def wifi_e_byte(nbytes):
    x = np.clip(np.log10(nbytes), 4, 7)
    return 8 * 10 ** np.interp(x, [4, 7], [np.log10(6e-6), np.log10(0.1e-6)])

def row(k):
    nb = k * B * (2 * D + 1) + 2 * N_PARAMS
    tr = P["rtt"] + 8 * nb / P["bandwidth"] + k * B * P["t_server"]
    eb = wifi_e_byte(nb)
    camera = (nb * eb + P["p_wait"] * tr) / k
    system = camera + nb * P["e_net"] / k + (P["p_max"] - P["p_min"]) * B * P["t_server"] * P["pue"]
    return dict(steps_per_request=k, photos=k * B, bytes=nb, round_trip_s=tr, wifi_uJ_per_byte=eb * 1e6,
                camera_mJ_per_step=camera * 1e3, system_mJ_per_step=system * 1e3, delay_s=k * B / P["fps"] + tr)

def main():
    pc = B * (20 * 4 * H + D * H + H * K) * P["e_mac"] * 1e3
    ks = [1, 5, 25, 125, 1250]; rows = [row(k) for k in ks]
    print(f"local PC step: {pc:.2f} mJ, update available immediately")
    print(f"{'photos':>7} {'camera mJ/step':>15} {'system mJ/step':>15} {'x local PC':>11} {'delay':>9}")
    for r in rows:
        print(f"{r['photos']:7d} {r['camera_mJ_per_step']:15.1f} {r['system_mJ_per_step']:15.1f} {r['system_mJ_per_step']/pc:11.0f} {r['delay_s']:8.1f}s")
    Path("logs/system_energy").mkdir(parents=True, exist_ok=True)
    json.dump(dict(params=P, pc_step_mJ=pc, rows=rows), open("logs/system_energy/batching.json", "w"), indent=1)

    x = [r["photos"] for r in rows]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5"})
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].plot(x, [r["camera_mJ_per_step"] for r in rows], "o-", color="#eb6834", lw=2, label="cloud BP: camera only")
    ax[0].plot(x, [r["system_mJ_per_step"] for r in rows], "s-", color="#b5410f", lw=2, label="cloud BP: whole system")
    ax[0].axhline(pc, color="#2a78d6", lw=2, label="local PC (camera = whole system)")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("Photos sent per message (log scale; 8 = after every learning step)")
    ax[0].set_ylabel("Energy per learning step of 8 photos (mJ, log scale)")
    ax[0].set_title("Energy: batching helps, but never beats local PC"); ax[0].legend(fontsize=8, frameon=False)
    ax[1].plot(x, [r["delay_s"] for r in rows], "o-", color="#6250d6", lw=2, label="cloud BP")
    ax[1].axhline(1 / P["fps"], color="#2a78d6", lw=2, label="local PC (next frame, 33 ms)")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("Photos sent per message (log scale; 8 = after every learning step)")
    ax[1].set_ylabel("Time until the improved model is on the camera (s, log scale)")
    ax[1].set_title("Delay: batching makes the help arrive late"); ax[1].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig("docs/figures/energy_batching.png", dpi=160)

if __name__ == "__main__":
    main()
