r"""City-scale energy model: many slow distributed edge devices vs one centralised high-end cloud service.

Question (supervisor): how do the energy costs scale with the number of cameras, e.g. 1,000 cameras in a city with a
probability distribution of image corruption, given that edge learning runs on a low-power ARM CPU while the cloud uses a
share of a high-end GPU server?

Model (one simulated day, 1-minute slots, seeded):
  * Each camera i has its own local damage probability p_i ~ Beta(a, b) per minute (dirt, glare, night, rain);
    mean a / (a + b). On top, city-wide smog events (n per day, given length) degrade each camera with probability q.
    Smog makes the damage CORRELATED: many cameras need help at the same time, which sets the cloud's peak load.
  * A degraded camera adapts with r learning steps per minute (8 photos per step).
  * Learned part: 'head' = this thesis' 256-64-2 head (exact counts); 'deep' = a general learned part of W weights where
    every layer relaxes (PC ~ (2T+1) W, BP backward ~ 2 W, BP full ~ 3 W per photo).
  Strategies, energy per camera per day:
  * EDGE-PC : every camera learns locally with PC on its ARM CPU          (calculations x e_mac_edge)
  * EDGE-BP : every camera learns locally with BP on its ARM CPU          (calculations x e_mac_edge)
  * CLOUD-BP: cameras send features to a shared GPU service              (camera radio + waiting + internet + GPU x PUE)
              + server idle power, either PEAK-PROVISIONED (servers on all day, sized for the worst minute)
                or AUTOSCALED (servers on only in the minutes they are needed).
All parameters are in PARAMS with their source or "ASSUMPTION". Results are estimates, not measurements.

Usage (project root):  python scripts/fleet_model.py
Writes logs/system_energy/fleet.json and docs/figures/fleet_*.png
"""
import json, math
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

D, H, K, B = 256, 64, 2, 8
W_HEAD, W2_HEAD = D * H + H * K, H * K
PARAMS = {
    "beta_a": (1.5, "ASSUMPTION: local damage probability per camera ~ Beta(1.5, 13.5): mean 10 %, some cameras much worse"),
    "beta_b": (13.5, "ASSUMPTION"),
    "smog_events_per_day": (1, "ASSUMPTION: one smog/fog episode per day"),
    "smog_minutes": (180, "ASSUMPTION: lasting 3 hours"),
    "smog_reach": (0.7, "ASSUMPTION: 70 % of cameras degraded during smog"),
    "steps_per_min": (60, "ASSUMPTION: one learning step (8 photos) per second while degraded"),
    "T": (20, "relaxation steps, as in the experiments"),
    "e_mac_edge_J": (3.6095e-3 / (B * (W_HEAD + W2_HEAD * 41)), "MEASURED Raspberry Pi 5, 20 Dec 2026: PC step (T=20, 8 photos) 3.61 mJ above idle "
                     "/ its 174,080 counted MACs = 20.7 nJ per MAC for PC (Python/numpy overhead included; earlier assumption 1 nJ)"),
    "e_mac_edge_bp_J": (1.065e-3 / (B * (W_HEAD + W2_HEAD)), "MEASURED Raspberry Pi 5, 20 Dec 2026: on-device BP step (8 photos) 1.07 mJ above idle "
                        "/ 133,120 backward-pass MACs = 8.0 nJ per MAC for BP"),
    "e_mac_gpu_J": (13e-12, "NVIDIA A100: 312 TFLOP/s FP16 tensor at 400 W -> 2.6 pJ/MAC at peak; ASSUMPTION 20 % utilisation for small online updates -> 13 pJ/MAC"),
    "gpu_server_idle_W": (250.0, "ASSUMPTION: one GPU plus its share of the host, idle"),
    "server_capacity_steps_per_s": (1000.0, "ASSUMPTION: request handling limits one server to ~1,000 learning steps/s for a tiny head"),
    "PUE": (1.185, "Cloud Carbon Footprint, Azure"),
    "e_byte_cam_J": (1.225e-6, "MEASURED Raspberry Pi 5, Wi-Fi: one cloud step (as built) 136 mJ above idle / ~110.8 kB moved = 1.23 uJ per byte, "
                     "waiting included (earlier: Huang et al. 2012 Wi-Fi bulk 0.8 uJ/B + 0.12 W tail)"),
    "e_net_J_per_byte": (3.6e-6, "Cloud Carbon Footprint, 0.001 kWh/GB"),
    "p_wait_W": (0.0, "waiting is inside the measured per-byte cost above"),
    "rtt_s": (0.0782, "MEASURED Raspberry Pi 5 -> Azure median (laptop: 78.6 ms)"),
    "sync_every": (5, "weights sent back every 5 cloud steps, as in the experiments"),
    "vcpu_dyn_W": (2.98, "Cloud Carbon Footprint, Azure: 3.76 - 0.78 W per busy vCPU"),
    "t_request_per_photo_s": (1.10e-3, "MEASURED: server time per photo on the Azure VM (request handling dominates)"),
}
P = {k: v[0] for k, v in PARAMS.items()}

def per_photo_macs(kind, W):
    if kind == "head":
        return dict(pc=W_HEAD + W2_HEAD * (2 * P["T"] + 1), bp_bwd=W_HEAD + W2_HEAD, bp_full=2 * W_HEAD + W2_HEAD, W=W_HEAD)
    return dict(pc=(2 * P["T"] + 1) * W, bp_bwd=2 * W, bp_full=3 * W, W=W)

def simulate_degradation(N, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.beta(P["beta_a"], P["beta_b"], N)
    deg = rng.random((1440, N)) < p                              # independent local damage, per minute
    for _ in range(int(P["smog_events_per_day"])):
        s = rng.integers(0, 1440 - P["smog_minutes"]); hit = rng.random(N) < P["smog_reach"]
        deg[s:s + int(P["smog_minutes"]), :] |= hit
    return deg, p

def energy(N, kind="head", W=W_HEAD, seed=0, deg=None, sync_every=None):
    sync_every = sync_every or P["sync_every"]
    m = per_photo_macs(kind, W)
    if deg is None: deg, _ = simulate_degradation(N, seed)
    steps_cam = deg.sum(0) * P["steps_per_min"]                  # learning steps per camera per day
    steps_min = deg.sum(1) * P["steps_per_min"]                  # learning steps per minute across the city
    total_steps = steps_cam.sum()
    e_edge_pc = total_steps * B * m["pc"] * P["e_mac_edge_J"]
    e_edge_bp = total_steps * B * m["bp_bwd"] * P["e_mac_edge_bp_J"]
    nbytes = B * (2 * D + 1) + 2 * m["W"] / sync_every
    t_round = P["rtt_s"] + 8 * nbytes / 20e6
    per_step_comm = nbytes * (P["e_byte_cam_J"] + P["e_net_J_per_byte"]) + P["p_wait_W"] * t_round
    per_step_gpu = B * m["bp_full"] * P["e_mac_gpu_J"] * P["PUE"]
    per_step_req = B * P["t_request_per_photo_s"] * P["vcpu_dyn_W"] * P["PUE"]   # shared cloud: busy CPU time per request
    e_cloud_dyn = total_steps * (per_step_comm + per_step_gpu)
    e_cloud_shared = total_steps * (per_step_comm + per_step_gpu + per_step_req)
    servers_per_min = np.ceil(steps_min / 60 / P["server_capacity_steps_per_s"])
    peak_servers = max(1, int(servers_per_min.max()))
    e_idle_peak = peak_servers * P["gpu_server_idle_W"] * P["PUE"] * 86400
    e_idle_auto = servers_per_min.sum() * 60 * P["gpu_server_idle_W"] * P["PUE"]
    per = lambda e: e / N
    return dict(N=N, kind=kind, W=m["W"], degraded_fraction=float(deg.mean()), peak_cameras=int(deg.sum(1).max()),
                peak_servers=peak_servers, mean_servers=float(servers_per_min.mean()),
                J_per_cam_day=dict(edge_pc=per(e_edge_pc), edge_bp=per(e_edge_bp),
                                   cloud_shared=per(e_cloud_shared), cloud_autoscaled=per(e_cloud_dyn + e_idle_auto), cloud_peak=per(e_cloud_dyn + e_idle_peak),
                                   cloud_comm_only=per(total_steps * per_step_comm), cloud_gpu_only=per(total_steps * per_step_gpu)),
                load_per_min=deg.sum(1).tolist())

def main():
    out = {"params": {k: {"value": v[0], "source": v[1]} for k, v in PARAMS.items()}}
    Ns = [1, 10, 100, 1000, 10000]
    rows = [energy(N) for N in Ns]
    out["scaling_head"] = [{k: v for k, v in r.items() if k != "load_per_min"} for r in rows]
    print("THIS THESIS' HEAD (16,512 weights), energy per camera per day (J):")
    print(f"{'cameras':>8} {'degraded':>9} {'peak srv':>9} {'edge PC':>9} {'edge BP':>9} {'cld shared':>11} {'cld own,auto':>13} {'cld own,peak':>13}")
    for r in rows:
        j = r["J_per_cam_day"]
        print(f"{r['N']:8d} {r['degraded_fraction']*100:8.1f}% {r['peak_servers']:9d} {j['edge_pc']:9.1f} {j['edge_bp']:9.1f} {j['cloud_shared']:11.1f} {j['cloud_autoscaled']:13.1f} {j['cloud_peak']:13.1f}")
    # crossover vs size of the learned part, N = 1000
    deg, p = simulate_degradation(1000, 0)
    Ws = np.logspace(3, 8, 41)
    cx = [energy(1000, "deep", int(w), deg=deg, sync_every=600) for w in Ws]   # weights back every 10 minutes
    out["crossover_N1000"] = [dict(W=int(w), **c["J_per_cam_day"]) for w, c in zip(Ws, cx)]
    def cross(a, b):
        d = np.log([c["J_per_cam_day"][a] for c in cx]) - np.log([c["J_per_cam_day"][b] for c in cx]); i = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]
        return float(Ws[i[0]]) if len(i) else None
    out["crossover_W"] = dict(edge_pc_vs_cloud=cross("edge_pc", "cloud_shared"), edge_bp_vs_cloud=cross("edge_bp", "cloud_shared"))
    print("\nlearned part size where a SHARED cloud (weights back every 10 min) becomes cheaper, 1,000 cameras:")
    print(f"  vs edge PC : {out['crossover_W']['edge_pc_vs_cloud']:,.0f} weights" if out['crossover_W']['edge_pc_vs_cloud'] else "  vs edge PC : none in range")
    print(f"  vs edge BP : {out['crossover_W']['edge_bp_vs_cloud']:,.0f} weights" if out['crossover_W']['edge_bp_vs_cloud'] else "  vs edge BP : none in range")
    Path("logs/system_energy").mkdir(parents=True, exist_ok=True); json.dump(out, open("logs/system_energy/fleet.json", "w"), indent=1)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5"})
    C = dict(edge_pc="#2a78d6", edge_bp="#1baf7a", cloud_shared="#eda100", cloud_autoscaled="#eb6834", cloud_peak="#b5410f")
    L = dict(edge_pc="edge: PC on each camera (ARM)", edge_bp="edge: BP on each camera (ARM)", cloud_shared="cloud: rented share, pay per use", cloud_autoscaled="cloud: own GPU servers, autoscaled", cloud_peak="cloud: own GPU servers, sized for peak")
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    load = np.array(rows[3]["load_per_min"]) / 1000 * 100
    ax[0].plot(np.arange(1440) / 60, load, color="#6250d6", lw=1.2)
    ax[0].set_xlabel("Time of day (hours)"); ax[0].set_ylabel("Cameras needing to learn (% of 1,000)")
    ax[0].set_title("City load: independent damage + one smog episode"); ax[0].set_xlim(0, 24); ax[0].set_ylim(0, 100)
    for s in ["edge_pc", "edge_bp", "cloud_shared", "cloud_autoscaled", "cloud_peak"]:
        ax[1].plot(Ns, [r["J_per_cam_day"][s] for r in rows], "o-", color=C[s], lw=2, label=L[s])
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("Number of cameras in the city (log scale)")
    ax[1].set_ylabel("Energy per camera per day (J, log scale)"); ax[1].set_title("This thesis' head (16,512 weights)"); ax[1].legend(fontsize=8, frameon=False)
    for s in ["edge_pc", "edge_bp", "cloud_shared"]:
        ax[2].plot(Ws, [c["J_per_cam_day"][s] for c in cx], color=C[s], lw=2, label=L[s])
    ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel("Size of the learned part (weights, log scale); weights sent back every 10 min")
    ax[2].set_ylabel("Energy per camera per day (J, log scale)"); ax[2].set_title("1,000 cameras, larger learned part (every layer relaxes)"); ax[2].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig("docs/figures/fleet_scaling.png", dpi=160)

if __name__ == "__main__":
    main()
