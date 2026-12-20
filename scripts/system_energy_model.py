r"""Whole-system energy model: camera (edge) + network + cloud, for the person-task closed loop.

Why this exists
---------------
The closed-loop experiments COUNT what each strategy does (calculations on the edge, bytes sent and received,
number of cloud learning steps). Earlier, energy was only  E = N_mac*e_mac + N_byte*e_byte , swept over the ratio
rho = e_byte/e_mac. This script adds what that formula leaves out:

  * waiting:  the edge radio stays active while it waits for the cloud's answer (depends on round-trip time),
  * internet speed: the time to push the bytes through the link,
  * the network in between (routers, cables), per byte,
  * the cloud CPU (and its data-centre overhead, PUE) while it computes the update,
  * the real payload format: the implemented server receives JSON text, about 10x bigger than binary fp16.

All inputs are in PARAMS below, each with its source. The edge values (price per calculation, camera cost of a cloud
step on Ethernet and Wi-Fi, round trip, bandwidth) are measured on a Raspberry Pi 5 (docs/ENERGY_MODEL.md, section 8);
the internet and cloud-CPU values are published estimates.

Usage (project root):
  python scripts/system_energy_model.py
  python scripts/system_energy_model.py --results logs/closed_loop/results.json --bandwidth 20
Outputs: logs/system_energy/system_energy.json and four figures in docs/figures/energy_*.png
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------------------------- task geometry
D, H, K = 256, 64, 2                      # head: 256 features -> 64 hidden (tanh) -> 2 outputs
N_PARAMS = D * H + H * K                  # 16,512 weights
B = 8                                     # photos per learning step
SYNC_EVERY = 5                            # cloud sends weights back every 5 BP steps
BYTES_PER_PHOTO_BIN = 2 * D + 1           # 256 features as fp16 + 1-byte label = 513 B (what the experiment counted)
BYTES_PER_PHOTO_JSON = 5307               # measured: mean upload per request in logs/cloud_azure.json (JSON text)
JSON_FACTOR = BYTES_PER_PHOTO_JSON / BYTES_PER_PHOTO_BIN   # ~10.3; also applied to weights sent as JSON (assumption)

BYTES_PER_STEP_JSON = B * BYTES_PER_PHOTO_JSON + 2 * N_PARAMS * JSON_FACTOR / SYNC_EVERY   # ~110,800 B, as built

# Raspberry Pi 5 measurements, 20 Dec 2026 (FNB58 USB meter, scripts/pi_energy_phases.py + scripts/meter_to_energy.py;
# clean power: throttled=0x0, fan fixed, CPU governor 'performance'; 3 Ethernet + 3 Wi-Fi runs). Energy above idle, per step of 8 photos.
PI_PC_STEP_J = dict(median=3.6095e-3, low=3.574e-3, high=3.652e-3)          # 6 runs, T = 20
PI_CLOUD_STEP_J = dict(ethernet=129.047e-3, wifi=135.716e-3)                 # medians of 3 runs each, JSON client as built

def macs_pc_extra(T):                     # extra multiply-accumulates of one PC update, per photo (from the code)
    return T * 4 * H + D * H + H * K

# ----------------------------------------------------------------------------------------------- parameters
PARAMS = {
    # EDGE COMPUTE --------------------------------------------------------------------------------------------
    "e_mac_J": dict(value=PI_PC_STEP_J["median"] / (B * macs_pc_extra(20)),
        low=PI_PC_STEP_J["low"] / (B * macs_pc_extra(20)), high=PI_PC_STEP_J["high"] / (B * macs_pc_extra(20)),
        source="MEASURED on Raspberry Pi 5 (20 Dec 2026): PC step (T=20, 8 photos) = 3.61 mJ above idle, median of 6 runs "
               "(range 3.57-3.65 mJ), divided by its 173,056 counted MACs = 20.9 nJ per MAC (Python/numpy overhead "
               "included). Previous assumption: 1 nJ (0.37-3.7 nJ) from Raspberry Pi 4 load power."),
    # WIRELESS / WIRED LINK -----------------------------------------------------------------------------------
    "wifi_small_e_byte_J": dict(value=6e-6 * 8,
        source="Huang et al., MobiSys 2012: Wi-Fi 6 uJ/bit for 10 KB transfers (smartphone), incl. per-transfer overhead."),
    "wifi_bulk_e_byte_J": dict(value=0.1e-6 * 8,
        source="Huang et al., MobiSys 2012: Wi-Fi 0.1 uJ/bit for 10 MB bulk transfers (smartphone)."),
    "wifi_P_wait_W": dict(value=0.120,
        source="Huang et al., MobiSys 2012: average Wi-Fi tail power 120 mW (radio kept active after a transfer)."),
    "eth_e_byte_J": dict(value=0.0,
        source="BEST CASE FOR THE CLOUD: marginal energy per byte on Ethernet set to 0 (no published Pi value; measure)."),
    "eth_P_wait_W": dict(value=0.0,
        source="BEST CASE FOR THE CLOUD: no extra edge power while waiting on Ethernet (measure)."),
    "eth_measured_e_byte_J": dict(value=PI_CLOUD_STEP_J["ethernet"] / BYTES_PER_STEP_JSON,
        source="MEASURED on Raspberry Pi 5, Ethernet: one cloud BP step (JSON client as built, 8 requests, 307 ms) costs the Pi "
               "129 mJ above idle (0.42 W), median of 3 runs. Spread over the ~110.8 kB the step moves = effective edge "
               "cost per byte, waiting and HTTP/JSON work included."),
    "wifi_measured_e_byte_J": dict(value=PI_CLOUD_STEP_J["wifi"] / BYTES_PER_STEP_JSON,
        source="MEASURED on Raspberry Pi 5, Wi-Fi: one cloud BP step costs the Pi 136 mJ above idle (0.42 W, 319 ms), "
               "median of 3 runs; same per-byte attribution as Ethernet. About 40x below the smartphone value above."),
    "measured_P_wait_W": dict(value=0.0,
        source="Waiting is already inside the measured per-step energy, so no separate waiting term for the measured links."),
    # NETWORK BETWEEN EDGE AND CLOUD --------------------------------------------------------------------------
    "e_net_J_per_byte": dict(value=0.001 * 3.6e6 / 1e9, high=0.06 * 3.6e6 / 1e9,
        source="Cloud Carbon Footprint methodology: 0.001 kWh/GB (value); Aslan et al. 2018, J. Ind. Ecol. 22(4): "
               "0.06 kWh/GB for 2015, halving every ~2 years (high). These are AVERAGE attributions, not marginal."),
    # CLOUD ---------------------------------------------------------------------------------------------------
    "t_server_per_photo_s": dict(value=1.10e-3,
        source="MEASURED: median server compute time per request on the Azure VM (logs/cloud_azure.json)."),
    "rtt_s": dict(value=78.2e-3, local=8.9e-3,
        source="MEASURED: median round-trip time Raspberry Pi 5 -> Azure 78.2 ms (p95 80.6 ms, 30 requests, bench_edge.py, "
               "20 Dec 2026); laptop->Azure was 78.6 ms. Laptop->local server 8.9 ms (24,000 requests)."),
    "vcpu_P_min_W": dict(value=0.78, source="Cloud Carbon Footprint: Azure average minimum watts per vCPU."),
    "vcpu_P_max_W": dict(value=3.76, source="Cloud Carbon Footprint: Azure average maximum watts per vCPU."),
    "n_vcpu": dict(value=1, source="Azure Standard_DS1_v2: 1 vCPU, 3.5 GiB memory (Microsoft Learn, DSv2-series)."),
    "mem_GB": dict(value=3.5 * 1.0737, source="3.5 GiB = 3.76 GB."),
    "mem_W_per_GB": dict(value=0.392, source="Cloud Carbon Footprint: 0.000392 kWh per GB-hour = 0.392 W per GB."),
    "PUE": dict(value=1.185, source="Cloud Carbon Footprint: Azure PUE 1.185 (data-centre overhead: cooling, power)."),
    # LINK SPEED ----------------------------------------------------------------------------------------------
    "bandwidth_bps": dict(value=41.95e6, up=93.45e6, down=41.95e6,
        source="MEASURED from the Raspberry Pi 5 with speedtest-cli (19 Dec 2026): 93.45 Mbit/s up, 41.95 Mbit/s down; "
               "the slower direction is used for both. Previous assumption: 20 Mbit/s."),
    "frame_period_s": dict(value=1 / 30, source="30 frames per second camera."),
}
P = {k: v["value"] for k, v in PARAMS.items()}

LINKS = {   # name: (e_byte, P_wait, payload factor)
    "Ethernet, binary (best case for cloud)": ("eth_e_byte_J", "eth_P_wait_W", 1.0),
    "Wi-Fi bulk rate, binary":                ("wifi_bulk_e_byte_J", "wifi_P_wait_W", 1.0),
    "Wi-Fi small transfers, binary":          ("wifi_small_e_byte_J", "wifi_P_wait_W", 1.0),
    "Wi-Fi small transfers, JSON (as built)": ("wifi_small_e_byte_J", "wifi_P_wait_W", JSON_FACTOR),
    "Ethernet, JSON (measured, Pi 5)":        ("eth_measured_e_byte_J", "measured_P_wait_W", JSON_FACTOR),
    "Wi-Fi, JSON (measured, Pi 5)":           ("wifi_measured_e_byte_J", "measured_P_wait_W", JSON_FACTOR),
}

# ----------------------------------------------------------------------------------------------- per-step model
def bytes_per_bp_step(factor):
    up = B * BYTES_PER_PHOTO_BIN * factor
    down = 2 * N_PARAMS * factor / SYNC_EVERY            # weight sync (fp16) every SYNC_EVERY steps, averaged
    return up, down

def t_round(nbytes, bw, rtt):                             # time from sending until the answer is back
    return rtt + 8 * nbytes / bw + B * P["t_server_per_photo_s"]

def cloud_cpu_J(n_steps=1):                               # INCREMENTAL cloud energy: CPU above idle while computing
    return (P["vcpu_P_max_W"] - P["vcpu_P_min_W"]) * P["n_vcpu"] * B * P["t_server_per_photo_s"] * P["PUE"] * n_steps

def cloud_fixed_W():                                       # the VM's always-on power (idle CPU + memory) x PUE
    return (P["vcpu_P_min_W"] * P["n_vcpu"] + P["mem_GB"] * P["mem_W_per_GB"]) * P["PUE"]

def bp_step_parts(link, bw=None, rtt=None, e_net=None):
    eb_key, pw_key, f = LINKS[link]
    bw = bw or P["bandwidth_bps"]; rtt = rtt or P["rtt_s"]; e_net = P["e_net_J_per_byte"] if e_net is None else e_net
    up, down = bytes_per_bp_step(f); nb = up + down; tr = t_round(nb, bw, rtt)
    return dict(bytes=nb, t_round_s=tr,
                radio_J=nb * P[eb_key],                   # edge: sending + receiving
                wait_J=P[pw_key] * tr,                    # edge: radio active while waiting
                network_J=nb * e_net,                     # routers / cables in between
                cloud_J=cloud_cpu_J())                    # cloud CPU (incremental) x PUE

def pc_step_J(T, e_mac=None):
    return B * macs_pc_extra(T) * (e_mac or P["e_mac_J"])

# ----------------------------------------------------------------------------------------------- stream totals
def stream_totals(res, link, e_net=None):
    eb_key, pw_key, f = LINKS[link]
    e_net = P["e_net_J_per_byte"] if e_net is None else e_net
    tr = bp_step_parts(link)["t_round_s"]
    out = {}
    for s in next(iter(res.values())):
        runs = [r for sc in res for r in res[sc][s]]
        macs = np.mean([r["macs"] for r in runs]); nb = np.mean([(r["up"] + r["down"]) * f for r in runs])
        nbp = np.mean([r["bp_steps"] for r in runs]); acc = np.mean([r["acc_drift"] for r in runs])
        edge = macs * P["e_mac_J"] + nb * P[eb_key] + nbp * P[pw_key] * tr
        system = edge + nb * e_net + nbp * cloud_cpu_J()
        out[s] = dict(acc_drift=acc, macs=macs, bytes=nb, bp_steps=nbp, edge_J=edge, system_J=system)
    return out

# ----------------------------------------------------------------------------------------------- figures
COL = dict(pc="#2a78d6", bp="#eb6834", hybrid="#1baf7a", hybrid_lab="#6250d6", frozen="#8a8a8a", oracle="#e87ba4")
PARTS = [("radio_J", "Edge radio: send + receive", "#2a78d6"), ("wait_J", "Edge radio: waiting for the answer", "#eb6834"),
         ("network_J", "Internet in between", "#1baf7a"), ("cloud_J", "Cloud CPU (x PUE)", "#6250d6")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True})

def fig_per_step(T, out):
    names = list(LINKS); x = np.arange(len(names)); w = 0.26
    pc = pc_step_J(T) * 1e3; lo, hi = pc_step_J(T, PARAMS["e_mac_J"]["low"]) * 1e3, pc_step_J(T, PARAMS["e_mac_J"]["high"]) * 1e3
    edge = [sum(bp_step_parts(n)[k] for k in ("radio_J", "wait_J")) * 1e3 for n in names]
    system = [sum(bp_step_parts(n)[k] for k, *_ in PARTS) * 1e3 for n in names]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w, [pc] * len(x), w, color=COL["pc"], label="PC, learn locally (edge only = whole system)",
           yerr=[[pc - lo] * len(x), [hi - pc] * len(x)], capsize=3, ecolor="#333")
    ax.bar(x, edge, w, color=COL["bp"], label="BP in the cloud: camera's energy only")
    ax.bar(x + w, system, w, color="#b5410f", label="BP in the cloud: whole system (camera + internet + cloud)")
    for i in range(len(x)):
        fmt = lambda v: f"{v:,.0f}" if v >= 10 else f"{v:.2g}"
        if edge[i] > 0: ax.text(x[i], edge[i] * 1.15, fmt(edge[i]), ha="center", fontsize=7)
        else: ax.text(x[i], 1.3e-2, "0\n(best\ncase)", ha="center", fontsize=7.5)
        ax.text(x[i] + w, system[i] * 1.6, fmt(system[i]), ha="center", fontsize=7)
    ax.text(x[0] - w, hi * 1.15, f"{pc:.2g}", ha="center", fontsize=8)
    ax.set_yscale("log"); ax.set_ylim(1e-2, max(system) * 6)
    ax.set_xticks(x); ax.set_xticklabels([n.replace(", ", ",\n") for n in names], fontsize=9)
    ax.set_xlabel("How the camera is connected, and how the data is encoded")
    ax.set_ylabel("Energy for ONE learning step of 8 photos (mJ, log scale)")
    ax.set_title(f"Energy of one learning step: local PC vs cloud BP (person task, T = {T})")
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    ax.text(0.99, 0.97, "PC error bar: measured range over 6 runs on the Pi 5\nNumbers on bars in mJ", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)

def fig_breakdown(out):
    names = list(LINKS); fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, n in enumerate(names):
        p = bp_step_parts(n); tot = sum(p[k] for k, *_ in PARTS); left = 0
        for k, lab, c in PARTS:
            v = 100 * p[k] / tot
            ax.barh(i, v, left=left, color=c, edgecolor="white", linewidth=2, label=lab if i == 0 else None)
            if v >= 6: ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=9)
            left += v
        ax.text(101, i, f"total {tot * 1e3:.3g} mJ", va="center", fontsize=8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=9); ax.invert_yaxis()
    ax.set_xlim(0, 118); ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Share of the whole-system energy of one cloud (BP) learning step (%)")
    ax.set_title("Where the energy of a cloud learning step goes"); ax.grid(axis="y", visible=False)
    ax.legend(ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.2), frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)

def fig_bandwidth(T, out):
    bws = np.logspace(5, 9, 81)                         # 0.1 Mbit/s .. 1 Gbit/s
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for rtt, lab, ls in [(P["rtt_s"], f"Azure (RTT {P['rtt_s'] * 1e3:.1f} ms, measured)", "-"), (PARAMS["rtt_s"]["local"], "nearby server (RTT 8.9 ms, measured)", "--")]:
        ax[0].plot(bws / 1e6, [1e3 * bp_step_parts("Wi-Fi small transfers, binary", bw=b, rtt=rtt)["t_round_s"] for b in bws], ls, color=COL["bp"], lw=2, label=lab + ", binary")
        ax[0].plot(bws / 1e6, [1e3 * bp_step_parts("Wi-Fi small transfers, JSON (as built)", bw=b, rtt=rtt)["t_round_s"] for b in bws], ls, color="#6250d6", lw=2, label=lab + ", JSON")
    ax[0].axhline(1e3 * P["frame_period_s"], color="#333", lw=1); ax[0].text(0.12, 1e3 * P["frame_period_s"] * 1.08, "one video frame at 30 fps (33 ms)", fontsize=8)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("Internet speed, each direction (Mbit/s, log scale)"); ax[0].set_ylabel("Time until the cloud's answer is back (ms, log scale)")
    ax[0].set_title("Round-trip time of one cloud learning step"); ax[0].legend(fontsize=7.5, frameon=False)
    for n, c in [("Ethernet, binary (best case for cloud)", "#8a8a8a"), ("Wi-Fi bulk rate, binary", COL["bp"]), ("Wi-Fi small transfers, JSON (as built)", "#6250d6")]:
        ax[1].plot(bws / 1e6, [1e3 * sum(bp_step_parts(n, bw=b)[k] for k, *_ in PARTS) for b in bws], color=c, lw=2, label="cloud BP, " + n)
    ax[1].axhline(1e3 * pc_step_J(T), color=COL["pc"], lw=2, label="local PC (does not depend on internet speed)")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("Internet speed, each direction (Mbit/s, log scale)"); ax[1].set_ylabel("Whole-system energy per learning step (mJ, log scale)")
    ax[1].set_title("Energy per learning step vs internet speed (Azure RTT)"); ax[1].legend(fontsize=7.5, frameon=False, loc="center right", bbox_to_anchor=(1, 0.4))
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)

def effective_rho(link, e_mac=None):                      # edge-only cost of moving one byte, in MAC-equivalents
    p = bp_step_parts(link); return (p["radio_J"] + p["wait_J"]) / p["bytes"] / (e_mac or P["e_mac_J"])

def fig_rho(res, T, out):
    ratios = np.logspace(0, 5, 201); strats = [s for s in ["frozen", "pc", "bp", "hybrid_lab", "hybrid"] if s in next(iter(res.values()))]
    E = {s: np.array([np.mean([r["macs"] * 1e-9 + (r["up"] + r["down"]) * 1e-9 * q for sc in res for r in res[sc][s]]) * 1e3 for q in ratios]) for s in strats}
    lab = dict(frozen="frozen (no learning)", pc="always PC (local)", bp="always BP (cloud)", hybrid="hybrid, label-free signal", hybrid_lab="hybrid, labelled signal")
    d = E["pc"] - E["bp"]; i = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0][0]
    rstar = np.exp(np.interp(0, [d[i + 1], d[i]][::-1] if d[i] > d[i + 1] else [d[i], d[i + 1]], np.log([ratios[i + 1], ratios[i]]) if d[i] > d[i + 1] else np.log([ratios[i], ratios[i + 1]])))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for s in strats: ax.plot(ratios, E[s], color=COL[s], lw=2, label=lab[s])
    ax.axvline(rstar, color="#333", lw=1, ls="--"); ax.text(rstar * 1.08, ax.get_ylim()[0] if False else E["frozen"][0] * 1.3, f"break-even\nrho* = {rstar:.0f}", fontsize=8)
    ax.axvline(100, color="#333", lw=1, ls=":"); ax.text(108, max(E["bp"]) * 0.25, "rho = 100\n(example: sending\nis expensive)", fontsize=8)
    ymax = max(E["bp"])
    marks = [("Wi-Fi bulk rate", "Wi-Fi bulk rate, binary"), ("Wi-Fi small transfers", "Wi-Fi small transfers, binary")]
    rm = effective_rho("Wi-Fi, JSON (measured, Pi 5)")
    ax.axvline(rm, color="#111", lw=1.5, ls="-.")
    ax.text(rm * 0.92, E["frozen"][0] * 25, f"Wi-Fi, MEASURED\n(Pi 5, edge only)\nrho ~ {rm:,.0f}", fontsize=8, color="#111", ha="right")
    for j, (txt, n) in enumerate(marks):
        r = effective_rho(n)
        if r < ratios[-1]:
            ax.axvline(r, color=COL["bp"], lw=1, alpha=0.7)
            ax.text(r * (1.08 if j == 0 else 0.92), E["frozen"][0] * (1.3 if j == 0 else 4.5), f"{txt}\n(published, edge only)\nrho ~ {r:,.0f}", fontsize=8, color="#7a2e0e", ha="left" if j == 0 else "right")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("rho = e_byte / e_mac : energy to send or receive ONE byte, measured in calculations (log scale)")
    ax.set_ylabel("Camera energy for the whole stream (mJ, log scale)\nassuming one calculation e_mac = 1 nJ")
    ax.set_title(f"Which strategy is cheaper depends on rho (person task, T = {T}, mean of 8 scenarios x 5 seeds)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig); return rstar

# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="logs/closed_loop/results.json")
    ap.add_argument("--bandwidth", type=float, default=None, help="Mbit/s each direction (overrides the assumption)")
    ap.add_argument("--out", default="logs/system_energy"); ap.add_argument("--figs", default="docs/figures")
    a = ap.parse_args()
    if a.bandwidth: P["bandwidth_bps"] = a.bandwidth * 1e6
    R = json.load(open(a.results)); res = R["results"]; T = R["cfg"]["T"]
    Path(a.out).mkdir(parents=True, exist_ok=True); Path(a.figs).mkdir(parents=True, exist_ok=True)

    print(f"Person task, T = {T}. One learning step = {B} photos.")
    print(f"  PC step: {B * macs_pc_extra(T):,} extra MACs -> {pc_step_J(T) * 1e3:.3f} mJ at e_mac = {P['e_mac_J'] * 1e9:g} nJ")
    up, down = bytes_per_bp_step(1.0)
    print(f"  BP step (binary): {up:,.0f} B up + {down:,.0f} B down (average) = {up + down:,.0f} B;  rho* = {B * macs_pc_extra(T) / (up + down):.1f}")
    print(f"  cloud CPU per BP step (incremental, x PUE): {cloud_cpu_J() * 1e3:.1f} mJ;  VM always-on power: {cloud_fixed_W():.2f} W "
          f"= {cloud_fixed_W() * 86400 / 1e3:.0f} kJ per day\n")
    per_step = {}
    print(f"{'link':42s} {'bytes':>8s} {'t_round':>9s} {'radio':>8s} {'wait':>8s} {'network':>8s} {'cloud':>8s} {'edge':>8s} {'system':>8s} {'eff.rho':>9s}   (mJ)")
    for n in LINKS:
        p = bp_step_parts(n); edge = p["radio_J"] + p["wait_J"]; sysJ = edge + p["network_J"] + p["cloud_J"]
        per_step[n] = {**p, "edge_J": edge, "system_J": sysJ, "effective_rho_edge": effective_rho(n)}
        print(f"{n:42s} {p['bytes']:8,.0f} {p['t_round_s'] * 1e3:7.1f}ms {p['radio_J'] * 1e3:8.2f} {p['wait_J'] * 1e3:8.2f} "
              f"{p['network_J'] * 1e3:8.3f} {p['cloud_J'] * 1e3:8.2f} {edge * 1e3:8.2f} {sysJ * 1e3:8.2f} {effective_rho(n):9,.0f}")
    print(f"{'PC step (local), any link':42s} {'0':>8s} {'0':>9s} {'':8s} {'':8s} {'':8s} {'':8s} {pc_step_J(T) * 1e3:8.3f} {pc_step_J(T) * 1e3:8.3f}")
    hi = bp_step_parts("Wi-Fi bulk rate, binary", e_net=PARAMS["e_net_J_per_byte"]["high"])["network_J"]
    print(f"\n  internet share with the HIGH estimate (0.06 kWh/GB): {hi * 1e3:.2f} mJ per binary BP step")

    totals = {n: stream_totals(res, n) for n in LINKS}
    print("\nWhole stream (250 steps), mean over 8 damage scenarios x 5 seeds -- whole-system energy (J) / accuracy during damage")
    print(f"{'strategy':12s} {'acc':>6s} {'BP steps':>9s}", *[f"{n[:26]:>28s}" for n in LINKS])
    for s in totals[next(iter(LINKS))]:
        t0 = totals[next(iter(LINKS))][s]
        print(f"{s:12s} {t0['acc_drift']:6.3f} {t0['bp_steps']:9.0f}", *[f"{totals[n][s]['system_J']:28.3f}" for n in LINKS])

    fig_per_step(T, Path(a.figs) / "energy_per_step.png")
    fig_breakdown(Path(a.figs) / "energy_breakdown_bp.png")
    fig_bandwidth(T, Path(a.figs) / "energy_vs_bandwidth.png")
    rstar = fig_rho(res, T, Path(a.figs) / "energy_vs_rho_person.png")
    print(f"\nbreak-even rho* (from the stream totals): {rstar:.1f}")
    json.dump(dict(T=T, params=PARAMS, per_step=per_step, pc_step_J=pc_step_J(T), cloud_fixed_W=cloud_fixed_W(),
                   rho_star=rstar, stream_totals=totals), open(Path(a.out) / "system_energy.json", "w"), indent=1, default=float)
    print("figures written to", a.figs)

if __name__ == "__main__":
    main()
