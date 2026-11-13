r"""Redraw the closed-loop figures from the saved results, with every axis labelled and rho lines marked.

No experiment is re-run: the curves come from results.json (seed 0) and the energy lines from the counted
MACs and bytes. Usage (project root):
  python scripts/replot_closed_loop.py
Writes docs/figures/cl_person.png and docs/figures/cl_mnist.png (replacing the old versions).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

COL = dict(frozen="#8a8a8a", pc="#2a78d6", bp="#eb6834", hybrid="#1baf7a", hybrid_lab="#6250d6", oracle="#e87ba4")
LAB = dict(frozen="frozen (no learning)", pc="always PC (local)", bp="always BP (cloud)",
           hybrid="hybrid (switches PC/BP)", hybrid_lab="hybrid, labelled signal", hybrid_free="hybrid, label-free signal", oracle="oracle")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True})

def smooth(v, n):                                   # moving average that does not dip at the ends
    v = np.asarray(v, float); k = np.ones(n); return np.convolve(v, k, "same") / np.convolve(np.ones_like(v), k, "same")

def crossing(r, a, b):
    d = np.log(a) - np.log(b); i = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]
    if not len(i): return None
    i = i[0]; t = d[i] / (d[i] - d[i + 1]); return float(np.exp(np.log(r[i]) + t * (np.log(r[i + 1]) - np.log(r[i]))))

def panel_energy(ax, ratios, E, strats, n_photos, unit="photos", names=None):
    names = names or {}
    for s in strats: ax.plot(ratios, E[s], color=COL[s], lw=2, label=names.get(s, LAB[s]))
    rs = crossing(ratios, np.array(E["pc"]), np.array(E["bp"]))
    y0 = min(min(v) for v in E.values())
    if rs:
        ax.axvline(rs, color="#333", lw=1, ls="--"); ax.text(rs * 1.1, y0 * 1.15, f"break-even\nrho* = {rs:.0f}", fontsize=8)
    ax.axvline(100, color="#333", lw=1, ls=":"); ax.text(110, y0 * 3, "rho = 100\n(example)", fontsize=8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("rho = e_byte / e_mac (energy of moving 1 byte,\nin units of one calculation; log scale)")
    ax.set_ylabel(f"Camera energy for the whole stream\n({n_photos:,} {unit}; mJ, log scale; e_mac = 1 nJ)")
    ax.set_title("C. Energy vs the cost ratio rho"); ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    return rs

def shade(ax, episodes, label=True):
    for j, (a, b) in enumerate(episodes):
        ax.axvspan(a, b, color="#000", alpha=0.07, lw=0, label="damaged photos" if (label and j == 0) else None)

def bp_spans(ax, state):
    st = np.asarray(state); on = False; first = True
    for i, v in enumerate(np.append(st, 0)):
        if v and not on: start, on = i, True
        if not v and on:
            ax.axvspan(start, i, ymin=0, ymax=0.06, color=COL["bp"], lw=0, label="hybrid is in cloud (BP) mode" if first else None)
            first = False; on = False

def person(path="logs/closed_loop/results.json", scen="fog_5", out="docs/figures/cl_person.png"):
    R = json.load(open(path)); res, cv = R["results"], R["seed0_curves"][scen]; ep = R["episodes"]; T = R["cfg"]["T"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.9))
    for s in ["frozen", "pc", "bp", "hybrid"]: ax[0].plot(smooth(cv[s]["acc"], 5), color=COL[s], lw=1.6, label=LAB[s])
    shade(ax[0], ep); ax[0].set_ylim(0, 1.02)
    ax[0].set_xlabel("Learning step (time; each step = 8 new photos)")
    ax[0].set_ylabel("Accuracy: share of photos classified correctly\nbefore learning from them (5-step average)")
    ax[0].set_title(f"A. Accuracy on the stream (damage: {scen.replace('_', ', severity ')}; seed 0)"); ax[0].legend(fontsize=7.5, frameon=False, loc="lower left")
    ax[1].plot(cv["hybrid"]["wf"], color="#222", lw=1.4, label="surprise signal (label-free free energy)")
    shade(ax[1], ep); bp_spans(ax[1], cv["hybrid"]["state"])
    ax[1].set_xlabel("Learning step (time; each step = 8 new photos)")
    ax[1].set_ylabel("Windowed free energy of the detector\n(5-step mean; higher = photos look more unusual)")
    ax[1].set_title("B. What the hybrid controller sees and does"); ax[1].legend(fontsize=7.5, frameon=False, loc="upper right")
    ratios = np.logspace(0, 3, 121); strats = ["frozen", "pc", "bp", "hybrid_lab", "hybrid"]
    E = {s: [np.mean([r["macs"] * 1e-9 + (r["up"] + r["down"]) * 1e-9 * q for sc in res for r in res[sc][s]]) * 1e3 for q in ratios] for s in strats}
    rs = panel_energy(ax[2], ratios, E, strats, R["steps"] * R["batch"], names={"hybrid": LAB["hybrid_free"]})
    fig.suptitle(f"Person present / absent (COCO + YOLOv8n features), closed loop, T = {T} relaxation steps", fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig); return rs

def mnist(path="experiments/mnist_closed_loop/results_T5_lr0.01/results.json", out="docs/figures/cl_mnist.png"):
    R = json.load(open(path)); res, cv = R["results"], R["seed0_curves"]; ep = [(a, b) for a, b, _ in R["episodes"]]
    cfg = R["cfg"]; fig, ax = plt.subplots(1, 3, figsize=(17, 4.9))
    for s in ["frozen", "pc", "bp", "hybrid"]: ax[0].plot(smooth(cv[s]["acc"], 10), color=COL[s], lw=1.6, label=LAB[s])
    shade(ax[0], ep)
    for a, b, k in R["episodes"]: ax[0].text((a + b) / 2, 0.97, k, fontsize=8, ha="center")
    ax[0].set_ylim(0, 1.02)
    ax[0].set_xlabel(f"Learning step (time; each step = {cfg['B']} new digits)")
    ax[0].set_ylabel("Accuracy: share of digits classified correctly\nbefore learning from them (10-step average)")
    ax[0].set_ylim(0, 1.05); ax[0].set_title("A. Accuracy on the drifting stream (seed 0)"); ax[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    ax[1].plot(cv["hybrid"]["win"], color="#222", lw=1.4, label="surprise signal (free energy, uses revealed labels)")
    shade(ax[1], ep); bp_spans(ax[1], cv["hybrid"]["state"])
    ax[1].set_xlabel(f"Learning step (time; each step = {cfg['B']} new digits)")
    ax[1].set_ylabel("Windowed free energy = 0.5 x squared output error\n(5-step mean; higher = more mistakes)")
    ax[1].set_title("B. What the hybrid controller sees and does"); ax[1].legend(fontsize=7.5, frameon=False, loc="upper right")
    ratios = np.logspace(0, 3, 121); strats = ["frozen", "pc", "bp", "hybrid"]
    E = {s: [np.mean([r["macs"] * 1e-9 + (r["up"] + r["down"]) * 1e-9 * q for r in res[s]]) * 1e3 for q in ratios] for s in strats}
    rs = panel_energy(ax[2], ratios, E, strats, cfg["steps"] * cfg["B"], unit="digits")
    fig.suptitle(f"MNIST feasibility test, closed loop, T = {cfg['T']} relaxation steps, learning rate {cfg['lr']}", fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig); return rs

if __name__ == "__main__":
    print("person rho* =", round(person(), 1)); print("MNIST rho* =", round(mnist(), 1))
