r"""Computational complexity of BP and PC for the person-task head (256 -> 64 -> 2) and the whole system.

1. Counts multiply-accumulates (MACs) EXACTLY by running the same update code as scripts/closed_loop_person.py
   with a counting matrix product, and compares them with the closed-form formulas.
2. Times one update on this machine for several relaxation counts T (shape of the curve only; not a Pi measurement).
3. Shows how PC scales in a general deep network where every hidden layer relaxes (O(T*W)) versus this head.

Usage (project root):  python scripts/complexity.py
Writes logs/system_energy/complexity.json and docs/figures/complexity.png
"""
import json, time
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

D, H, K = 256, 64, 2
W1, W2 = D * H, H * K
W = W1 + W2                                             # 16,512 weights

class Counter:
    macs = 0
def mm(a, b):                                           # matrix product that counts MACs: (m x k) @ (k x n) = m*k*n
    Counter.macs += a.shape[0] * a.shape[1] * b.shape[1]
    return a @ b

def forward(Wt, x):
    h = np.tanh(mm(x, Wt[0].T)); return h, mm(h, Wt[1].T)

def bp_step(Wt, x, t, lr=0.01):                         # identical to closed_loop_person.py, with counted products
    h, y = forward(Wt, x); n = len(x); d2 = y - t; d1 = mm(d2, Wt[1]) * (1 - h ** 2)
    Wt[1] -= lr * mm(d2.T, h) / n; Wt[0] -= lr * mm(d1.T, x) / n

def pc_step(Wt, x, t, T, lr=0.01, eta=0.1, mu1=None):  # identical; mu1 may be reused from the inference pass
    n = len(x); mu1 = mm(x, Wt[0].T) if mu1 is None else mu1; x1 = mu1.copy()
    for _ in range(T):
        f = np.tanh(x1); e2 = t - mm(f, Wt[1].T); e1 = x1 - mu1
        x1 += eta * (-e1 + (1 - f ** 2) * mm(e2, Wt[1]))
    f = np.tanh(x1); e2 = t - mm(f, Wt[1].T); e1 = x1 - mu1
    Wt[1] += lr * mm(e2.T, f) / n; Wt[0] += lr * mm(e1.T, x) / n

def count(fn, *a, **k):
    Counter.macs = 0; fn(*a, **k); return Counter.macs

def main():
    rng = np.random.default_rng(0)
    Wt = [rng.normal(0, 1 / np.sqrt(D), (H, D)), rng.normal(0, 1 / np.sqrt(H), (K, H))]
    x = rng.normal(size=(1, D)); t = np.eye(K)[[1]]
    out = {}
    inf = count(forward, Wt, x)
    bp_full = count(bp_step, [w.copy() for w in Wt], x, t)
    bp_extra = bp_full - inf                              # backward pass only (the edge already did the forward pass)
    print("per photo, counted with the real update code:")
    print(f"  inference (forward)          {inf:8,d}   formula W = D*H + H*K = {W:,}")
    print(f"  BP full (fwd + bwd)          {bp_full:8,d}   formula 2W + H*K = {2*W + W2:,}")
    print(f"  BP backward only             {bp_extra:8,d}   formula W + H*K = {W + W2:,}")
    rows = []
    for T in [0, 1, 2, 5, 10, 20, 50, 100]:
        mu1 = x @ Wt[0].T
        pc_reuse = count(pc_step, [w.copy() for w in Wt], x, t, T, mu1=mu1)   # mu1 reused from inference
        pc_code = count(pc_step, [w.copy() for w in Wt], x, t, T)             # as the code runs it
        formula = W + 2 * W2 * T + W2
        rows.append(dict(T=T, pc_extra_reuse=pc_reuse, pc_as_coded=pc_code, formula=formula, bp_backward=bp_extra,
                         ratio_pc_over_bp=pc_reuse / bp_extra))
        print(f"  PC update T={T:3d}: {pc_reuse:8,d} (mu1 reused; formula W + W2*(2T+1) = {formula:,})  "
              f"as coded {pc_code:8,d}   PC / BP-backward = {pc_reuse / bp_extra:.2f}")
    out["counts"] = dict(inference=inf, bp_full=bp_full, bp_backward=bp_extra, pc=rows,
                         detector_per_photo=5 * 2 * D * 64)

    # timing on this machine (shape only)
    xb = rng.normal(size=(8, D)); tb = np.eye(K)[rng.integers(0, K, 8)]
    def tm(fn, *a, reps=300, **k):
        fn(*a, **k); s = time.perf_counter()
        for _ in range(reps): fn(*a, **k)
        return (time.perf_counter() - s) / reps * 1e3
    globals()["mm"] = lambda a, b: a @ b                # plain products for timing
    Ts = [0, 1, 2, 5, 10, 20, 50, 100]
    t_pc = [tm(pc_step, [w.copy() for w in Wt], xb, tb, T) for T in Ts]
    t_bp = tm(bp_step, [w.copy() for w in Wt], xb, tb)
    out["timing_ms_batch8_this_machine"] = dict(T=Ts, pc=t_pc, bp_full=t_bp)
    print("\ntime per update, batch of 8, THIS machine (not the Pi):", f"BP {t_bp:.3f} ms;",
          ", ".join(f"PC T={T}: {v:.3f}" for T, v in zip(Ts, t_pc)))

    # general deep network where every hidden layer relaxes
    Wg = 6 * 256 * 256                                  # e.g. 6 layers of 256 units
    gen = dict(T=Ts, bp=[3 * Wg] * len(Ts), pc=[Wg + 2 * T * Wg for T in Ts])
    out["general_deep_network"] = dict(W=Wg, **gen)

    Path("logs/system_energy").mkdir(parents=True, exist_ok=True)
    json.dump(out, open("logs/system_energy/complexity.json", "w"), indent=1)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5"})
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    Tp = [r["T"] for r in rows]
    ax[0].plot(Tp, [r["pc_extra_reuse"] for r in rows], "o-", color="#2a78d6", lw=2, label="PC update (on the camera)")
    ax[0].axhline(bp_extra, color="#eb6834", lw=2, label="BP backward pass (same head)")
    ax[0].axhline(inf, color="#8a8a8a", lw=1.5, ls="--", label="inference (both)")
    ax[0].set_ylim(0, None); ax[0].set_xlabel("Relaxation steps T"); ax[0].set_ylabel("Multiply-accumulates per photo (counted)")
    ax[0].set_title("This thesis' head (256-64-2): PC = W + W2(2T+1)"); ax[0].legend(fontsize=8, frameon=False)
    ax[1].plot(Ts, [v / 1e6 for v in gen["pc"]], "o-", color="#2a78d6", lw=2, label="PC: O(T·W)")
    ax[1].plot(Ts, [v / 1e6 for v in gen["bp"]], color="#eb6834", lw=2, label="BP: ≈ 3W, O(W)")
    ax[1].set_xlabel("Relaxation steps T"); ax[1].set_ylabel("Millions of multiply-accumulates per example")
    ax[1].set_title("General deep net (6 × 256×256): every layer relaxes"); ax[1].legend(fontsize=8, frameon=False)
    ax[2].plot(Ts, t_pc, "o-", color="#2a78d6", lw=2, label="PC update"); ax[2].axhline(t_bp, color="#eb6834", lw=2, label="BP full step")
    ax[2].set_xlabel("Relaxation steps T"); ax[2].set_ylabel("Milliseconds per update (batch of 8)")
    ax[2].set_title("Measured on this machine (shape only, not the Pi)"); ax[2].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig("docs/figures/complexity.png", dpi=160)

if __name__ == "__main__":
    main()
