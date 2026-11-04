r"""Verify the BP/PC code against independent references. Run from the project root:
  python scripts/verify_gradients.py

A. (numpy only) EVERY entry of the BP update is compared with a finite-difference gradient, and the PC update
   is compared with the same true gradient.  Not one weight: all 21,504 weights of the 256->64->80 network.
B. (needs torch) the same gradient is compared with PyTorch autograd, and the hand-written Adam step used in
   learning_evidence.py is compared with torch.optim.Adam on the Azure head Linear(256,80) + cross-entropy.
"""
import importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pc_vs_bp", ROOT / "src" / "learning" / "pc_vs_bp.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-30))

# ------------------------------------------------------------------ A. finite differences over ALL weights
print("A. full-gradient check against finite differences (all weights)")
for trial in range(2):
    r = np.random.default_rng(10 + trial)
    W1, W2 = m.init_weights(seed=10 + trial)
    x, y = r.standard_normal(256), np.eye(80)[int(r.integers(80))]
    d1, d2 = m.bp_update(W1, W2, x, y)                       # = minus the gradient
    fd1, fd2 = np.zeros_like(W1), np.zeros_like(W2); h = 1e-6
    for W, fd in ((W1, fd1), (W2, fd2)):
        for idx in np.ndindex(*W.shape):
            old = W[idx]
            W[idx] = old + h; lp = m.loss(W1, W2, x, y)
            W[idx] = old - h; lm = m.loss(W1, W2, x, y)
            W[idx] = old; fd[idx] = -(lp - lm) / (2 * h)     # minus gradient
    bp = np.concatenate([d1.ravel(), d2.ravel()]); true = np.concatenate([fd1.ravel(), fd2.ravel()])
    pc = np.concatenate([a.ravel() for a in m.pc_update(W1, W2, x, y)])
    print(f"  trial {trial}: entries={bp.size}  max|BP - finite-diff| = {np.abs(bp - true).max():.2e}"
          f"   relative error = {np.linalg.norm(bp - true) / np.linalg.norm(true):.2e}"
          f"   cosine(PC, true gradient) = {cos(pc, true):.3f}")
    assert np.abs(bp - true).max() < 1e-6

# ------------------------------------------------------------------ B. against PyTorch
try:
    import torch
except Exception:
    print("\nB. skipped: torch is not installed in this environment (python -m pip install torch)")
    raise SystemExit(0)
print("\nB. PyTorch checks")
torch.set_default_dtype(torch.float64)
W1t = torch.tensor(W1, requires_grad=True); W2t = torch.tensor(W2, requires_grad=True)
L = 0.5 * ((torch.tensor(y) - W2t @ torch.tanh(W1t @ torch.tensor(x))) ** 2).sum(); L.backward()
ag = -np.concatenate([W1t.grad.numpy().ravel(), W2t.grad.numpy().ravel()])
print(f"  autograd vs hand-written BP: max abs diff = {np.abs(ag - bp).max():.2e}   cosine(PC, autograd) = {cos(pc, ag):.3f}")
assert np.abs(ag - bp).max() < 1e-9

def numpy_adam(W, b, X, Y, steps, lr=1e-3):
    mW, vW, mb, vb = np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b); losses = []
    for t in range(1, steps + 1):
        x, yy = X[(t - 1) % len(X)], Y[(t - 1) % len(X)]
        z = W @ x + b; z = z - z.max(); p = np.exp(z) / np.exp(z).sum(); losses.append(float(-np.log(p[yy])))
        g = p.copy(); g[yy] -= 1; gW, gb = np.outer(g, x), g
        for P, G, mm, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
            mm *= 0.9; mm += 0.1 * G; vv *= 0.999; vv += 0.001 * G * G
            P -= lr * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    return np.array(losses)
torch.manual_seed(0)
lin = torch.nn.Linear(256, 80); opt = torch.optim.Adam(lin.parameters(), lr=1e-3)
rr = np.random.default_rng(3); X = rr.standard_normal((63, 256)); Yl = rr.integers(0, 80, 63)
Wn, bn = lin.weight.detach().numpy().copy(), lin.bias.detach().numpy().copy()
ln = numpy_adam(Wn, bn, X, Yl, 400); lt = []
for t in range(400):
    xt, yt = torch.tensor(X[t % 63]).unsqueeze(0), torch.tensor([int(Yl[t % 63])])
    opt.zero_grad(); loss = torch.nn.functional.cross_entropy(lin(xt), yt); loss.backward(); opt.step(); lt.append(float(loss))
print(f"  numpy Adam vs torch.optim.Adam over 400 steps: max loss diff = {np.abs(ln - np.array(lt)).max():.2e}"
      f"   max weight diff = {np.abs(Wn - lin.weight.detach().numpy()).max():.2e}")
assert np.abs(Wn - lin.weight.detach().numpy()).max() < 1e-8
print("all checks passed")