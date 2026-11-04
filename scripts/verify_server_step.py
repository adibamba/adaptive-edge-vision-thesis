r"""Check that ONE server step equals the numpy BP step used in the PC-vs-BP comparison. Needs torch.
Run from the project root:   python scripts\verify_server_step.py
(1) the server's weights after bp_step == weights + lr * bp_update(...)   (same maths in two codebases)
(2) /eval-style forward pass changes no weight and gives the same loss as numpy
"""
import importlib.util
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
def load(name, rel):
    s = importlib.util.spec_from_file_location(name, ROOT / rel); mod = importlib.util.module_from_spec(s); s.loader.exec_module(mod); return mod
srv, m = load("azure_server", "server/azure_server.py"), load("pc_vs_bp", "src/learning/pc_vs_bp.py")

net, opt = srv.build(seed=0)
W1 = net.l1.weight.detach().cpu().numpy().astype(np.float64); W2 = net.l2.weight.detach().cpu().numpy().astype(np.float64)
r = np.random.default_rng(0); x = r.standard_normal(256).astype(np.float32); label = 1; y = np.eye(srv.N_CLASSES)[label]

d1, d2 = m.bp_update(W1, W2, x.astype(np.float64), y)
exp1, exp2 = W1 + srv.LR * d1, W2 + srv.LR * d2
loss_server = srv.bp_step(net, opt, torch.tensor(x)[None], torch.tensor([label]))
got1, got2 = net.l1.weight.detach().cpu().numpy(), net.l2.weight.detach().cpu().numpy()
print(f"loss before update: server {loss_server:.6f}   numpy {m.loss(W1, W2, x.astype(np.float64), y):.6f}")
print(f"after one step: max|W1 server - numpy| = {np.abs(got1 - exp1).max():.2e}   max|W2 server - numpy| = {np.abs(got2 - exp2).max():.2e}")
assert np.abs(got1 - exp1).max() < 1e-5 and np.abs(got2 - exp2).max() < 1e-5

before = [p.detach().clone() for p in net.parameters()]
X = r.standard_normal((20, 256)).astype(np.float32); L = r.integers(0, srv.N_CLASSES, 20)
net.eval()
with torch.no_grad():
    out = net(torch.tensor(X)); l = srv.sq_loss(out, torch.tensor(L)).mean().item()
same = all(torch.equal(b, p.detach()) for b, p in zip(before, net.parameters()))
Wn1, Wn2 = net.l1.weight.detach().cpu().numpy().astype(np.float64), net.l2.weight.detach().cpu().numpy().astype(np.float64)
ln = float(np.mean([m.loss(Wn1, Wn2, X[i].astype(np.float64), np.eye(srv.N_CLASSES)[L[i]]) for i in range(20)]))
print(f"forward-only eval: weights unchanged = {same}   loss server-side {l:.6f}   numpy {ln:.6f}")
assert same and abs(l - ln) < 1e-5
print("all checks passed")