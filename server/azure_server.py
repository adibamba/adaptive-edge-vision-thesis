"""Cloud backpropagation server (v2): the SAME network and loss as src/learning/pc_vs_bp.py.

Network : 256 -> 64 (tanh) -> N_CLASSES, no biases        (default N_CLASSES = 2: person absent / present)
Loss    : 0.5 * || one_hot(label) - output ||^2             (squared error, as in the PC-vs-BP comparison)
Update  : plain SGD, learning rate BP_LR (default 0.02)     -> one request = one BP step on one photo
So one cloud step here equals src/learning/pc_vs_bp.py::bp_update (checked by scripts/verify_server_step.py).

Endpoints
  GET  /health                    status, device, model settings
  POST /api/v1/cloud_bp_step      ONE training step on ONE photo; returns the loss measured BEFORE the update
  POST /api/v1/eval               forward pass only on a batch of photos: NO weight update (held-out testing)
  POST /api/v1/reset              rebuild the network from a seed (same seed => same starting weights everywhere)
  GET  /api/v1/weights            norms of the weights (shows that they move)
Settings via environment variables: N_CLASSES (default 2), BP_LR (default 0.02).
Old linear head (Linear(256,80) + Adam + cross-entropy) is no longer served here; call it a linear probe if you report it.
"""
import os
import time
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

D_IN, D_HID = 256, 64
N_CLASSES = int(os.environ.get("N_CLASSES", "2"))
LR = float(os.environ.get("BP_LR", "0.02"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="Cloud BP server (256-64-N, squared error, SGD)")


class TwoLayerNet(nn.Module):
    def __init__(self, d_in=D_IN, d_hid=D_HID, d_out=N_CLASSES):
        super().__init__()
        self.l1 = nn.Linear(d_in, d_hid, bias=False)
        self.l2 = nn.Linear(d_hid, d_out, bias=False)

    def forward(self, x):
        return self.l2(torch.tanh(self.l1(x)))


def build(seed=0):
    """New network with weights ~ N(0, 1/fan_in), like init_weights() in pc_vs_bp.py, and a fresh SGD optimizer."""
    g = torch.Generator().manual_seed(int(seed))
    net = TwoLayerNet().to(device)
    with torch.no_grad():
        for layer in (net.l1, net.l2):
            layer.weight.copy_(torch.randn(layer.weight.shape, generator=g) / layer.weight.shape[1] ** 0.5)
    return net, torch.optim.SGD(net.parameters(), lr=LR)


def sq_loss(out, labels):
    """0.5 * ||one_hot(label) - out||^2, one value per photo."""
    y = F.one_hot(labels, N_CLASSES).to(out.dtype)
    return 0.5 * ((y - out) ** 2).sum(dim=1)


def bp_step(net, opt, x, labels):
    """One backpropagation step. Returns the loss before the update."""
    net.train()
    opt.zero_grad()
    loss = sq_loss(net(x), labels).mean()
    loss.backward()
    opt.step()
    return float(loss.detach())


net, opt = build(0)


def check_row(features, label):
    if len(features) != D_IN:
        raise HTTPException(status_code=422, detail="features must have exactly %d numbers, got %d" % (D_IN, len(features)))
    if not 0 <= label < N_CLASSES:
        raise HTTPException(status_code=422, detail="label must be in 0..%d, got %d" % (N_CLASSES - 1, label))


class OffloadPayload(BaseModel):
    frame_id: int
    features: List[float]
    pseudo_label: int = 0          # the label (field name kept so the old client still works)
    free_energy: float = 0.0


class EvalPayload(BaseModel):
    features: List[List[float]]
    labels: List[int]


class ResetPayload(BaseModel):
    seed: int = 0


@app.get("/health")
def health_check():
    return {"status": "online", "engine": "Cloud BP", "device": str(device), "network": "%d-%d-%d tanh, no bias" % (D_IN, D_HID, N_CLASSES),
            "loss": "0.5*||onehot-out||^2", "optimizer": "SGD", "lr": LR}


@app.post("/api/v1/cloud_bp_step")
def cloud_bp_step(p: OffloadPayload):
    t0 = time.perf_counter()
    check_row(p.features, p.pseudo_label)
    x = torch.tensor([p.features], dtype=torch.float32, device=device)
    y = torch.tensor([p.pseudo_label], dtype=torch.long, device=device)
    loss = bp_step(net, opt, x, y)
    return {"status": "success", "frame_id": p.frame_id, "loss": loss,
            "cloud_compute_ms": round((time.perf_counter() - t0) * 1000.0, 2), "free_energy_received": p.free_energy}


@app.post("/api/v1/eval")
def evaluate(p: EvalPayload):
    """Forward pass only (no gradient, no optimizer step): the weights are NOT changed."""
    if not p.features or len(p.features) != len(p.labels):
        raise HTTPException(status_code=422, detail="need the same non-zero number of features rows and labels")
    for f, l in zip(p.features, p.labels):
        check_row(f, l)
    t0 = time.perf_counter()
    x = torch.tensor(p.features, dtype=torch.float32, device=device)
    y = torch.tensor(p.labels, dtype=torch.long, device=device)
    net.eval()
    with torch.no_grad():
        out = net(x)
        loss = sq_loss(out, y).mean()
        pred = out.argmax(dim=1)
        acc = (pred == y).float().mean()
        frac1 = (pred == 1).float().mean() if N_CLASSES > 1 else torch.tensor(0.0)
    return {"n": len(p.labels), "loss": float(loss), "accuracy": float(acc), "predicted_class1_fraction": float(frac1),
            "weights_updated": False, "compute_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


@app.post("/api/v1/reset")
def reset(p: ResetPayload):
    global net, opt
    net, opt = build(p.seed)
    return {"status": "reset", "seed": p.seed, "w1_norm": float(net.l1.weight.detach().norm()),
            "w2_norm": float(net.l2.weight.detach().norm())}


@app.get("/api/v1/weights")
def weights():
    w1, w2 = net.l1.weight.detach(), net.l2.weight.detach()
    return {"w1_shape": list(w1.shape), "w2_shape": list(w2.shape), "w1_norm": float(w1.norm()), "w2_norm": float(w2.norm()),
            "w2_first_row_first_8": [round(float(v), 5) for v in w2[0, :8].cpu()]}