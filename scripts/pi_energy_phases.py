r"""Run the energy-measurement phases on the Raspberry Pi and record when each one starts and ends.

Start the power-meter logging on the PC first, then run on the Pi (project root, venv active):
  python scripts/pi_energy_phases.py                                  # idle, PC, rest, on-device BP
  python scripts/pi_energy_phases.py --url http://<VM_IP>:8000        # adds the cloud BP phase (Pi -> Azure)

Phases (seconds are defaults, change with the flags):
  idle      --idle 180   nothing runs: gives P_idle
  pc        --pc 120     local Predictive Coding steps (B=8 photos, T=20), as in the energy model
  rest1     --rest 60    back to idle, to check the baseline did not drift (fan, temperature)
  bp_local  --bp 120     on-device Backpropagation steps (B=8), for the on-device comparison (RQ2)
  rest2     --rest 60
  cloud     --cloud 120  only with --url: BP steps sent to the server (8 requests per step), gives P_wait and RTT

Writes logs/pi_phases_<host>_<time>.json: Unix start/end time, step count and ms per step for every phase.
Then copy that file and the meter's CSV to one machine and run scripts/meter_to_energy.py.
The network head is the person task: 256 -> 64 -> 2. Inputs are random: the time of a step does not depend on the data.
"""
import argparse, importlib.util, json, platform, socket, statistics as st, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pc_vs_bp", ROOT / "src" / "learning" / "pc_vs_bp.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

ap = argparse.ArgumentParser()
ap.add_argument("--idle", type=float, default=180)
ap.add_argument("--pc", type=float, default=120)
ap.add_argument("--rest", type=float, default=60)
ap.add_argument("--bp", type=float, default=120)
ap.add_argument("--cloud", type=float, default=120)
ap.add_argument("--url", default=None, help="BP server base address, e.g. http://<VM_IP>:8000")
ap.add_argument("--T", type=int, default=20, help="PC relaxation steps")
ap.add_argument("--batch", type=int, default=8, help="photos per learning step")
ap.add_argument("--lr", type=float, default=0.01)
ap.add_argument("--wait", type=float, default=10, help="seconds before the first phase")
ap.add_argument("--network", default="", help="label for the log, e.g. wifi or ethernet")
a = ap.parse_args()

def cpu_temp():
    try: return round(int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000, 1)
    except Exception: return None

r = np.random.default_rng(0)
X = r.standard_normal((4096, 256)).astype(np.float64)
Y = np.eye(2)[r.integers(0, 2, 4096)]
W1, W2 = m.init_weights(d_out=2, seed=0)

def pc_step(i):
    global W1, W2
    g1 = np.zeros_like(W1); g2 = np.zeros_like(W2)
    for k in range(a.batch):
        j = (i * a.batch + k) % len(X)
        d1, d2 = m.pc_update(W1, W2, X[j], Y[j], steps=a.T); g1 += d1; g2 += d2
    W1 = W1 + a.lr * g1 / a.batch; W2 = W2 + a.lr * g2 / a.batch

def bp_step(i):
    global W1, W2
    g1 = np.zeros_like(W1); g2 = np.zeros_like(W2)
    for k in range(a.batch):
        j = (i * a.batch + k) % len(X)
        d1, d2 = m.bp_update(W1, W2, X[j], Y[j]); g1 += d1; g2 += d2
    W1 = W1 + a.lr * g1 / a.batch; W2 = W2 + a.lr * g2 / a.batch

session = None
def cloud_step(i):
    for k in range(a.batch):
        j = (i * a.batch + k) % len(X)
        resp = session.post(a.url.rstrip("/") + "/api/v1/cloud_bp_step", timeout=10,
                            json={"frame_id": i * a.batch + k, "features": X[j].round(4).tolist(),
                                  "pseudo_label": int(Y[j].argmax())})
        resp.raise_for_status()

def run(name, seconds, fn=None):
    print(f"[{time.strftime('%H:%M:%S')}] phase {name:8s} {seconds:.0f} s", flush=True)
    t0 = time.time(); n = 0; ms = []
    if fn is None:
        time.sleep(seconds)
    else:
        while time.time() - t0 < seconds:
            s = time.perf_counter(); fn(n); ms.append((time.perf_counter() - s) * 1000); n += 1
    t1 = time.time()
    ph = {"name": name, "start_unix": t0, "end_unix": t1, "seconds": round(t1 - t0, 3), "steps": n, "cpu_temp_c_end": cpu_temp()}
    if ms:
        ph["ms_per_step_median"] = round(st.median(ms), 3)
        ph["ms_per_step_p95"] = round(float(np.percentile(ms, 95)), 3)
    print(f"           done: {n} steps" + (f", {ph['ms_per_step_median']} ms per step" if ms else ""), flush=True)
    return ph

phases = []
print(f"Is the meter logging on the PC? Starting in {a.wait:.0f} s...", flush=True); time.sleep(a.wait)
phases.append(run("idle", a.idle))
phases.append(run("pc", a.pc, pc_step))
phases.append(run("rest1", a.rest))
phases.append(run("bp_local", a.bp, bp_step))
if a.url:
    import requests
    session = requests.Session()
    session.get(a.url.rstrip("/") + "/health", timeout=10).raise_for_status()
    session.post(a.url.rstrip("/") + "/api/v1/reset", json={"seed": 0}, timeout=10)
    phases.append(run("rest2", a.rest))
    phases.append(run("cloud", a.cloud, cloud_step))
phases.append(run("rest_end", 30))

out = {"machine": socket.gethostname(), "platform": platform.platform(), "python": platform.python_version(),
       "numpy": np.__version__, "network": a.network, "T": a.T, "batch": a.batch, "url": a.url, "phases": phases}
(ROOT / "logs").mkdir(exist_ok=True)
p = ROOT / "logs" / f"pi_phases_{out['machine']}_{time.strftime('%Y%m%d_%H%M%S')}.json"
json.dump(out, open(p, "w"), indent=2)
print("saved", p)
