r"""Turn a power-meter CSV and a phase log from the Pi into energy per learning step.

Usage (on any machine with both files, project root, venv active):
  python scripts/meter_to_energy.py --meter fnb58.csv --phases logs/pi_phases_<host>_<time>.json
  python scripts/meter_to_energy.py --meter fnb58.csv --phases logs/... --start "2026-12-20 14:03:05"
  python scripts/meter_to_energy.py --meter fnb58.csv --phases logs/... --auto-align

The meter CSV needs a time column and either a power column (W) or voltage (V) and current (A) columns.
Column names are matched loosely (time/timestamp/elapsed, power/watt/W, voltage/volt/V, current/amp/A).
Time can be absolute (a date-time or Unix seconds) or seconds since logging started. In the second case give
the wall-clock time logging started with --start (the PC's clock), or let --auto-align find the offset from the
power pattern (idle low, PC and BP steps high).

For every phase it reports the mean power (the first and last --trim seconds are skipped, so switching does
not count), the extra power above idle, and for phases with steps: energy per step = extra power x seconds / steps.
Several phase logs from one recording can be given at once; they are aligned together.
Writes <phases file>_energy.json next to each phase log.
"""
import argparse, csv, json, re, statistics as st, sys
from datetime import datetime
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--meter", required=True, help="CSV exported from the meter app")
ap.add_argument("--phases", required=True, nargs="+", help="one or more logs/pi_phases_*.json from pi_energy_phases.py, all covered by the same meter recording")
ap.add_argument("--start", default=None, help="wall-clock time logging started, 'YYYY-MM-DD HH:MM:SS' (local time)")
ap.add_argument("--auto-align", action="store_true", help="find the time offset from the power pattern")
ap.add_argument("--trim", type=float, default=5.0, help="seconds skipped at each phase edge")
a = ap.parse_args()

def find(cols, pats):
    for p in pats:
        for i, c in enumerate(cols):
            if re.search(p, c, re.I): return i
    return None

def num(s):
    try: return float(str(s).strip().replace(",", "."))
    except ValueError: return None

def to_time(s):
    v = num(s)
    if v is not None: return v
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%d/%m/%Y %H:%M:%S",
                "%H:%M:%S.%f", "%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            d = datetime.strptime(str(s).strip(), fmt)
            return d.timestamp() if d.year > 1900 else d.hour*3600 + d.minute*60 + d.second + d.microsecond/1e6
        except ValueError: pass
    return None

# ---- read the meter CSV ----
raw = Path(a.meter).read_text(encoding="utf-8-sig", errors="replace").splitlines()
delim = ";" if raw and raw[0].count(";") > raw[0].count(",") else ","
rows = list(csv.reader(raw, delimiter=delim))
hdr_i = next(i for i, r in enumerate(rows) if any(re.search(r"time|elapsed|stamp", c, re.I) for c in r))
cols = rows[hdr_i]
ti = find(cols, [r"timestamp", r"^time", r"time", r"elapsed"])
pi = find(cols, [r"power", r"watt", r"^\s*w\s*$", r"\(w\)"])
vi = find(cols, [r"voltage", r"volt", r"^\s*v\s*$", r"\(v\)", r"vbus"])
ci = find(cols, [r"current", r"amp", r"^\s*a\s*$", r"\(a\)", r"ibus"])
if ti is None or (pi is None and (vi is None or ci is None)):
    sys.exit(f"Could not find time and power (or voltage + current) columns in: {cols}")
T, P = [], []
for r in rows[hdr_i+1:]:
    if len(r) <= max(i for i in (ti, pi, vi, ci) if i is not None): continue
    t = to_time(r[ti])
    p = num(r[pi]) if pi is not None else (num(r[vi]) * num(r[ci]) if num(r[vi]) is not None and num(r[ci]) is not None else None)
    if t is not None and p is not None: T.append(t); P.append(p)
if len(T) < 10: sys.exit("Fewer than 10 readings in the meter CSV.")
print(f"meter: {len(T)} readings, columns time='{cols[ti]}', " +
      (f"power='{cols[pi]}'" if pi is not None else f"voltage='{cols[vi]}' x current='{cols[ci]}'"))

runs = [(f, json.load(open(f))) for f in a.phases]
phases = sorted((q for _, r in runs for q in r["phases"]), key=lambda q: q["start_unix"])   # all runs, for alignment
t_first = phases[0]["start_unix"]

# ---- put meter time on the Pi's clock ----
if T[0] > 1e9:
    offset = 0.0; how = "absolute timestamps"
elif a.start:
    offset = datetime.strptime(a.start, "%Y-%m-%d %H:%M:%S").timestamp() - T[0]; how = f"--start {a.start}"
elif a.auto_align:
    import numpy as np
    Ta, Pa = np.asarray(T), np.asarray(P)
    LEARN = ("pc", "bp_local")                       # phases that must draw MORE than idle
    QUIET = ("idle", "rest1", "rest2", "rest_end")    # phases at idle level
    def score(off):
        # contrast between learning phases and quiet phases. Unlike a symmetric fit, it is low when
        # the windows slide by one phase (learning windows then land on quiet readings), so the
        # equal 120 s phases cannot be mistaken for each other.
        u = Ta + off
        hi = np.zeros(len(u), bool); lo = np.zeros(len(u), bool)
        for q in phases:
            m = (u >= q["start_unix"] + a.trim) & (u <= q["end_unix"] - a.trim)
            if q["name"] in LEARN: hi |= m
            elif q["name"] in QUIET: lo |= m
        if hi.sum() < 20 or lo.sum() < 20: return None
        return float(np.median(Pa[hi]) - np.median(Pa[lo]))
    span = T[-1] - T[0]; total = phases[-1]["end_unix"] - t_first
    # the meter may have started any time from (span - total) s before the first phase to 60 s after it
    lo_off = t_first - T[0] - max(0.0, span - total) - 60
    hi_off = t_first - T[0] + 60
    cand = [(score(o), o) for o in np.arange(lo_off, hi_off, 2.0)]
    cand = [c for c in cand if c[0] is not None]
    if not cand: sys.exit("Auto-align failed: the CSV does not cover the phases. Use --start.")
    o0 = max(cand)[1]
    fine = [(score(o), o) for o in np.arange(o0 - 3, o0 + 3, 0.25)]
    offset = float(max(c for c in fine if c[0] is not None)[1])
    how = f"auto-aligned (meter started {t_first - T[0] - offset:.1f} s before the first phase)"
else:
    sys.exit("The meter CSV has relative times. Give --start 'YYYY-MM-DD HH:MM:SS' or use --auto-align.")
print("alignment:", how)

def mean_power(q):
    v = [p for t, p in zip(T, P) if q["start_unix"] + a.trim <= t + offset <= q["end_unix"] - a.trim]
    return (st.mean(v), len(v)) if v else (None, 0)

def report(fname, ph):
    phases = ph["phases"]
    idle_names = ("idle", "rest1", "rest2", "rest_end")
    idle_vals = [mean_power(q)[0] for q in phases if q["name"] in idle_names and mean_power(q)[0] is not None]
    if not idle_vals: sys.exit(f"{fname}: no meter readings fall inside the idle phases. Check the alignment.")
    p_idle = mean_power(phases[0])[0] or st.mean(idle_vals)
    res = {"meter_csv": a.meter, "phases_json": fname, "alignment": how, "network": ph.get("network", ""),
           "P_idle_W": round(p_idle, 4), "idle_drift_W": round(max(idle_vals) - min(idle_vals), 4), "phases": []}
    print(f"\n== {Path(fname).name}  ({ph.get('network', '')})")
    print(f"{'phase':10s} {'mean W':>8s} {'extra W':>8s} {'steps':>7s} {'ms/step':>8s} {'mJ/step':>9s}")
    for q in phases:
        pm, n = mean_power(q)
        row = {"name": q["name"], "readings": n, "mean_W": None if pm is None else round(pm, 4)}
        line = f"{q['name']:10s} " + ("   n/a  " if pm is None else f"{pm:8.3f}")
        if pm is not None:
            extra = pm - p_idle; row["extra_W"] = round(extra, 4); line += f" {extra:8.3f}"
            if q.get("steps"):
                mj = extra * q["seconds"] / q["steps"] * 1000
                row.update(steps=q["steps"], ms_per_step=q.get("ms_per_step_median"), mJ_per_step=round(mj, 4))
                line += f" {q['steps']:7d} {q.get('ms_per_step_median', 0):8.2f} {mj:9.3f}"
        res["phases"].append(row); print(line)
    pc = next((r for r in res["phases"] if r["name"] == "pc" and "mJ_per_step" in r), None)
    if pc:
        verdict = "below" if pc["mJ_per_step"] < 70 else "ABOVE"
        print(f"PC step: {pc['mJ_per_step']:.3f} mJ, {verdict} the 70 mJ threshold of one cloud step (docs/ENERGY_MODEL.md, section 7).")
        res["pc_vs_70mJ"] = verdict.lower()
    learn = [r for r in res["phases"] if r["name"] in ("pc", "bp_local") and r.get("extra_W") is not None]
    if any(r["extra_W"] <= 0 for r in learn):
        print("WARNING: a learning phase draws no more than idle. The alignment is probably wrong; check the recording covers the run.")
    if res["idle_drift_W"] > 0.1:
        print(f"Note: idle power drifted by {res['idle_drift_W']:.3f} W between rest phases (fan or temperature).")
    out = Path(fname).with_name(Path(fname).stem + "_energy.json")
    json.dump(res, open(out, "w"), indent=2)
    print("saved", out)

for fname, ph in runs:
    report(fname, ph)
