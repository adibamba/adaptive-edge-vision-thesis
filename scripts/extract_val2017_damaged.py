r"""Features of DAMAGED photos for the closed-loop test (run on your laptop: needs torch + ultralytics).

For every val + test photo in logs\val2017_person.npz it computes the YOLOv8n 256-d feature of the CLEAN photo and of the same photo
damaged by noise / blur / dark / fog at severities 1, 3 and 5 (the same damage code as extract_real_features.py, one damage at a time).
Train photos are not needed: the head is trained on clean train features that already exist.

Usage (project root):
  python scripts\extract_val2017_damaged.py
  python scripts\extract_val2017_damaged.py --extractor stub --images data\val2017     # pipeline test only, NOT a result
Output: logs\val2017_person_damaged.npz   (keys: image, label, split, clean, and <kind>_<sev> for each damage)
Time: 800 photos x 13 conditions = 10,400 forward passes, about 10-20 minutes on a laptop CPU.
"""
from __future__ import annotations
import argparse, importlib.util, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("erf", HERE / "extract_real_features.py")
erf = importlib.util.module_from_spec(spec); spec.loader.exec_module(erf)

ap = argparse.ArgumentParser()
ap.add_argument("--npz", default=str(ROOT / "logs" / "val2017_person.npz"))
ap.add_argument("--images", default=str(ROOT / "data" / "val2017"))
ap.add_argument("--out", default=str(ROOT / "logs" / "val2017_person_damaged.npz"))
ap.add_argument("--extractor", choices=["yolo", "stub"], default="yolo")
ap.add_argument("--weights", default="yolov8n.pt")
ap.add_argument("--severities", default="1,3,5")
a = ap.parse_args()

d = np.load(a.npz, allow_pickle=False)
keep = np.where(d["split"] != "train")[0]                      # val + test photos form the deployment stream
names, labels, split = d["image"][keep], d["label"][keep], d["split"][keep]
sevs = [int(s) for s in a.severities.split(",")]
ext = erf.YoloExtractor(a.weights) if a.extractor == "yolo" else erf.StubExtractor()
conds = [("clean", 0)] + [(k, s) for k in erf.CORRUPTIONS for s in sevs]
out = {c if c == "clean" else f"{c}_{s}": [] for c, s in conds}
t0 = time.time()
for n, nm in enumerate(names, 1):
    img = erf.read_rgb(Path(a.images) / str(nm))
    for c, s in conds:
        im = img if c == "clean" else erf.corrupt(img, c, s, tag=str(nm))
        out["clean" if c == "clean" else f"{c}_{s}"].append(ext(im)[0])
    if n % 20 == 0 or n == len(names):
        el = time.time() - t0; print(f"  {n}/{len(names)} photos  {el:.0f}s elapsed, about {el / n * (len(names) - n):.0f}s left")
arrs = {k: np.asarray(v, np.float32) for k, v in out.items()}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(a.out, image=names, label=labels.astype(np.int8), split=split, extractor=ext.name, **arrs)
print("saved", a.out, "| extractor:", ext.name, "| photos:", len(names), "| conditions:", list(arrs)) 