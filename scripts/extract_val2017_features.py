r"""Build the generalisation dataset: COCO val2017 photos, GROUND-TRUTH labels, YOLOv8n features.

Task: "is at least one person clearly visible?"  (1 = yes, 0 = no)
  positive : at least one non-crowd 'person' annotation with area >= --min-area pixels^2 (default 1024 = 32x32)
  negative : no 'person' annotation of any kind
  photos that are in between (only tiny or crowd people) are left out as ambiguous
The sample is balanced 50/50 and split BY PHOTO into train / val / test (60/20/20).
Use val to choose settings and the epoch; look at test only once, at the end.

Why val2017: YOLOv8n was trained on COCO train2017, so train2017 photos (including coco128) are not a fair test of the
whole pipeline. val2017 photos were not used to update YOLOv8n's weights (they may have been used for its checkpoint selection).

Usage (project root):
  python scripts\extract_val2017_features.py
  python scripts\extract_val2017_features.py --n 1000        # smaller / faster
Output: logs\val2017_person.npz and logs\val2017_person.json
"""
from __future__ import annotations
import argparse, importlib.util, json, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("erf", HERE / "extract_real_features.py")
erf = importlib.util.module_from_spec(spec); spec.loader.exec_module(erf)

ap = argparse.ArgumentParser()
ap.add_argument("--images", default=str(ROOT / "data" / "val2017"))
ap.add_argument("--ann", default=str(ROOT / "data" / "annotations" / "instances_val2017.json"))
ap.add_argument("--out", default=str(ROOT / "logs" / "val2017_person.npz"))
ap.add_argument("--n", type=int, default=2000, help="total photos, balanced 50/50")
ap.add_argument("--min-area", type=float, default=1024.0)
ap.add_argument("--extractor", choices=["yolo", "stub"], default="yolo", help="stub = pipeline test only, NOT a result")
ap.add_argument("--weights", default="yolov8n.pt")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

ann = json.load(open(a.ann, encoding="utf-8"))
person_id = next(c["id"] for c in ann["categories"] if c["name"] == "person")
big, anyp = set(), set()
for x in ann["annotations"]:
    if x["category_id"] != person_id: continue
    anyp.add(x["image_id"])
    if not x.get("iscrowd", 0) and x["area"] >= a.min_area: big.add(x["image_id"])
files = {im["id"]: im["file_name"] for im in ann["images"] if (Path(a.images) / im["file_name"]).exists()}
pos = sorted(i for i in files if i in big)
neg = sorted(i for i in files if i not in anyp)
amb = sorted(i for i in files if i in anyp and i not in big)
print(f"photos found: {len(files)}   person (clear): {len(pos)}   no person: {len(neg)}   ambiguous, excluded: {len(amb)}")
if not files: raise SystemExit(f"no images found in {a.images}")

rng = np.random.default_rng(a.seed)
k = min(a.n // 2, len(pos), len(neg))
chosen = [(int(i), 1) for i in rng.choice(pos, k, replace=False)] + [(int(i), 0) for i in rng.choice(neg, k, replace=False)]
split = {}
for lab in (0, 1):
    ids = [i for i, l in chosen if l == lab]; rng.shuffle(ids); n1, n2 = int(0.6 * len(ids)), int(0.8 * len(ids))
    for j, i in enumerate(ids): split[i] = "train" if j < n1 else ("val" if j < n2 else "test")
chosen.sort()
extractor = erf.YoloExtractor(a.weights) if a.extractor == "yolo" else erf.StubExtractor()
feats, t0 = [], time.time()
for n, (i, lab) in enumerate(chosen, 1):
    f, _, _ = extractor(erf.read_rgb(Path(a.images) / files[i])); feats.append(f)
    if n % 100 == 0 or n == len(chosen):
        el = time.time() - t0; print(f"  {n}/{len(chosen)} photos   {el:.0f}s elapsed, about {el / n * (len(chosen) - n):.0f}s left")
X = np.asarray(feats, np.float32); y = np.array([l for _, l in chosen], np.int8)
names = np.array([files[i] for i, _ in chosen]); sp = np.array([split[i] for i, _ in chosen])
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(a.out, image=names, label=y, split=sp, feature=X)
meta = {"generated_at": datetime.now(timezone.utc).isoformat(), "extractor": extractor.name, "pipeline_test_only": a.extractor == "stub",
        "task": "person clearly visible (1) vs no person annotation (0)", "labels": "COCO val2017 ground truth annotations (not YOLO guesses)",
        "min_person_area_px2": a.min_area, "balanced": True, "seed": a.seed, "photos": int(len(y)),
        "per_split": {s: {"photos": int((sp == s).sum()), "person_fraction": round(float(y[sp == s].mean()), 3)} for s in ("train", "val", "test")},
        "available": {"person": len(pos), "no_person": len(neg), "ambiguous_excluded": len(amb)},
        "note": "split by photo; val2017 was not used to update YOLOv8n weights (trained on train2017)"}
json.dump(meta, open(Path(a.out).with_suffix(".json"), "w", encoding="utf-8"), indent=2)
print(json.dumps(meta["per_split"], indent=1)); print("saved", a.out)