"""Train a road-sign detector with RF-DETR Nano on one free Kaggle T4."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rfdetr[train]==1.14.0"], check=True)

import json, random, shutil, time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import supervision as sv
from PIL import Image
from supervision.metrics import MeanAveragePrecision

T0 = time.time()
OUT = Path("/kaggle/working")
DATA = OUT / "signs"
SRC = next(p.parent for p in Path("/kaggle/input").rglob("annotations") if p.is_dir())
CLASSES = ["crosswalk", "speedlimit", "stop", "trafficlight"]
report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
print(report, SRC)

# 1. Read Pascal VOC boxes
records = []
for xml in sorted((SRC / "annotations").glob("*.xml")):
    root = ET.parse(xml).getroot()
    boxes = []
    for obj in root.iter("object"):
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append((CLASSES.index(obj.find("name").text), x1, y1, x2, y2))
    records.append((root.find("filename").text, boxes))
report["images"] = len(records)
report["boxes_per_class"] = dict(Counter(CLASSES[b[0]] for _, bs in records for b in bs))

# 2. Split 70/15/15 and write COCO
random.Random(0).shuffle(records)
n = len(records)
splits = {"train": records[: int(.7 * n)], "valid": records[int(.7 * n): int(.85 * n)], "test": records[int(.85 * n):]}
for name, recs in splits.items():
    d = DATA / name
    d.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    for i, (fn, boxes) in enumerate(recs):
        im = Image.open(SRC / "images" / fn).convert("RGB")
        fn = Path(fn).stem + ".jpg"
        im.save(d / fn, quality=95)
        images.append({"id": i, "file_name": fn, "width": im.width, "height": im.height})
        for c, x1, y1, x2, y2 in boxes:
            anns.append({"id": len(anns), "image_id": i, "category_id": c, "bbox": [x1, y1, x2 - x1, y2 - y1],
                         "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
    cats = [{"id": i, "name": c, "supercategory": "none"} for i, c in enumerate(CLASSES)]
    (d / "_annotations.coco.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))
report["split"] = {k: len(v) for k, v in splits.items()}
print(report)

# 3. Train
from rfdetr import RFDETRNano
model = RFDETRNano()
t = time.time()
model.train(dataset_dir=str(DATA), epochs=20, batch_size=16, grad_accum_steps=1, lr=1e-4, output_dir=str(OUT / "run"))
report["train_minutes"] = round((time.time() - t) / 60, 2)

# 4. Test on images never used for training or model selection
ds = sv.DetectionDataset.from_coco(str(DATA / "test"), str(DATA / "test/_annotations.coco.json"))
metric = MeanAveragePrecision()
names = list(model.class_names) if not isinstance(model.class_names, dict) else [model.class_names[k] for k in sorted(model.class_names)]
report["model_class_names"], report["dataset_class_names"] = names, ds.classes
tp, fp, fn_ = Counter(), Counter(), Counter()
lat, samples = [], []
for path, image, gt in ds:
    pil = Image.open(path).convert("RGB")
    torch.cuda.synchronize(); s = time.perf_counter()
    det = model.predict(pil, threshold=0.01)
    torch.cuda.synchronize(); lat.append(time.perf_counter() - s)
    metric.update(sv.Detections(xyxy=det.xyxy, confidence=det.confidence, class_id=det.class_id),
                  sv.Detections(xyxy=gt.xyxy, class_id=gt.class_id))
    keep = det[det.confidence >= 0.5]
    used = set()
    for j in np.argsort(-keep.confidence):
        ious = sv.box_iou_batch(gt.xyxy, keep.xyxy[j:j + 1])[:, 0] if len(gt) else np.array([])
        ok = [k for k in np.argsort(-ious) if ious[k] >= .5 and k not in used and gt.class_id[k] == keep.class_id[j]]
        cls = CLASSES[keep.class_id[j]] if keep.class_id[j] < 4 else "other"
        if ok: used.add(ok[0]); tp[cls] += 1
        else: fp[cls] += 1
    for k in range(len(gt)):
        if k not in used: fn_[CLASSES[gt.class_id[k]]] += 1
    samples.append({"file": Path(path).name, "size": pil.size, "missed": len(gt) - len(used), "false": len(keep) - len(used),
                    "gt": [[int(c), *map(float, b)] for c, b in zip(gt.class_id, gt.xyxy)],
                    "pred": [[int(c), float(p), *map(float, b)] for c, p, b in zip(keep.class_id, keep.confidence, keep.xyxy)]})
r = metric.compute()
report.update(test_map50_95=float(r.map50_95), test_map50=float(r.map50), ap50_per_class={CLASSES[int(c)]: float(a[0]) for c, a in zip(r.matched_classes, r.ap_per_class)},
              tp=dict(tp), fp=dict(fp), fn=dict(fn_), median_ms=round(1000 * float(np.median(lat[5:])), 1), total_minutes=round((time.time() - T0) / 60, 2))
(OUT / "report.json").write_text(json.dumps(report, indent=2))
(OUT / "samples.json").write_text(json.dumps(samples))
print(json.dumps(report, indent=2))

# 5. Keep outputs small: weights, logs, test images
shutil.copytree(DATA / "test", OUT / "test_images", dirs_exist_ok=True)
shutil.copy(OUT / "run/checkpoint_best_total.pth", OUT / "road_signs_rfdetr_nano.pth")
for p in (OUT / "run").rglob("*.csv"): shutil.copy(p, OUT / "metrics.csv")
shutil.rmtree(DATA); shutil.rmtree(OUT / "run")
