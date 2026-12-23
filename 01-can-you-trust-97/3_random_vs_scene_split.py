"""Random split vs scene split, 3 seeds each, RF-DETR Nano, identical settings. One worker per T4."""
import os, sys, subprocess
from pathlib import Path
OUT = Path("/kaggle/working")
if len(sys.argv) == 1:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rfdetr[train]==1.14.0"], check=True)
    me = OUT / "worker.py"; me.write_text(Path(__file__).read_text() if "__file__" in globals() and Path(__file__).exists() else open(sys.argv[0]).read())
    from rfdetr import RFDETRNano; RFDETRNano()  # fetch weights once before the workers start
    ps = [subprocess.Popen([sys.executable, str(me), jobs], cwd=OUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": g})
          for g, jobs in (("0", "random:0,scene:1,random:2"), ("1", "scene:0,random:1,scene:2"))]
    codes = [p.wait() for p in ps]
    import json
    rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("report_*.json"))]
    for r in rows: print("RESULT", json.dumps(r))
    print("exit codes", codes); sys.exit(max(codes))

import json, random, re, shutil, time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
import numpy as np, supervision as sv
from PIL import Image
from supervision.metrics import MeanAveragePrecision
from rfdetr import RFDETRNano

CLASSES = ["crosswalk", "speedlimit", "stop", "trafficlight"]
SRC = next(p.parent for p in Path("/kaggle/input").rglob("annotations") if p.is_dir())
z = np.load(next(Path("/kaggle/input").rglob("emb.npz"))); E, names = z["E"], [str(n) for n in z["names"]]
boxes = {}
for x in (SRC / "annotations").glob("*.xml"):
    r = ET.parse(x).getroot()
    boxes[r.find("filename").text] = [(CLASSES.index(o.find("name").text), *(float(o.find("bndbox").find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))) for o in r.iter("object")]
S = E @ E.T
num = np.array([int(re.search(r"\d+", n)[0]) for n in names]); gap = np.abs(num[:, None] - num[None])
A = (S >= .85) | ((gap <= 5) & (S >= .7))
lab = np.arange(len(A))
while True:
    new = np.array([lab[A[i]].min() for i in range(len(A))])
    if (new == lab).all(): break
    lab = new
idx = {n: i for i, n in enumerate(names)}

def split(mode, seed):
    n, rng = len(names), random.Random(seed)
    if mode == "random":
        order = names[:]; rng.shuffle(order)
        return order[: int(.7 * n)], order[int(.7 * n): int(.85 * n)], order[int(.85 * n):]
    groups = defaultdict(list)
    for nm, l in zip(names, lab): groups[int(l)].append(nm)
    keys = sorted(groups)
    while True:  # redraw until test and valid are ~15% each and hold at least 10 boxes of every class
        rng.shuffle(keys); te, va, tr = [], [], []
        for k in keys: (te if len(te) + len(groups[k]) <= .16 * n and len(te) < .15 * n else va if len(va) + len(groups[k]) <= .16 * n and len(va) < .15 * n else tr).extend(groups[k])
        c = [Counter(b[0] for m in s for b in boxes[m]) for s in (te, va)]
        if all(min(k[i] for i in range(4)) >= 10 for k in c) and min(len(te), len(va)) >= .14 * n: return tr, va, te

for job in sys.argv[1].split(","):
    mode, seed = job.split(":"); seed = int(seed); tag = f"{mode}_{seed}"
    tr, va, te = split(mode, seed)
    if mode == "scene": assert not {lab[idx[m]] for m in te} & {lab[idx[m]] for m in tr + va}
    D = OUT / f"data_{tag}"
    for name, recs in (("train", tr), ("valid", va), ("test", te)):
        d = D / name; d.mkdir(parents=True, exist_ok=True); ims, an = [], []
        for i, m in enumerate(recs):
            im = Image.open(SRC / "images" / m).convert("RGB"); f = Path(m).stem + ".jpg"; im.save(d / f, quality=95)
            ims.append({"id": i, "file_name": f, "width": im.width, "height": im.height})
            for c, x1, y1, x2, y2 in boxes[m]: an.append({"id": len(an), "image_id": i, "category_id": c, "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
        (d / "_annotations.coco.json").write_text(json.dumps({"images": ims, "annotations": an, "categories": [{"id": i, "name": c, "supercategory": "none"} for i, c in enumerate(CLASSES)]}))
    model = RFDETRNano(); t = time.time()
    model.train(dataset_dir=str(D), epochs=20, batch_size=16, grad_accum_steps=1, lr=1e-4, seed=0, output_dir=str(OUT / f"run_{tag}"))
    mins = (time.time() - t) / 60
    metric, tp, fp, fn, samples = MeanAveragePrecision(), Counter(), Counter(), Counter(), []
    ds = sv.DetectionDataset.from_coco(str(D / "test"), str(D / "test/_annotations.coco.json"))
    for p, _, gt in ds:
        det = model.predict(Image.open(p).convert("RGB"), threshold=0.01)
        metric.update(sv.Detections(xyxy=det.xyxy, confidence=det.confidence, class_id=det.class_id), sv.Detections(xyxy=gt.xyxy, class_id=gt.class_id))
        k = det[det.confidence >= .5]; used = set(); bad = 0
        for j in np.argsort(-k.confidence):
            iou = sv.box_iou_batch(gt.xyxy, k.xyxy[j:j + 1])[:, 0] if len(gt) else np.array([])
            ok = [q for q in np.argsort(-iou) if iou[q] >= .5 and q not in used and gt.class_id[q] == k.class_id[j]]
            if ok: used.add(ok[0]); tp[CLASSES[k.class_id[j]]] += 1
            else: bad += 1; fp[CLASSES[k.class_id[j]] if k.class_id[j] < 4 else "other"] += 1
        for q in range(len(gt)):
            if q not in used: fn[CLASSES[gt.class_id[q]]] += 1
        samples.append({"file": Path(p).name, "missed": len(gt) - len(used), "false": bad, "gt": [[int(c), *map(float, b)] for c, b in zip(gt.class_id, gt.xyxy)],
                        "pred": [[int(c), float(s), *map(float, b)] for c, s, b in zip(k.class_id, k.confidence, k.xyxy)]})
    r = metric.compute(); TP, FP, FN = sum(tp.values()), sum(fp.values()), sum(fn.values())
    near = (E[[idx[m] for m in te]] @ E[[idx[m] for m in tr]].T).max(1)
    rep = {"mode": mode, "seed": seed, "sizes": [len(tr), len(va), len(te)], "map50": float(r.map50), "map50_95": float(r.map50_95),
           "ap50": {CLASSES[int(c)]: float(a[0]) for c, a in zip(r.matched_classes, r.ap_per_class)}, "precision": TP / (TP + FP), "recall": TP / (TP + FN),
           "tp": dict(tp), "fp": dict(fp), "fn": dict(fn), "test_images_with_near_duplicate": float((near >= .85).mean()), "train_minutes": round(mins, 2)}
    (OUT / f"report_{tag}.json").write_text(json.dumps(rep)); (OUT / f"samples_{tag}.json").write_text(json.dumps(samples)); print("RESULT", json.dumps(rep), flush=True)
    if mode == "scene" and seed == 0:
        shutil.copytree(D / "test", OUT / "test_scene_0"); shutil.copy(OUT / f"run_{tag}/checkpoint_best_total.pth", OUT / "road_signs_scene_split.pth")
    for c in (OUT / f"run_{tag}").rglob("metrics.csv"): shutil.copy(c, OUT / f"metrics_{tag}.csv")
    shutil.rmtree(D); shutil.rmtree(OUT / f"run_{tag}"); del model
