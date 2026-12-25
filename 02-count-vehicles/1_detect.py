"""Detect vehicles in every frame of an 18-minute drone video with two COCO-pretrained RF-DETR models.

Only raw boxes are saved. Tracking and counting run afterwards on a CPU, so methods can be compared without a GPU.
Video: DroneTrafficZA2020 (Broekman, Grabe, Steyn), CC BY 4.0, https://doi.org/10.17632/wdfkxsnpzc.1
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rfdetr==1.14.0"], check=True)

import json, threading, time
from pathlib import Path
from queue import Queue

import cv2
import numpy as np
import torch
from rfdetr import RFDETRMedium, RFDETRNano

OUT, VIDEO = Path("/kaggle/working"), next(Path("/kaggle/input").rglob("traffic.mp4"))  # 20200728_Mavic_Air_Cropped.mp4
BATCH, THRESHOLD = 16, 0.1

cap = cv2.VideoCapture(str(VIDEO))
report = {"gpu": torch.cuda.get_device_name(0), "width": int(cap.get(3)), "height": int(cap.get(4)), "fps": cap.get(5), "frames_in_header": int(cap.get(7))}
cap.release()
print(report, flush=True)

# Short clips for the video edit, and stills to check boxes against
for name, start in (("a", 0), ("b", 300), ("c", 700)):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", str(VIDEO), "-t", "30", "-an", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(OUT / f"clip_{name}.mp4")], check=True)


def batches():
    """Decode in a thread so the GPU does not wait for the video reader."""
    q = Queue(maxsize=8)
    def read():
        cap, i, buf = cv2.VideoCapture(str(VIDEO)), 0, []
        while True:
            ok, frame = cap.read()
            if ok:
                if i % 1500 == 0:
                    cv2.imwrite(str(OUT / f"frame_{i:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                buf.append((i, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))); i += 1
            if buf and (len(buf) == BATCH or not ok):
                q.put(buf); buf = []
            if not ok:
                break
        q.put(None)
    threading.Thread(target=read, daemon=True).start()
    while (b := q.get()) is not None:
        yield b


for name, cls in (("medium", RFDETRMedium), ("nano", RFDETRNano)):
    model, rows, n, gpu, t0 = cls(), [], 0, 0.0, time.time()
    names = model.class_names
    report[f"{name}_class_names"] = {int(k): v for k, v in names.items()} if isinstance(names, dict) else list(names)
    for batch in batches():
        s = time.perf_counter()
        dets = model.predict([im for _, im in batch], threshold=THRESHOLD)
        gpu += time.perf_counter() - s
        for (i, _), d in zip(batch, dets if isinstance(dets, list) else [dets]):
            if len(d):
                rows.append(np.column_stack([np.full(len(d), i), d.class_id, d.confidence, d.xyxy]).astype(np.float32))
        n += len(batch)
        if n % 3200 == 0:
            print(name, n, f"{n / (time.time() - t0):.1f} frames/s", flush=True)
    table = np.concatenate(rows)  # frame, class_id, confidence, x1, y1, x2, y2
    np.savez_compressed(OUT / f"detections_{name}.npz", d=table)
    ids, counts = np.unique(table[table[:, 2] >= .5, 1].astype(int), return_counts=True)
    report[name] = {"frames": n, "boxes": len(table), "minutes": round((time.time() - t0) / 60, 2), "predict_ms_per_frame": round(1000 * gpu / n, 2),
                    "boxes_over_0.5_by_class_id": dict(zip(ids.tolist(), counts.tolist()))}
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report[name]), flush=True)
    del model
    torch.cuda.empty_cache()
