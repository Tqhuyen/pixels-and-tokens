"""Track saved detections, count westbound vehicles in different ways, and score each count against the hand count.

Needs groundTruth.csv from https://doi.org/10.17632/wdfkxsnpzc.1 and the detections_*.npz files written by 1_detect.py, all in this folder.
pip install supervision==0.34.2 trackers==2.7.1 numpy
"""
import json, re, warnings
from pathlib import Path

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker
from trackers.utils.iou import DIoU

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
FRAMES, FPS, WIDTH = 33719, 30000 / 1001, 1220
VEHICLES = (3, 4, 6, 8)  # COCO ids: car, motorcycle, bus, truck


def hand_count(path=HERE / "groundTruth.csv"):
    """Frame at which each westbound vehicle enters. One row reads '7626.c'; one row is a pedestrian and is left out."""
    rows = [re.fullmatch(r"(\d+)[.,]([a-z])", l.strip()).groups() for l in open(path, encoding="utf-8-sig") if l.strip()]
    return sorted((int(f), c) for f, c in rows if c != "p")


def load(model, conf=.1, nms=.7):
    """Vehicle boxes per frame, with overlapping boxes of any class merged (a truck is often also called a car)."""
    d = np.load(HERE / f"detections_{model}.npz")["d"]
    d = d[np.isin(d[:, 1], VEHICLES) & (d[:, 2] >= conf)]
    cut = np.searchsorted(d[:, 0], np.arange(FRAMES + 1))
    out = []
    for a, b in zip(cut[:-1], cut[1:]):
        s = sv.Detections(xyxy=d[a:b, 3:7], confidence=d[a:b, 2], class_id=d[a:b, 1].astype(int))
        out.append(s.with_nms(nms, class_agnostic=True) if nms and len(s) > 1 else s)
    return out


def track(dets, stride=1, **settings):
    """ByteTrack on every stride-th frame, library defaults unless given. Returns {id: array of frame, x1, y1, x2, y2, class}."""
    t = ByteTrackTracker(frame_rate=FPS / stride, **settings)
    rows = []
    for f in range(0, FRAMES, stride):
        r = t.update(dets[f])
        r = r[r.tracker_id >= 0]  # -1 means not confirmed yet
        if len(r):
            rows.append(np.column_stack([r.tracker_id, np.full(len(r), f), r.xyxy, r.class_id]))
    a = np.concatenate(rows); a = a[np.lexsort((a[:, 1], a[:, 0]))]
    ids, first = np.unique(a[:, 0], return_index=True)
    return {int(i): x[:, 1:] for i, x in zip(ids, np.split(a, first[1:]))}


def crossings(tracks, x, top=200):
    """Frame at which each track's centre first crosses x moving left. One crossing per track id.

    `top` drops the back road: no left-moving vehicle has its bottom edge between 160 and 240 px, however the drone drifts.
    """
    out = []
    for i, t in tracks.items():
        c = (t[:, 1] + t[:, 3]) / 2
        k = np.flatnonzero((c[:-1] >= x) & (c[1:] < x))
        if len(k):
            k = k[0]
            if t[k, 4] >= top:
                out.append((t[k, 0] + (t[k + 1, 0] - t[k, 0]) * (c[k] - x) / (c[k] - c[k + 1]), i))
    return sorted(out)


def score(times, truth, window=15):
    """Pair counts with hand-counted vehicles in time order, one to one, after removing the constant travel delay.

    A total can be right while misses and double counts cancel, so both are reported.
    """
    t, g = np.sort(np.asarray(times, float)), np.asarray([f for f, _ in truth], float)
    if not len(t):
        return {"count": 0, "missed": len(g), "extra": 0, "delay": None}
    def pair(delay):
        s, pairs, j = t - delay, [], 0
        for i, v in enumerate(g):  # both lists are sorted, so the earliest free match is optimal
            while j < len(s) and s[j] < v - window: j += 1
            if j < len(s) and s[j] <= v + window: pairs.append((i, j)); j += 1
        return pairs
    best = max(range(-60, 400, 3), key=lambda d: (len(pair(d)), -sum(abs(t[j] - d - g[i]) for i, j in pair(d))))
    p = pair(best)
    return {"count": len(t), "missed": len(g) - len(p), "extra": len(t) - len(p), "delay": best, "pairs": p}


if __name__ == "__main__":
    truth = hand_count()
    def line(tracks, x=600, top=200):
        s = score([f for f, _ in crossings(tracks, x, top)], truth)
        return {k: s[k] for k in ("count", "missed", "extra")}
    out = {"hand_count": len(truth)}
    for model in ("medium", "nano"):
        dets = load(model)
        runs = {s: track(dets, s) for s in (1, 2, 3, 4, 5, 6, 10)}
        out[model] = {f"every {s}": line(t) for s, t in runs.items()}
        if model == "medium":
            out["track_numbers"], out["line_without_zone"] = len(runs[1]), line(runs[1], top=0)["count"]
            # Plain overlap (IoU) is 0 for boxes that do not touch. Distance IoU goes below 0 and still says how far apart they are.
            out["medium_distance_iou"] = {f"every {s}": line(track(dets, s, iou=DIoU(), minimum_iou_threshold=-.5)) for s in (3, 5, 6, 10)}
    (HERE / "results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
