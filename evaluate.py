"""Fit rectangle or masked boxes and evaluate on the frozen development frames."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from geometry import decode, fit, iou, corners, project
from prepare import DATA, select


def targets(row, labels):
    annotations = row["groundtruth3DBB"]
    if isinstance(annotations, dict):
        annotations = [annotations]
    result = []
    for obj in annotations:
        if obj["classname"] not in labels:
            continue
        if not np.allclose(np.abs(obj["basis"][2]), [0, 0, 1], atol=1e-4):
            raise ValueError("Non-upright annotation")
        result.append(dict(label=obj["classname"], center=obj["centroid"].tolist(),
                           size=(2*np.abs(obj["coeffs"])).tolist(), basis=obj["basis"].tolist()))
    return result


def score(gt, pred, label, threshold):
    objects = {uid: [b for b in rows if b["label"] == label] for uid, rows in gt.items()}
    n = sum(map(len, objects.values()))
    detections = [(uid, r) for uid, rows in pred.items() for r in rows
                  if r["label"] == label and r["box"] is not None]
    used = set()
    hits = []
    for uid, r in sorted(detections, key=lambda item: -item[1]["score"]):
        overlap, j = max(((iou(r["box"], b), j) for j, b in enumerate(objects[uid])),
                         default=(0., -1))
        hit = overlap >= threshold and (uid, j) not in used
        if hit:
            used.add((uid, j))
        hits.append(hit)
    precision = np.cumsum(hits)/(np.arange(len(hits))+1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = float(np.dot(hits, envelope)/n) if n else None
    return dict(label=label, iou=threshold, gt=n, predictions=len(hits), tp=sum(hits), AP=ap)


def draw(image, boxes, K, tilt, color, title):
    img = image.copy()
    for b in boxes:
        pts = project(corners(b), K, tilt)
        if pts is None:
            continue
        pts = np.rint(pts).astype(np.int32)
        for j in range(4):
            for a, z in [(j, (j+1)%4), (j+4, (j+1)%4+4), (j, j+4)]:
                cv2.line(img, pts[a], pts[z], color, 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (img.shape[1], 32), (30, 30, 30), -1)
    cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 1, cv2.LINE_AA)
    return img


def process(out, masks=None):
    cfg = json.loads((out/"config.json").read_bytes())
    dataset = cfg.get("dataset","dev100")
    trim = cfg.get("trim",5)
    proposals = json.loads((out/"candidates.json").read_bytes())
    labels = cfg["labels"]
    pred, gt = {}, {}
    for frame in cfg["frames"]:
        uid = frame["id"]
        folder = DATA/dataset/uid
        depth = decode(cv2.imread(str(folder/"depth.png"), cv2.IMREAD_UNCHANGED))
        image = cv2.imread(str(folder/"rgb.jpg"))
        if image.shape[:2] != depth.shape:
            raise ValueError("RGB and depth size mismatch: " + uid)
        K, tilt = np.array(frame["K"]), np.array(frame["Rtilt"])
        pred[uid] = []
        if masks is not None:
            with np.load(masks/(uid+".npz")) as record:
                if record["ids"].tolist()!=[r["id"] for r in proposals[uid]]:
                    raise ValueError("Masks out of order")
                keep = np.unpackbits(record["bits"],axis=-1,count=depth.shape[1]).astype(bool)
                if keep.shape!=(len(proposals[uid]),*depth.shape):
                    raise ValueError("Mask shape mismatch")
        for i,r in enumerate(proposals[uid]):
            d = depth if masks is None else depth*keep[i]
            pred[uid].append(dict(r,box=fit(r["xyxy"],d,K,tilt,trim=trim)))
    (out/"predictions.json").write_text(json.dumps(pred, indent=2, allow_nan=False))
    # B uses only the set of present class names. Neither mode uses GT boxes for fitting.
    rows = {f"{i:06d}": row for i, row in select(dataset)}
    (out/"overlays").mkdir(exist_ok=True)
    for frame in cfg["frames"]:
        uid = frame["id"]
        if rows[uid]["sequenceName"] != frame["sequence"]:
            raise ValueError("Annotation mismatch")
        gt[uid] = targets(rows[uid], labels)
        image = cv2.imread(str(DATA/dataset/uid/"rgb.jpg"))
        K, tilt = np.array(frame["K"]), np.array(frame["Rtilt"])
        boxes = [r["box"] for r in pred[uid] if r["box"]]
        left = draw(image, boxes, K, tilt, (0, 190, 255), uid+("  A0 rectangle" if masks is None else f"  A1 SAM {trim}-{100-trim}"))
        right = draw(image, gt[uid], K, tilt, (80, 240, 90), "Ground truth / selected classes")
        if not cv2.imwrite(str(out/"overlays"/(uid+".jpg")), np.hstack((left, right))):
            raise IOError("Overlay write failed")
    (out/"targets.json").write_text(json.dumps(gt, indent=2, allow_nan=False))
    write_scores(out,gt,pred,labels,proposals)


def write_scores(out,gt,pred,labels,proposals):
    details, summary = [], []
    for threshold in [0.25, 0.50]:
        metrics = [score(gt, pred, label, threshold) for label in labels]
        details.extend(metrics)
        aps = [m["AP"] for m in metrics if m["gt"]]
        summary.append(dict(iou=threshold, frames=len(gt), classes=len(aps),
                            gt=sum(m["gt"] for m in metrics),
                            candidates=sum(map(len, proposals.values())),
                            predictions=sum(m["predictions"] for m in metrics),
                            tp=sum(m["tp"] for m in metrics), mAP=float(np.mean(aps))))
        print(summary[-1])
    for name, table in [("classes", details), ("summary", summary)]:
        with (out/(name+".csv")).open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)
