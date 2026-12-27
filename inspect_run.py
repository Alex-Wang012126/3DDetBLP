"""Build an offline viewer from a completed A run. Does not run the detector."""
import argparse
from base64 import b64encode
import csv
import hashlib
import json
from pathlib import Path
import zlib

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

from geometry import corners, decode, fit, iou, project
from prepare import BASE, DATA, ROOT, fetch


def annotations_2d():
    path = DATA / "SUNRGBDMeta2DBB_v2.mat"
    raw = path.read_bytes() if path.exists() else fetch(BASE + path.name, 0, 4300305)
    if hashlib.sha256(raw).hexdigest() != "d42020e95c6b654b2c81f0e04c8dba615b98733075e0c8605e6bd43bbb9b2899":
        raise ValueError("Unexpected SUNRGBDMeta2DBB_v2.mat version")
    if not path.exists():
        path.write_bytes(raw)
    return loadmat(path, simplify_cells=True)["SUNRGBDMeta2DBB"]


def iou2d(a, b):
    x, y, X, Y = a
    u, v, U, V = b
    inter = max(0, min(X, U)-max(x, u)) * max(0, min(Y, V)-max(y, v))
    union = (X-x)*(Y-y) + (U-u)*(V-v) - inter
    return inter/union if union > 0 else 0.


def attach_gt(frame, gt, labels, meta):
    """The v2 tables share object order after filtering has3dbox."""
    entry = meta[int(frame["id"])-1]
    if entry["sequenceName"] != frame["sequence"]:
        raise ValueError("2D annotation sequence mismatch")
    boxes = entry["groundtruth2DBB"]
    if isinstance(boxes, dict):
        boxes = [boxes]
    matched = [b for b in boxes if b["has3dbox"] and b["classname"] in labels]
    if [b["classname"] for b in matched] != [g["label"] for g in gt]:
        raise ValueError("2D and 3D annotation order mismatch in " + frame["id"])
    for t, b in zip(gt, matched):
        x, y, w, h = map(float, b["gtBb2D"])
        t.update(objid=int(b["objid"]), xyxy=[x-1, y-1, x-1+w, y-1+h])
        pts = project(corners(t), np.array(frame["K"]), np.array(frame["Rtilt"]))
        t["projection_warning"] = pts is None or not iou2d(
            [*pts.min(axis=0), *pts.max(axis=0)], t["xyxy"])


def pair_by_position(rows, gt):
    """Class-blind diagnostic only. Prefer more valid pairs, then greater total overlap."""
    if not rows or not gt:
        return
    overlaps = np.array([[iou2d(r["xyxy"], t["xyxy"]) for t in gt] for r in rows])
    weights = np.where(overlaps >= .5, min(overlaps.shape)+1+overlaps, 0.)
    ii, jj = linear_sum_assignment(weights, maximize=True)
    pairs = {i: j for i, j in zip(ii, jj) if weights[i, j]}
    for i, r in enumerate(rows):
        r["comparisons"] = [
            dict(iou2d=float(overlaps[i, k]), iou3d=iou(r["box"], t) if r["box"] else None)
            for k, t in enumerate(gt)
        ]
        j = int(pairs.get(i, overlaps[i].argmax()))
        r["best_2d_iou"] = float(overlaps[i].max())
        if overlaps[i, j] < .5:
            continue
        r["spatial"] = dict(target=j, primary=i in pairs, **r["comparisons"][j],
                            ambiguous=int((overlaps[i] >= .5).sum()) > 1)


def encode(data):
    return b64encode(data).decode("ascii")


def inspect_frame(frame, proposals, rows, gt, thresholds):
    uid = frame["id"]
    folder = DATA / "dev20" / uid
    for name, digest in frame["sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input changed: {uid}/{name}")
    d = decode(cv2.imread(str(folder / "depth.png"), cv2.IMREAD_UNCHANGED))
    K, tilt = np.array(frame["K"]), np.array(frame["Rtilt"])
    used = [set() for _ in thresholds]
    if [{k: v for k, v in r.items() if k != "box"} for r in rows] != proposals:
        raise ValueError(f"Candidates out of sync: {uid}")
    for r in sorted(rows, key=lambda x: -x["score"]):
        a, b = np.floor(r["xyxy"][:2]).astype(int)
        c, e = np.ceil(r["xyxy"][2:]).astype(int)
        r["points"] = int(np.count_nonzero(d[b:e, a:c]))
        fitted = fit(r["xyxy"], d, K, tilt)
        if (fitted is None) != (r["box"] is None) or (fitted and
                not all(np.allclose(fitted[k], r["box"][k]) for k in fitted)):
            raise ValueError(f"Fit does not reproduce: {r['id']}")
        r["match"] = [False] * len(thresholds)
        if not fitted:
            continue
        # Tie breaking and per-class index follow evaluate.score. Distinct frames
        # never compete for the same annotation, so matching can run per frame.
        ov, idx = max(((iou(fitted, t), j) for j, t in enumerate(gt)
                       if t["label"] == r["label"]), default=(0., -1))
        r.update(overlap=ov, target=idx)
        for j, cutoff in enumerate(thresholds):
            if ov >= cutoff and idx not in used[j]:
                used[j].add(idx)
                r["match"][j] = True
    mm = np.rint(d*1000).astype("<u2")
    return dict(id=uid, sensor=frame["sensor"], K=frame["K"], R=frame["Rtilt"],
                w=d.shape[1], h=d.shape[0], rows=rows, gt=gt,
                rgb=encode((folder/"rgb.jpg").read_bytes()),
                depth=encode(zlib.compress(mm.tobytes())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?")
    args = parser.parse_args()
    out = args.run or max(p.parent for p in (ROOT/"outputs/baseline").glob("A_dev20_*/summary.csv"))
    cfg, proposals, pred, gt = [json.loads((out/(f+".json")).read_bytes()) for f in
                               ("config", "candidates", "predictions", "targets")]
    with (out/"summary.csv").open(encoding="utf-8-sig") as f:
        summary = list(csv.DictReader(f))
    cutoffs = [float(s["iou"]) for s in summary]
    frames = []
    for frame in cfg["frames"]:
        uid = frame["id"]
        frames.append(inspect_frame(frame, proposals[uid], pred[uid], gt[uid], cutoffs))
    rows = [r for frame in frames for r in frame["rows"]]
    for j, s in enumerate(summary):
        if sum(r["match"][j] for r in rows) != int(s["tp"]):
            raise ValueError("Mismatch with summary.csv")
    # Only enrich the in-memory copy after verifying the original evaluation.
    meta = annotations_2d()
    for frame, view in zip(cfg["frames"], frames, strict=True):
        attach_gt(frame, view["gt"], cfg["labels"], meta)
        pair_by_position(view["rows"], view["gt"])
    data = dict(frames=frames, summary=summary, threshold=cfg["threshold"], model=cfg["model"])
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    page = template.replace("/*RUN_DATA*/null", json.dumps(data, allow_nan=False).replace("</", "<\\/"))
    (out/"inspect.html").write_text(page, encoding="utf8")
    print(out/"inspect.html", len(frames), "frames,", len(rows), "candidates")


if __name__ == "__main__":
    main()
