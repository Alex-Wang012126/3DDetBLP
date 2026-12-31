"""Build an offline viewer from paired A0 and A1 runs. Does not run the detector."""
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
    from collections import Counter,defaultdict,deque
    by_label=defaultdict(deque)
    for b in matched:
        by_label[b['classname']].append(b)
    counts=Counter(t['label'] for t in gt)
    unreliable={label for label in set(counts)|set(by_label) if len(by_label[label])!=counts[label]}
    if unreliable:
        print("Skip inconsistent 2D labels",frame['id'],sorted(unreliable))
    for j,t in enumerate(gt):
        if t["label"] in unreliable:
            t.update(objid=f"3D-{j}",xyxy=[0,0,0,0],missing2d=True,projection_warning=True)
            continue
        b=by_label[t['label']].popleft()
        x, y, w, h = map(float, b["gtBb2D"])
        t.update(objid=int(b["objid"]), xyxy=[x-1, y-1, x-1+w, y-1+h])
        pts = project(corners(t), np.array(frame["K"]), np.array(frame["Rtilt"]))
        t["projection_warning"] = pts is None or not iou2d(
            [*pts.min(axis=0), *pts.max(axis=0)], t["xyxy"])


def pair_by_position(rows, gt, overlap=iou):
    """Class-blind diagnostic only. Prefer more valid pairs, then greater total overlap."""
    if not rows or not gt:
        return
    overlaps = np.array([[iou2d(r["xyxy"], t["xyxy"]) for t in gt] for r in rows])
    weights = np.where(overlaps >= .5, min(overlaps.shape)+1+overlaps, 0.)
    ii, jj = linear_sum_assignment(weights, maximize=True)
    pairs = {i: j for i, j in zip(ii, jj) if weights[i, j]}
    for i, r in enumerate(rows):
        r["comparisons"] = [
            dict(iou2d=float(overlaps[i, k]), iou3d=overlap(r["box"], t) if r["box"] else None)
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


def inspect_frame(frame, proposals, rows, gt, thresholds, masks=None, dataset="dev100", trim=5, monocular=None):
    uid = frame["id"]
    folder = DATA / dataset / uid
    for name, digest in frame["sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input changed: {uid}/{name}")
    d = decode(cv2.imread(str(folder / "depth.png"), cv2.IMREAD_UNCHANGED))
    K, tilt = np.array(frame["K"]), np.array(frame["Rtilt"])
    used = [set() for _ in thresholds]
    if [{k:r[k] for k in ("id","xyxy","score","label")} for r in rows] != proposals:
        raise ValueError(f"Candidates out of sync: {uid}")
    for r in sorted(rows, key=lambda x: -x["score"]):
        a, b = np.floor(r["xyxy"][:2]).astype(int)
        c, e = np.ceil(r["xyxy"][2:]).astype(int)
        selected = d if masks is None else d*masks[r["id"]]
        r["points"] = int(np.count_nonzero(selected[b:e, a:c]))
        fitted = r["box"] if monocular else fit(r["xyxy"], selected, K, tilt, trim=trim)
        if (fitted is None) != (r["box"] is None) or (fitted and
                not all(np.allclose(fitted[k], r["box"][k]) for k in fitted)):
            raise ValueError(f"Fit does not reproduce: {r['id']}")
        r["match"] = [False] * len(thresholds)
        if not fitted:
            continue
        # Tie breaking and per-class index follow evaluate.score. Distinct frames
        # never compete for the same annotation, so matching can run per frame.
        ov, idx = max((((monocular or iou)(fitted, t), j) for j, t in enumerate(gt)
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


def export_masks(out, uid, rows, masks, quality):
    folder=out/"masks_png"/uid
    folder.mkdir(exist_ok=True,parents=True)
    info=[]
    if list(masks)!=[r["id"] for r in rows]:
        raise ValueError("Candidate order mismatch: "+uid)
    for r,m,q in zip(rows,masks.values(),quality,strict=True):
        name=folder/(r["id"].replace(":","_")+".png")
        if not cv2.imwrite(str(name),m*255,[cv2.IMWRITE_PNG_COMPRESSION,4]):
            raise IOError(name)
        if not np.array_equal(cv2.imread(str(name),0),m*255):
            raise ValueError("Mask roundtrip: "+str(name))
        l,t=np.floor(r["xyxy"][:2]).astype(int)
        x,y=np.ceil(r["xyxy"][2:]).astype(int)
        info.append(dict(path=name.relative_to(out).as_posix(),quality=float(q),
                         pixels=int(m.sum()),inside=int(m[t:y,l:x].sum())))
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    out = parser.parse_args().run
    if json.loads((out/"config.json").read_bytes()).get("dataset")=="dev1000":
        from inspect_lazy import build
        det=ROOT/"outputs/DetAny3D"/out.name/out.name.split("_")[0]
        build(out,det if (det/"summary.csv").exists() else None)
        return
    cfg, proposals, gt = [json.loads((out/"A1"/(f+".json")).read_bytes()) for f in
                          ("config","candidates","targets")]
    meta = annotations_2d()
    frames = []
    stats=[]
    for branch in ("A0","A1"):
        if gt != json.loads((out/branch/"targets.json").read_bytes()):
            raise ValueError("Ground truths differ")
        pred=json.loads((out/branch/"predictions.json").read_bytes())
        with (out/branch/"summary.csv").open(encoding="utf-8-sig") as f:
            summary=list(csv.DictReader(f))
        stats.append(summary)
        cutoffs=[float(x["iou"]) for x in summary]
        for i,frame in enumerate(cfg["frames"]):
            uid=frame["id"]
            masks=None
            if branch=="A1":
                with np.load(out/"masks"/(uid+".npz")) as record:
                    binary=np.unpackbits(record["bits"],axis=-1,count=frames[i]["w"])
                    masks=dict(zip(record["ids"].tolist(),binary,strict=True))
                    frames[i]["sam"]=export_masks(out,uid,proposals[uid],masks,record["quality"])
                frames[i]["runs"]=[encode(np.flatnonzero(np.diff(
                    m.ravel(),prepend=0,append=0)).astype("<u4").tobytes()) for m in masks.values()]
            view=inspect_frame(frame,proposals[uid],pred[uid],gt[uid],cutoffs,masks)
            if branch=="A0":
                frames.append(view)
                view["plain"]=view.pop("rows")
            else:
                frames[i]["rows"]=view["rows"]
        rows=[r for group in pred.values() for r in group]
        for j,s in enumerate(summary):
            if sum(r["match"][j] for r in rows)!=int(s["tp"]):
                raise ValueError("Mismatch with summary.csv")
    pairs=[]
    for frame, view in zip(cfg["frames"],frames,strict=True):
        uid=frame["id"]
        view["prompt"]=cfg["frame_prompts"][uid]["text"] if "frame_prompts" in cfg else cfg["prompt"]
        attach_gt(frame,view["gt"],cfg["labels"],meta)
        for key in ("rows","plain"):
            pair_by_position(view[key],view["gt"])
        for a,b in zip(view["plain"],view["rows"],strict=True):
            sp=b.get("spatial")
            g=view["gt"][sp["target"]] if sp and sp["primary"] else None
            pairs.append(dict(frame=frame["id"],candidate=a["id"],label=a["label"],
                gt=g["label"] if g else "",warning=g["projection_warning"] if g else "",
                points0=a["points"],points1=b["points"],
                iou0=(a["spatial"]["iou3d"] or 0) if g else "",
                iou1=(sp["iou3d"] or 0) if g else "",
                tp0=int(a["match"][0]),tp1=int(b["match"][0])))
    with (out/"masks_png"/"index.csv").open("w",newline="",encoding="utf-8-sig") as fp:
        writer=csv.DictWriter(fp,fieldnames=["id","label","path","quality","pixels","inside","valid"])
        writer.writeheader()
        for view in frames:
            for r,m in zip(view["rows"],view["sam"],strict=True):
                writer.writerow(dict(id=r["id"],label=r["label"],valid=r["points"],**m))
    with (out/"paired.csv").open("w",newline="",encoding="utf-8-sig") as fp:
        writer=csv.DictWriter(fp,fieldnames=pairs[0])
        writer.writeheader()
        writer.writerows(pairs)
    data=dict(frames=frames,prompt_mode=cfg.get("prompt_mode","A"),summary=stats[1],stats=stats,threshold=cfg["threshold"],model=cfg["model"],labels=cfg["labels"])
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    page = template.replace("/*RUN_DATA*/null", json.dumps(data, allow_nan=False).replace("</", "<\\/"))
    (out/"inspect.html").write_text(page, encoding="utf8")
    print(out/"inspect.html", len(frames), "frames,", len(rows), "candidates")


if __name__ == "__main__":
    main()
