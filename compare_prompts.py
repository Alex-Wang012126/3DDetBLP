"""Audit paired A/B runs. Count annotation coverage; never change detector outputs."""
import csv
import json
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from inspect_run import annotations_2d, attach_gt, iou2d
from evaluate import score


def read(path):
    return json.loads(path.read_bytes())


def save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coverage(candidates, gt, same):
    if not candidates or not gt:
        return 0
    matrix = np.array([[iou2d(c["xyxy"], t["xyxy"])
                        if not same or c["label"] == t["label"] else 0.
                        for t in gt] for c in candidates])
    allowed = matrix >= 0.5
    indices = linear_sum_assignment(allowed.astype(int), maximize=True)
    return int(allowed[indices].sum())


def compare(a, b):
    ac, bc = [read(p/"config.json") for p in (a, b)]
    if ac.get("prompt_mode", "A") != "A" or bc["prompt_mode"] != "B":
        raise ValueError("Expected A then B")
    for key in ["frames", "labels", "threshold", "weight_sha256", "fit"]:
        if ac[key] != bc[key]:
            raise ValueError("Inconsistent "+key)
    gt = read(b/"A1/targets.json")
    labels = bc["labels"]
    ca, cb = [read(p/"candidates.json") for p in (a, b)]
    summary = []
    for branch in ("A0", "A1"):
        for folder, candidates in [(a, ca), (b, cb)]:
            assert read(folder/branch/"targets.json") == gt
            assert read(folder/branch/"candidates.json") == candidates
        pred_a, pred_b = [read(p/branch/"predictions.json") for p in (a, b)]
        # Diagnostic only: suppress absent classes after the A detector has run.
        filtered = {uid:[r for r in rows if r["label"] in bc["frame_prompts"][uid]["labels"]]
                    for uid,rows in pred_a.items()}
        for mode,pred in [("A",pred_a),("A_filtered",filtered),("B",pred_b)]:
            for threshold in (0.25,0.50):
                values = [score(gt,pred,name,threshold) for name in labels]
                summary.append(dict(branch=branch,mode=mode,iou=threshold,
                                    tp=sum(v["tp"] for v in values),
                                    mAP=float(np.mean([v["AP"] for v in values if v["gt"]]))))
    meta = annotations_2d()
    audit = []
    for frame in bc["frames"]:
        uid = frame["id"]
        names = {obj["label"] for obj in gt[uid]}
        expected = [x for x in labels if x in names]
        prompt = bc["frame_prompts"][uid]
        assert prompt["labels"] == expected
        assert prompt["text"] == " ".join(x.replace("_"," ")+ "." for x in expected)
        assert all(c["label"] in names for c in cb[uid])
        attach_gt(frame,gt[uid],labels,meta)
        targets = [t for t in gt[uid] if not t.get("missing2d")]
        row = dict(frame=uid,text=prompt["text"],classes=len(names),gt=len(gt[uid]),available_2d=len(targets))
        for key,rows in [("A",ca[uid]),("B",cb[uid])]:
            row[key+"_candidates"] = len(rows)
            row[key+"_match_any"] = coverage(rows,targets,False)
            row[key+"_match_class"] = coverage(rows,targets,True)
        audit.append(row)
    save(b/"prompt_audit.csv",audit)
    save(b/"prompt_comparison.csv",summary)
    print("Frame totals", {k:sum(r[k] for r in audit) for k in list(audit[0])[2:]})
    print("Empty prompts",sum(not r["text"] for r in audit))
    for row in summary:
        print(*row.values())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a",type=Path)
    parser.add_argument("b",type=Path)
    args=parser.parse_args()
    compare(args.a,args.b)
