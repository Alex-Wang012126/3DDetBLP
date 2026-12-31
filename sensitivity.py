"""Exploratory only. Re-fit the same candidates at 1%-99% using the cached masks."""
from pathlib import Path
import csv,json,sys
import cv2
import numpy as np
from geometry import decode,fit
from evaluate import score
from prepare import DATA

def compare(out):
    cfg,rows,gt=[json.loads((out/'A1'/(name+'.json')).read_bytes()) for name in
                 ('config','candidates','targets')]
    preds={"A0":{},"A1":{}}
    for frame in cfg["frames"]:
        uid=frame["id"]
        d=decode(cv2.imread(str(DATA/cfg.get('dataset','dev100')/uid/'depth.png'),-1))
        with np.load(out/'masks'/(uid+'.npz')) as archive:
            assert archive["ids"].tolist()==[r["id"] for r in rows[uid]]
            masks=np.unpackbits(archive["bits"],axis=-1,count=d.shape[1])
        K,R=np.array(frame["K"]),np.array(frame["Rtilt"])
        for method,pred in preds.items():
            pred[uid]=[dict(r,box=fit(r["xyxy"],d if method=="A0" else d*masks[i],K,R,trim=1))
                       for i,r in enumerate(rows[uid])]
    table=[]
    for method,pred in preds.items():
        for threshold in (.25,.5):
            scores=[score(gt,pred,name,threshold) for name in cfg["labels"]]
            print(out.name,method,threshold,sum(x["tp"] for x in scores),
                  np.mean([x["AP"] for x in scores if x["gt"]]),flush=True)
            table.extend(dict(method=method,trim=1,**s) for s in scores)
    with (out/"sensitivity.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)

if __name__=="__main__":
    compare(Path(sys.argv[1]))
