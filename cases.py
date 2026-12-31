"""Inspect one spatially matched candidate at a time, without changing the evaluation."""
from report import ROOT,load,draw,annotations_2d,attach_gt,pair_by_position,overlap
from pathlib import Path
import numpy as np,cv2,sys

def cases(out):
    cfg=load(out/'config.json')
    src=ROOT/'outputs/baseline_SAM'/cfg['source']
    labels=cfg['labels']
    gt=load(src/'A1/targets.json')
    det=load(out/'predictions.json')
    a0=load(src/'A0/predictions.json')
    a1=load(src/'A1/predictions.json')
    meta=annotations_2d()
    folder=out/'cases'
    folder.mkdir(exist_ok=True)
    for frame in load(src/'config.json')['frames']:
        uid=frame['id']
        attach_gt(frame,gt[uid],labels,meta)
        pair_by_position(a1[uid],gt[uid])
        image=cv2.imread(str(ROOT/'datasets/SUN_RGBD/dev100'/uid/'rgb.jpg'))
        K,T=np.array(frame['K']),np.array(frame['Rtilt'])
        for i,r in enumerate(a1[uid]):
            sp=r.get("spatial")
            if not sp or not sp['primary']:continue
            target=gt[uid][sp["target"]]
            if target["projection_warning"] or target["label"]!=r["label"]:continue
            panels=[]
            for name,pred in [('A0',a0),('A1',a1),('DetAny3D',det)]:
                b=pred[uid][i]['box']
                value=f"{overlap(b,target):.3f}" if b else "no box"
                img=draw(image,[target],K,T,(90,240,70),"")
                img=draw(img,[b] if b else [],K,T,(0,190,255),f"{name} / {r['label']} / {value}")
                panels.append(img)
            if not cv2.imwrite(str(folder/(r['id'].replace(':','_')+'.jpg')),np.hstack(panels)):
                raise IOError(r['id'])

if __name__=='__main__':
    cases(Path(sys.argv[1]))
