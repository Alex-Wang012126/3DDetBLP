"""Compare the same candidate IDs with the same ranking. Evaluation only, no inference."""
from pathlib import Path
import argparse,csv,json,sys,hashlib
import numpy as np
import cv2
from metrics import score,overlap
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code/baseline_SAM'))
from inspect_run import annotations_2d,attach_gt,pair_by_position
from evaluate import draw
from geometry import corners

def load(path):
    return json.loads(path.read_bytes())

def save(path,rows):
    with path.open("w",encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def check_baseline(src,gt,pred,names):
    ref=list(csv.DictReader((src/'classes.csv').open(encoding='utf-8-sig')))
    for item in score(gt,pred,names):
        orig=next(x for x in ref if x['label']==item['label'] and float(x['iou'])==item['iou'])
        same_ap = (not orig['AP'] and item['AP'] is None) or (orig['AP'] and np.isclose(float(orig['AP']),item['AP']))
        assert int(orig['tp'])==item['tp'] and same_ap, (item,orig)

def evaluate(out):
    cfg=load(out/'config.json')
    src=ROOT/'outputs/baseline_SAM'/cfg['source']
    labels=cfg['labels']
    frames=load(src/'config.json')['frames']
    gt=load(src/'A1/targets.json')
    det=load(out/'predictions.json')
    props=load(src/'candidates.json')
    assert list(det)==list(gt)==list(props)==[f['id'] for f in frames]
    assert hashlib.sha256((src/'candidates.json').read_bytes()).hexdigest()==cfg['candidate_sha256']
    if 'input_config_sha256' in cfg:
        assert hashlib.sha256((src/'config.json').read_bytes()).hexdigest()==cfg['input_config_sha256']
    for uid,rows in det.items():
        assert [{key:r[key] for key in ('id','xyxy','score','label')} for r in rows]==props[uid]
    branches={k:load(src/k/'predictions.json') for k in ('A0','A1')}
    if (src/'A1_wide/predictions.json').exists():
        branches['A1_wide']=load(src/'A1_wide/predictions.json')
    for k,p in branches.items():
        check_baseline(src/k,gt,p,labels)
    print('Confirmed AP and TP with oriented IoU:',list(branches),flush=True)
    details=score(gt,det,labels)
    save(out/'classes.csv',details)
    summary=[]
    for threshold in (.25,.5):
        rows=[r for r in details if r['iou']==threshold]
        summary.append(dict(iou=threshold,frames=len(gt),classes=len(labels),
            gt=sum(r['gt'] for r in rows),predictions=sum(r['predictions'] for r in rows),
            tp=sum(r['tp'] for r in rows),mAP=float(np.mean([r['AP'] for r in rows if r['gt']]))))
    save(out/'summary.csv',summary)
    print(summary,flush=True)
    branches['DetAny3D']=det
    meta=annotations_2d()
    pairs=[]
    overlay=out/'overlays'
    overlay.mkdir(exist_ok=True)
    for frame in frames:
        uid=frame['id']
        attach_gt(frame,gt[uid],labels,meta)
        pair_by_position(branches['A1'][uid],gt[uid])
        for i,r in enumerate(branches['A1'][uid]):
            sp=r.get('spatial')
            if not sp or not sp['primary']:continue
            t=gt[uid][sp['target']]
            if t['projection_warning'] or t['label']!=r['label']:continue
            if min(t['size'])<=0:continue
            row=dict(id=r['id'],label=r['label'],gt_id=t['objid'],iou2d=sp['iou2d'])
            for k,p in branches.items():
                box=p[uid][i]['box']
                row[k]=overlap(box,t) if box else 0
                row[k+'_err']=np.linalg.norm(np.subtract(box['center'],t['center'])) if box else None
                row[k+'_volume']=np.prod(box['size'])/np.prod(t['size']) if box else None
            pairs.append(row)
        K,R=np.array(frame['K']),np.array(frame['Rtilt'])
        img=cv2.imread(str(ROOT/'datasets/SUN_RGBD'/cfg.get('dataset','dev100')/uid/'rgb.jpg'))
        panels=[draw(img,[r['box'] for r in p[uid] if r['box']],K,R,color,k)
                for (k,p),color in zip(branches.items(),[(0,190,255),(255,215,60),(230,130,250)] if len(branches)==3 else [(0,190,255),(255,215,60),(180,220,90),(230,130,250)])]
        panels.append(draw(img,gt[uid],K,R,(70,240,110),'Ground truth'))
        if len(panels)==5:
            panels.insert(0,img)
        if not cv2.imwrite(str(overlay/(uid+'.jpg')),np.vstack([np.hstack(q) for q in np.split(np.asarray(panels),2)])):
            raise IOError(uid)
    save(out/'paired.csv',pairs)
    valid=[r for r in pairs if all(r[k+'_err'] is not None for k in branches)]
    print(len(pairs),'paired,',len(valid),'common valid boxes')
    for k in branches:
        print(k, np.median([[r[k],r[k+'_err'],r[k+'_volume']] for r in valid],axis=0))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    evaluate(parser.parse_args().folder)
