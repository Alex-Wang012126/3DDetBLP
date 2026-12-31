"""Offline per-frame viewer. Only a compact jump index is embedded in the HTML."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
from geometry import iou
from inspect_run import (ROOT, attach_gt, annotations_2d, encode, export_masks,
                         inspect_frame, pair_by_position)


def read(p):
    return json.loads(p.read_bytes())


def build(out, det=None):
    cfg=read(out/'config.json')
    proposals=read(out/'candidates.json')
    gt=read(out/'A1/targets.json')
    paths={'plain':out/'A0','rows':out/'A1'}
    if (out/'A1_wide/summary.csv').exists():
        paths['wide']=out/'A1_wide'
    if det:
        if read(det/'config.json')['source']!=out.name:
            raise ValueError("Wrong DetAny3D source")
        sys.path.append(str(ROOT/'code/DetAny3D'))
        from metrics import overlap
        paths['det']=det
    stats=[]
    preds={}
    for key,folder in paths.items():
        if key!='det' and read(folder/'targets.json')!=gt:
            raise ValueError("Different ground truth")
        preds[key]=read(folder/'predictions.json')
        with (folder/'summary.csv').open(encoding='utf-8-sig') as fp:
            stats.append(list(csv.DictReader(fp)))
        if list(preds[key])!=list(gt) or [float(x['iou']) for x in stats[-1]]!=[.25,.5]:
            raise ValueError(key)
    totals={k:[0,0] for k in paths}
    meta=annotations_2d()
    folder=out/'viewer_frames'
    folder.mkdir(exist_ok=True)
    index=[]
    mask_rows=[]
    pairs=[]
    for j,frame in enumerate(cfg['frames'],1):
        uid=frame['id']
        targets=gt[uid]
        attach_gt(frame,targets,cfg['labels'],meta)
        view={}
        for key in paths:
            is_det=key=='det'
            rows=preds[key].pop(uid)
            q=inspect_frame(frame,proposals[uid],rows,targets,[.25,.5],
                masks if key in ('rows','wide') else None, cfg.get('dataset','dev100'),
                trim=1 if key=='wide' else 5,monocular=overlap if is_det else None)
            pair_by_position(rows,targets,overlap if is_det else iou)
            if key=='plain':
                view=q
                view['prompt']=cfg['frame_prompts'][uid]['text'] if 'frame_prompts' in cfg else cfg['prompt']
                view.pop('rows')
                with np.load(out/'masks'/(uid+'.npz')) as record:
                    binary=np.unpackbits(record['bits'],axis=-1,count=view['w'])
                    masks=dict(zip(record['ids'].tolist(),binary,strict=True))
                    view['sam']=export_masks(out,uid,proposals[uid],masks,record['quality'])
                view['runs']=[encode(np.flatnonzero(np.diff(
                    m.ravel(),prepend=0,append=0)).astype('<u4').tobytes()) for m in masks.values()]
            view[key]=rows
            for i in range(2):
                totals[key][i]+=sum(r['match'][i] for r in rows)
        short=[]
        for i,(r,m) in enumerate(zip(view['rows'],view['sam'],strict=True)):
            mask_rows.append(dict(id=r['id'],label=r['label'],valid=r['points'],**m))
            sp=r.get('spatial')
            row=dict(id=r['id'],label=r['label'])
            if sp: row['spatial']=dict(target=sp['target'],primary=sp['primary'])
            short.append(row)
            g=targets[sp['target']] if sp and sp['primary'] else None
            a=view['plain'][i]
            pair=dict(frame=uid,candidate=r['id'],label=r['label'],gt=g['label'] if g else '',
                      warning=g['projection_warning'] if g else '',points0=a['points'],points1=r['points'])
            for key in paths:
                b=view[key][i]
                suffix={'plain':'0','rows':'1','wide':'_wide','det':'_det'}[key]
                pair['iou'+suffix]=(b['spatial']['iou3d'] or 0) if g else ''
                pair['tp'+suffix]=int(b['match'][0])
                pair['tp50'+suffix]=int(b['match'][1])
            pairs.append(pair)
        index.append(dict(id=uid,sensor=frame['sensor'],rows=short,gt=[dict(label=t['label']) for t in targets]))
        payload=json.dumps(view,allow_nan=False,separators=(',',':'))
        (folder/(uid+'.js')).write_text('document.currentScript.frame='+payload+';',encoding='utf8')
        if j%100==0: print('viewer',j,flush=True)
    for k,summary in zip(paths,stats,strict=True):
        if totals[k]!=[int(t['tp']) for t in summary]:
            raise ValueError((k,totals[k],summary))
    for p,table in [(out/'masks_png/index.csv',mask_rows),(out/'paired.csv',pairs)]:
        with p.open('w',newline='',encoding='utf-8-sig') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    data=dict(frames=index,branches=list(paths),lazy=True,stats=stats,summary=stats[1],
              threshold=cfg['threshold'],model=cfg['model'],labels=cfg['labels'],
              prompt_mode=cfg.get('prompt_mode','A'),all_gt=cfg.get('all_gt',False))
    template=Path(__file__).with_name('viewer.html').read_text(encoding='utf8')
    html=template.replace('/*RUN_DATA*/null',json.dumps(data,allow_nan=False,separators=(',',':')).replace('</','<\\/'))
    (out/'inspect.html').write_text(html,encoding='utf8')
    print(len(index),'frames',len(pairs),'candidates',totals)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--det',type=Path)
    args=parser.parse_args()
    build(args.run,args.det)
