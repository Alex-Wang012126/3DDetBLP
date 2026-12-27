"""Export RGB overlays for three core10 cases. GT is only used for visualization."""
from pathlib import Path
import json,sys
import cv2
import numpy as np
from prepare import DATA
from evaluate import draw
from geometry import iou

def examples(out):
    frames={f['id']:f for f in json.loads((out/'config.json').read_bytes())['frames']}
    a,b,gt=[json.loads((out/name).read_bytes()) for name in
            ['A0/predictions.json','A1/predictions.json','A1/targets.json']]
    for uid in ['007297','006662','005235']:
        image=cv2.imread(str(DATA/'dev100'/uid/'rgb.jpg'))
        frame=frames[uid]
        K,R=np.array(frame['K']),np.array(frame['Rtilt'])
        r,s=[next(x for x in rows[uid] if x['id']==uid+':0') for rows in (a,b)]
        target=max((t for t in gt[uid] if t['label']==r['label']),key=lambda t:iou(r['box'],t))
        with np.load(out/'masks'/(uid+'.npz')) as z:
            mask=np.unpackbits(z['bits'][z['ids'].tolist().index(r['id'])],axis=-1,count=image.shape[1])
        x,y=np.floor(r['xyxy'][:2]).astype(int)
        X,Y=np.ceil(r['xyxy'][2:]).astype(int)
        keep=np.zeros_like(mask,bool)
        keep[y:Y,x:X]=mask[y:Y,x:X]
        seg=image.copy()
        seg[keep]=.55*seg[keep]+.45*np.array([255,194,0])
        cv2.rectangle(seg,(x,y),(X,Y),(0,183,255),2)
        seg=draw(seg,[],K,R,(255,223,99),uid+" / "+r['label']+" / SAM")
        panels=[seg]
        for name,row in [('A0',r),('A1',s)]:
            box=row['box']
            label=f"{name}  {box['points']} pts   IoU {iou(box,target):.3f}"
            canvas=draw(image,[target],K,R,(80,240,90),"")
            panels.append(draw(canvas,[box],K,R,(0,190,255),label))
        if not cv2.imwrite(str(out/(uid+".jpg")),np.hstack(panels)):
            raise IOError(uid)

if __name__=='__main__':
    examples(Path(sys.argv[1]))
