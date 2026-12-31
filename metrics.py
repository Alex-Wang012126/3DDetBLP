"""Full orientation overlap; SUN RGB-D metadata basis vectors are rows."""
from itertools import combinations
import numpy as np
from scipy.spatial import ConvexHull
TRIPLES=np.array(list(combinations(range(12),3)))

def planes(box):
    axes=np.asarray(box['basis'])
    n=np.linalg.inv(axes).T
    n=np.vstack([n,-n])
    b=n@box['center']+np.tile(box['size'],2)*0.5
    return n,b

def overlap(a,b):
    if min(a['size'])<=0 or min(b['size'])<=0:
        return 0.
    half=lambda q:np.asarray(q['size'])@np.abs(q['basis'])/2
    if np.any(np.abs(np.subtract(a['center'],b['center']))>half(a)+half(b)):
        return 0.
    na,ba=planes(a)
    nb,bb=planes(b)
    normals=np.vstack([na,nb])
    offsets=np.concatenate([ba,bb])
    # Intersect triples of faces then keep vertices in both closed boxes.
    t=TRIPLES[np.abs(np.linalg.det(normals[TRIPLES]))>1e-9]
    vertices=np.linalg.solve(normals[t],offsets[t,None])[...,0]
    vertices=vertices[(vertices@normals.T<=offsets+1e-8).all(axis=1)]
    if len(vertices)<4 or np.linalg.matrix_rank(vertices-vertices[0],tol=1e-8)<3:
        return 0.
    v=ConvexHull(vertices).volume
    # Retain the product-of-side-lengths convention used by the baseline.
    return float(np.clip(v/(np.prod(a['size'])+np.prod(b['size'])-v),0,1))

def score(gt,pred,labels):
    table=[]
    for name in labels:
        targets={uid:[b for b in boxes if b["label"]==name] for uid,boxes in gt.items()}
        n=sum(map(len,targets.values()))
        rows=[(uid,r) for uid,group in pred.items() for r in group if r['label']==name and r['box']]
        ranked=[]
        for uid,r in sorted(rows,key=lambda x:-x[1]['score']):
            value,i=max(((overlap(r['box'],t),i) for i,t in enumerate(targets[uid])),default=(0.,-1))
            ranked.append((uid,i,value))
        for threshold in [.25,.5]:
            hits=[]
            used=set()
            for uid,i,v in ranked:
                hit=v>=threshold and (uid,i) not in used
                if hit:used.add((uid,i))
                hits.append(hit)
            precision=np.cumsum(hits)/(np.arange(len(hits))+1)
            envelope=np.maximum.accumulate(precision[::-1])[::-1]
            ap=float(np.dot(hits,envelope)/n) if n else None
            table.append(dict(label=name,iou=threshold,gt=n,predictions=len(hits),tp=sum(hits),AP=ap))
    return table

if __name__=="__main__":
    from scipy.spatial.transform import Rotation
    a=dict(center=[0,0,0],size=[2,1,1],basis=np.eye(3))
    assert np.isclose(overlap(a,a),1)
    assert np.isclose(overlap(a,dict(a,center=[1,0,0])),1/3)
    assert overlap(a,dict(a,center=[2,0,0]))==0
    b=dict(a,basis=Rotation.from_euler('xyz',[.5,.6,.7]).as_matrix())
    assert np.isclose(overlap(b,b),1) and np.isclose(overlap(a,b),overlap(b,a))
    print('3D overlap checks OK')
