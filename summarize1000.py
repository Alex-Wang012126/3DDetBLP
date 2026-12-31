"""Audit exact per-frame prompts and export developer-set results without re-running models."""
import csv
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from prepare import select
from evaluate import score
from prompts import caption
from run import LABELS,EXTRA

def read(p):
    return json.loads(p.read_bytes())

def save(p, rows):
    with p.open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main(out,other):
    sys.path.append(str(Path(__file__).resolve().parents[1]/'DetAny3D'))
    from metrics import score as fullscore
    cfg=read(out/'config.json')
    proposals=read(out/'candidates.json')
    gt=read(out/'A1/targets.json')
    labels=cfg['labels']
    count=Counter(t['label'] for boxes in gt.values() for t in boxes)
    assert cfg['all_gt'] and cfg['prompt_mode']=='B' and cfg['dataset']=='dev1000'
    assert list(gt)==list(proposals)==[f['id'] for f in cfg['frames']] and len(gt)==1000
    assert labels==sorted(count)
    audit=[]
    for i,row in select('dev1000'):
        uid=f'{i:06d}'
        objs=row['groundtruth3DBB']
        if isinstance(objs,dict):objs=[objs]
        actual=cfg['frame_prompts'][uid]
        expected=sorted({t['classname'] for t in objs})
        assert actual==dict(labels=expected,text=caption(expected))
        assert len(gt[uid])==len(objs)
        assert all(p['label'] in expected for p in proposals[uid])
        audit.append(dict(frame=uid,classes=len(expected),prompt=actual['text'],gt=len(objs),
                          candidates=len(proposals[uid]),zero_volume=' '.join(t['label'] for t in gt[uid] if min(t['size'])<=0)))
    save(out/'prompt_audit.csv',audit)
    empty=sum(not x['classes'] for x in audit)
    zeros=[(x['frame'],x['zero_volume']) for x in audit if x['zero_volume']]
    affected=sorted({t['label'] for boxes in gt.values() for t in boxes if min(t['size'])<=0})
    valid={u:[t for t in boxes if min(t['size'])>0] for u,boxes in gt.items()}
    single=[k for k,v in count.items() if v==1]
    frequent=[k for k,v in count.items() if v>=10]
    summary=[]
    details=[]
    for key,folder in [('A0',out/'A0'),('A1',out/'A1'),('A1_wide',out/'A1_wide'),('DetAny3D',other)]:
        pred=read(folder/'predictions.json')
        assert list(pred)==list(gt)
        for uid in pred:
            assert [{k:r[k] for k in ('id','xyxy','label','score')} for r in pred[uid]]==proposals[uid]
        with (folder/'classes.csv').open(encoding='utf-8-sig') as fp:
            data=list(csv.DictReader(fp))
        with (folder/'summary.csv').open(encoding='utf-8-sig') as fp:
            ref=list(csv.DictReader(fp))
        for threshold in [.25,.50]:
            rows={r['label']:r for r in data if float(r['iou'])==threshold}
            assert sorted(rows)==labels and all(int(rows[x]['gt'])==count[x] for x in rows)
            details.extend(dict(method=key,**v) for v in rows.values())
            clean={x:float(r['AP']) for x,r in rows.items()}
            if key=='DetAny3D':
                changed=[s for s in fullscore(valid,pred,affected) if s['iou']==threshold]
            else:
                changed=[score(valid,pred,k,threshold) for k in affected]
            for s in changed:clean[s['label']]=s['AP']
            def ap(group):
                return float(np.mean([float(rows[k]['AP']) for k in group if k in rows]))
            tp=sum(int(r['tp']) for r in rows.values())
            refrow=next(s for s in ref if float(s['iou'])==threshold)
            assert tp==int(refrow['tp']) and np.isclose(ap(labels),float(refrow['mAP']))
            summary.append(dict(method=key,iou=threshold,frames=len(gt),classes=len(count),gt=sum(count.values()),
                candidates=sum(map(len,proposals.values())),boxes=sum(int(r['predictions']) for r in rows.values()),
                tp=tp,recall=tp/sum(count.values()),mAP=ap(labels),
                nonzero_gt_mAP=float(np.mean([v for v in clean.values() if v is not None])),
                frequent_mAP=ap(frequent),singleton_mAP=ap(single),core10_mAP=ap(LABELS),extended16_mAP=ap(LABELS+EXTRA)))
    save(out/'comparison.csv',summary)
    save(out/'per_class.csv',details)
    txt=['# SUN RGB-D 训练子集 · 每帧全部 GT 类别联合提示',
         '[逐帧查看器](inspect.html) · [汇总](comparison.csv) · [逐类结果](per_class.csv) · [逐帧提示](prompt_audit.csv) · [候选配对](paired.csv) · [DetAny3D 输出](../../DetAny3D/'+out.name+'/allGT/)',
         f'从 5,285 帧训练集保留已有 100 帧，再以固定种子 20261228 从其余训练帧无放回抽取 900 帧。测试集交集为零。共 {sum(count.values()):,} 个三维标注，{len(labels)} 个类名，{len(single)} 类仅有一个实例。{empty} 帧无标注，保留空预测。',
         f'每帧只用本帧三维 GT 类名，去重后按字母顺序排列，下划线换为空格。无统一候选类别限制。Grounding DINO Tiny 门槛 0.25，共 {sum(map(len,proposals.values())):,} 个候选。四种方法共用同一批二维框、标签和排序。真实框的位置、实例数和掩码均未作为提示。',
         'A0 对矩形内深度点取局部 5%–95% 分位。A1 使用同一矩形与 SAM ViT-B 前景的交集，分别取 5%–95% 和 1%–99% 分位。DetAny3D 接收 RGB、预测二维框及已知内参，未输入实测深度。检测命中按同类三维 IoU 计。',
         '## 全部类别的结果',
         '| 方法 | 有效预测框 | mAP@0.25 | mAP@0.50 | 命中数 @0.25 / @0.50 | 召回率 @0.25 / @0.50 |\n|---|---:|---:|---:|---:|---:|']
    for a,b in zip(summary[::2],summary[1::2]):
        txt[-1]+=f"\n| {a['method']} | {a['boxes']} | {a['mAP']:.2%} | {b['mAP']:.2%} | {a['tp']} / {b['tp']} | {a['recall']:.2%} / {b['recall']:.2%} |"
    txt+=['## 解释结果时需要保留的条件',
          'mAP 对所有出现的类别等权平均。召回率按目标数统计。已知每帧正类会影响误报和排序，不能用这些结果证明未知类别泛化，也不能与之前限定 10 或 16 类提示的分数直接排名。',
          '下表只在评分时选择子集，所有预测均来自本轮全类提示。各列为 mAP@0.25 / mAP@0.50。',
          f'| 方法 | 至少 10 例的 {len(frequent)} 类 | 仅 1 例的 {len(single)} 类 | 原 10 类 | 原 16 类 | 排除零体积 GT |\n|---|---:|---:|---:|---:|---:|']
    for a,b in zip(summary[::2],summary[1::2]):
        txt[-1]+='\n| '+a['method']+' | '+' | '.join(f"{a[k]:.2%} / {b[k]:.2%}" for k in ['frequent_mAP','singleton_mAP','core10_mAP','extended16_mAP','nonzero_gt_mAP'])+' |'
    txt+=['主表保留所有原始 GT，零体积标注的三维重叠为零。复核列仅从评分端剔除零体积 GT，提示与预测保持一致。涉及 '+ '、'.join(u+' '+k for u,k in zeros)+'。',
          '查看器可按帧号或候选 ID 跳转。按二维位置的配对只用于诊断，同类二维与三维记录数不一致时无法自动配对。正式三维 AP 保留这些标注。DetAny3D 页面中的实测点云和 SAM 掩码仅用于对照。']
    (out/'results.md').write_text('\n\n'.join(txt)+'\n',encoding='utf8')
    print('Verified shared inputs, exact prompts and counts.',len(summary),'summary rows')

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
