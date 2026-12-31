"""DetAny3D single-GPU inference with shared SUN RGB-D 2D candidates."""
import argparse,json,hashlib,time
import numpy as np
from PIL import Image
import runtime
import torch
from fetch import ROOT,SHA

def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2),encoding="utf8")
    tmp.replace(path)

def read(path):
    return json.loads(path.read_bytes())

SOURCES=[ROOT/'outputs/baseline_SAM/core10_dev100_20261227_012407',ROOT/'outputs/baseline_SAM/extended16_dev100_20261227_012439']
TO_DEPTH=np.array([[1,0,0],[0,0,1],[0,-1,0]])

@torch.inference_mode()
def predict(model,cfg,frame,rows,dataset='dev100'):
    from demo_ops import preprocess,preprocess_dino,decode_bboxes,rotation_6d_to_matrix
    from detect_anything.utils.transforms import ResizeLongestSide
    uid=frame["id"]
    path=ROOT/'datasets/SUN_RGBD'/dataset/uid/'rgb.jpg'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=frame['sha256']['rgb.jpg']:
        raise ValueError(uid)
    if not rows:return []
    image=np.array(Image.open(path).convert('RGB'))
    h,w=image.shape[:2]
    trans=ResizeLongestSide(cfg.model.pad)
    H,W=trans.get_preprocess_shape(h,w,cfg.model.pad)
    pixels=torch.from_numpy(image).permute(2,0,1)[None].float()
    pixels=trans.apply_image_torch(pixels)
    # Center crop to patch multiples as in deploy.py. Apply the same offset to K and prompts.
    dy,dx=H%14//2,W%14//2
    pixels=pixels[:,:,dy:dy+H//14*14,dx:dx+W//14*14]
    ph,pw=pixels.shape[-2:]
    k=np.array(frame['K'],dtype=float)
    k[:2,2]-=1
    k[:2]*=np.array([W/w,H/h])[:,None]
    k[:2,2]-=[dx,dy]
    K=torch.as_tensor(k,device='cuda',dtype=torch.float32)[None]
    prompts=trans.apply_boxes_torch(torch.tensor([r['xyxy'] for r in rows]),(h,w))
    prompts-=torch.tensor([dx,dy,dx,dy])
    prompts[:,0::2].clamp_(0,pw)
    prompts[:,1::2].clamp_(0,ph)
    inputs=dict(images=preprocess(pixels,cfg).cuda(),image_for_dino=preprocess_dino(pixels).cuda(),
                images_shape=torch.tensor([[ph,pw]],device='cuda',dtype=torch.float32),
                vit_pad_size=torch.tensor([[ph//16,pw//16]],device='cuda'),
                gt_intrinsic=K,boxes_coords=prompts.int().cuda())
    output=model(inputs)
    _,decoded=decode_bboxes(output,cfg,K)
    rotations=rotation_6d_to_matrix(output['pred_pose_6d']).cpu().double().numpy()
    quality=output['pred_box_ious'].amax(dim=1).cpu().tolist()
    M=np.array(frame['Rtilt'])@TO_DEPTH
    result=[]
    for row,box,rot,q in zip(rows,decoded.cpu().double().numpy(),rotations,quality,strict=True):
        if not np.isfinite(box).all() or not np.allclose(rot.T@rot,np.eye(3),atol=1e-3):
            raise ValueError(row["id"])
        result.append(dict(row,box=dict(center=(M@box[:3]).tolist(),size=box[3:6].tolist(),
                              basis=(M@rot).T.tolist()),camera_box=box[:6].tolist(),
                              camera_rotation=rot.tolist(),box_quality=q))
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=str,default='shared_dev100')
    parser.add_argument('--source',help='Name of a frozen run under outputs/baseline_SAM')
    args=parser.parse_args()
    out=ROOT/'outputs/DetAny3D'/args.out
    out.mkdir(parents=True,exist_ok=True)
    sources=[ROOT/'outputs/baseline_SAM'/args.source] if args.source else SOURCES
    cfgs=[read(p/'config.json') for p in sources]
    candidates=[read(p/'candidates.json') for p in sources]
    for meta,preds in zip(cfgs,candidates,strict=True):
        if list(preds)!=[f['id'] for f in meta['frames']] or meta['frames']!=cfgs[0]['frames']:
            raise ValueError('Candidate frame mismatch')
    model,cfg=runtime.model_setup()
    print("Model ready",flush=True)
    start=time.perf_counter()
    for src,meta,preds in zip(sources,cfgs,candidates,strict=True):
        dest=out/src.name.split('_')[0]
        cache=dest/'frames'
        cache.mkdir(exist_ok=True,parents=True)
        config=dict(source=src.name,labels=meta['labels'],sha256=SHA,commit=runtime.REV,
                    prompt=meta['prompt'],device=torch.cuda.get_device_name(),torch=torch.__version__,
                    input="RGB + measured intrinsics + frozen 2D boxes, no depth",
                    candidate_sha256=hashlib.sha256((src/'candidates.json').read_bytes()).hexdigest())
        if args.source:
            config.update(dataset=meta.get('dataset','dev100'),prompt_mode=meta.get('prompt_mode','A'),
                          input_config_sha256=hashlib.sha256((src/'config.json').read_bytes()).hexdigest())
        if (dest/'config.json').exists() and config!=read(dest/'config.json'):
            raise ValueError("Use a fresh output name")
        write(dest/'config.json',config)
        results={}
        for i,frame in enumerate(meta['frames'],1):
            uid=frame['id']
            path=cache/(uid+'.json')
            if not path.exists():write(path,predict(model,cfg,frame,preds[uid],meta.get("dataset","dev100")))
            results[uid]=read(path)
            if i==1 or i%10==0:
                print(dest.name,i,round(time.perf_counter()-start,1),'s',flush=True)
        write(dest/'predictions.json',results)
        print('Peak MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)

if __name__=='__main__':
    main()
