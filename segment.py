"""One SAM image encoding per frame. All masks use box prompts only."""
import json
from time import perf_counter
import torch
import numpy as np
from PIL import Image
from transformers import SamModel, SamProcessor
from prepare import DATA
from run import SAM, verify, write
from fetch_sam import FILES, REV
from evaluate import process as evaluate

@torch.inference_mode()
def segment(image, rows, model, processor):
    w,h=image.size
    if not rows:
        return np.zeros((0,h,w),bool),np.empty(0)
    inputs=processor(images=image,input_boxes=[[r['xyxy'] for r in rows]],return_tensors='pt')
    pixels=inputs.pixel_values.to(model.device)
    features=model.get_image_embeddings(pixels)
    masks,quality=[],[]
    for boxes in inputs.input_boxes.split(16,dim=1):
        result=model(image_embeddings=features,input_boxes=boxes.to(model.device),
                     multimask_output=False)
        batch=processor.image_processor.post_process_masks(
            result.pred_masks,inputs.original_sizes,inputs.reshaped_input_sizes)[0]
        masks.append(batch[:,0].cpu().numpy())
        quality.extend(result.iou_scores[0,:,0].cpu().tolist())
    masks=np.concatenate(masks)
    if masks.shape!=(len(rows),h,w) or masks.dtype!=np.bool_:
        raise ValueError("Expected one binary mask per box")
    return masks,np.array(quality)

def process(out,wide=False):
    cfg,rows=[json.loads((out/(f+".json")).read_bytes()) for f in ("config","candidates")]
    for name,(_,digest) in FILES.items():
        verify(SAM/name,digest)
    device="cuda" if torch.cuda.is_available() else "cpu"
    if device=="cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model=SamModel.from_pretrained(SAM,local_files_only=True,use_safetensors=True).to(device).eval()
    processor=SamProcessor.from_pretrained(SAM,local_files_only=True)
    folder=out/"masks"
    folder.mkdir(exist_ok=True)
    start=perf_counter()
    for j,frame in enumerate(cfg["frames"],1):
        uid=frame["id"]
        src=DATA/cfg.get("dataset","dev100")/uid
        for name,digest in frame["sha256"].items():
            verify(src/name,digest)
        rgb=Image.open(src/"rgb.jpg").convert("RGB")
        masks,quality=segment(rgb,rows[uid],model,processor)
        np.savez_compressed(folder/(uid+".npz"),ids=np.array([r["id"] for r in rows[uid]]),
                            bits=np.packbits(masks,axis=-1),quality=quality)
        if j%10==0 or j==1:
            print("SAM",j,flush=True)
    log=dict(revision=REV,model="facebook/sam-vit-base",sha256=FILES["model.safetensors"][1],
             seconds=perf_counter()-start,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None,
             input="RGB, XYXY box",selection="single mask intersect box, no fallback")
    print(log,flush=True)
    write(out/"sam.json",log)
    for name in (["A0","A1","A1_wide"] if wide else ["A0","A1"]):
        dst=out/name
        dst.mkdir(exist_ok=True)
        trim=1 if name=="A1_wide" else 5
        write(dst/"config.json",dict(cfg,group=name,trim=trim,
              fit=f"XY PCA, {trim}-{100-trim} percentiles on each axis"))
        write(dst/"candidates.json",rows)
        evaluate(dst,None if name=="A0" else folder)
