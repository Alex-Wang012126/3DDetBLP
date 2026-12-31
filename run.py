"""Paired A0 / A1: Grounding DINO on RGB, followed by measured-depth geometry."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

from prepare import DATA, ROOT, select
from prompts import DEFAULT_PROMPT_MODE, caption, frame_prompts

MODEL = ROOT / "pretrained_weights/grounding-dino-tiny"
SHA = "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"
LABELS = ["bed", "table", "sofa", "chair", "toilet", "desk", "dresser", "night_stand",
          "bookshelf", "bathtub"]
EXTRA = ["pillow","computer","lamp","garbage_bin","box","sink"]
SAM = ROOT / "pretrained_weights/sam-vit-base"
SAM_SHA = "892c410e496344e527255ccdcb2cb7244a609acb5389c7c4fdba1288f861c579"


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {path}")


@torch.inference_mode()
def detect(image, model, processor, threshold, frame_id, names, prompt):
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)
    output = model(**inputs)
    # Keep one class per query. Ignore punctuation and special tokens.
    ids = inputs.input_ids[0].tolist()
    dot = processor.tokenizer.convert_tokens_to_ids(".")
    boundaries = [0] + [j for j, token in enumerate(ids) if token == dot]
    if len(boundaries) != len(names)+1:
        raise ValueError("Unexpected tokenizer boundaries")
    probs = output.logits[0].sigmoid()
    per_class = torch.stack([probs[:, a+1:b].amax(1)
                             for a, b in zip(boundaries, boundaries[1:])], dim=1)
    scores, labels = per_class.max(1)
    cx, cy, w, h = output.pred_boxes[0].unbind(-1)
    boxes = torch.stack([cx-w/2, cy-h/2, cx+w/2, cy+h/2], -1).clamp(0, 1)
    boxes *= boxes.new_tensor([image.width, image.height]*2)
    keep = torch.where(scores >= threshold)[0]
    rows = [dict(id=f"{frame_id}:{q}", label=names[cls], score=score, xyxy=box)
            for q, cls, score, box in zip(keep.tolist(), labels[keep].tolist(),
                                         scores[keep].tolist(), boxes[keep].tolist())]
    return sorted(rows, key=lambda x: -x["score"])



def detect_all(out, extended, threshold, mode=DEFAULT_PROMPT_MODE, dataset="dev100", all_gt=False):
    names = LABELS + (EXTRA if extended else [])
    prompt = caption(names) if mode == "A" else None
    frames = json.loads((DATA / (dataset+".json")).read_bytes())
    selected = select(dataset)
    if [(f["id"],f["sequence"]) for f in frames] != [(f"{i:06d}",r["sequenceName"]) for i,r in selected]:
        raise ValueError("Manifest does not match training selection")
    prompts = frame_prompts(frames, None if all_gt else names, mode, annotations=lambda: selected)
    if all_gt:
        names=sorted({label for query in prompts.values() for label in query["labels"]})
    verify(MODEL/"model.safetensors", SHA)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, use_fast=False)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True, disable_custom_kernels=True
    ).to(device).eval()
    out.mkdir(parents=True)
    print(out, flush=True)
    write(out/"config.json", dict(dataset=dataset, labels=names, prompt=prompt, prompt_mode=mode, all_gt=all_gt,
          frame_prompts=prompts, threshold=threshold,
          model=MODEL.name, revision=json.loads((MODEL/"info.json").read_bytes())["sha"],
          weight_sha256=SHA, device=torch.cuda.get_device_name() if device=="cuda" else device,
          torch=torch.__version__, frames=frames, fit="XY PCA, 5-95 percentiles on each axis"))
    candidates = {}
    for i,frame in enumerate(frames,1):
        uid = frame["id"]
        folder = DATA/dataset/uid
        for name, digest in frame["sha256"].items():
            verify(folder/name, digest)
        query = prompts[uid]
        if query["labels"]:
            rgb = Image.open(folder/"rgb.jpg").convert("RGB")
            candidates[uid] = detect(rgb, model, processor, threshold, uid, query["labels"], query["text"])
        else:
            candidates[uid] = []  # Keep empty frames in the evaluation.
        if i%10==0:
            print("DINO", i, flush=True)
    write(out/"candidates.json", candidates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--prompt-mode", choices=["A","B"], type=str.upper,
                        help="A: full vocabulary (default), B: joint per-frame GT class list")
    parser.add_argument("--extended",action="store_true")
    parser.add_argument("--all-gt",action="store_true",help="B only: all distinct per-frame 3D class names, no allowlist")
    parser.add_argument("--dataset",choices=["dev100","dev1000"],default="dev100")
    parser.add_argument("--wide",action="store_true",help="Also evaluate SAM with 1-99 percentiles")
    parser.add_argument("--output-name",help="New directory name under outputs/baseline_SAM")
    parser.add_argument("--detect-only",action="store_true")
    parser.add_argument("--from-detections",type=Path)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("threshold must be in (0,1)")
    out = args.from_detections
    if out:
        cached = json.loads((out/"config.json").read_bytes()).get("prompt_mode","A")
        if args.prompt_mode and args.prompt_mode != cached:
            parser.error("Cannot change prompts for cached detections. Omit --from-detections to rerun DINO.")
    else:
        mode = args.prompt_mode or DEFAULT_PROMPT_MODE
        if args.all_gt and (mode!="B" or args.extended):
            parser.error("--all-gt needs --prompt-mode B without --extended")
        prefix = "allGT" if args.all_gt else "extended16" if args.extended else "core10"
        if mode == "B":
            prefix += "_B"
        name=args.output_name or datetime.now().strftime(prefix+"_"+args.dataset+"_%Y%m%d_%H%M%S")
        if Path(name).name!=name or name in ('.','..'):
            parser.error("Invalid output directory name")
        out = ROOT/"outputs/baseline_SAM"/name
        detect_all(out,args.extended,args.threshold,mode,args.dataset,args.all_gt)
    if not args.detect_only:
        from segment import process
        process(out,wide=args.wide)


if __name__=="__main__":
    main()
