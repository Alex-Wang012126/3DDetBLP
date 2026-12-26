"""Group A: Grounding DINO on RGB, followed by measured-depth geometry."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

from prepare import DATA, ROOT

MODEL = ROOT / "pretrained_weights/grounding-dino-tiny"
SHA = "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"
LABELS = ["bed", "table", "sofa", "chair", "toilet", "desk", "dresser", "night_stand",
          "bookshelf", "bathtub"]
PROMPT = ". ".join(x.replace("_", " ") for x in LABELS) + "."


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {path}")


@torch.inference_mode()
def detect(image, model, processor, threshold, frame_id):
    inputs = processor(images=image, text=PROMPT, return_tensors="pt").to(model.device)
    output = model(**inputs)
    # Keep one class per query. Ignore punctuation and special tokens.
    ids = inputs.input_ids[0].tolist()
    dot = processor.tokenizer.convert_tokens_to_ids(".")
    boundaries = [0] + [j for j, token in enumerate(ids) if token == dot]
    if len(boundaries) != len(LABELS)+1:
        raise ValueError("Unexpected tokenizer boundaries")
    probs = output.logits[0].sigmoid()
    per_class = torch.stack([probs[:, a+1:b].amax(1)
                             for a, b in zip(boundaries, boundaries[1:])], dim=1)
    scores, labels = per_class.max(1)
    cx, cy, w, h = output.pred_boxes[0].unbind(-1)
    boxes = torch.stack([cx-w/2, cy-h/2, cx+w/2, cy+h/2], -1).clamp(0, 1)
    boxes *= boxes.new_tensor([image.width, image.height]*2)
    keep = torch.where(scores >= threshold)[0]
    rows = [dict(id=f"{frame_id}:{q}", label=LABELS[cls], score=score, xyxy=box)
            for q, cls, score, box in zip(keep.tolist(), labels[keep].tolist(),
                                         scores[keep].tolist(), boxes[keep].tolist())]
    return sorted(rows, key=lambda x: -x["score"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("threshold must be in (0,1)")
    frames = json.loads((DATA / "dev20.json").read_bytes())
    if len({f["id"] for f in frames}) != 20 or len(frames) != 20:
        raise ValueError("Expected 20 distinct frames")
    verify(MODEL/"model.safetensors", SHA)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, use_fast=False)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True, disable_custom_kernels=True
    ).to(device).eval()
    out = ROOT/"outputs/baseline"/datetime.now().strftime("A_dev20_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    print(out, flush=True)
    write(out/"config.json", dict(group="A", labels=LABELS, prompt=PROMPT, threshold=args.threshold,
          model=MODEL.name, revision=json.loads((MODEL/"info.json").read_bytes())["sha"],
          weight_sha256=SHA, device=torch.cuda.get_device_name() if device=="cuda" else device,
          torch=torch.__version__, frames=frames, fit="XY PCA, 5-95 percentiles on each axis"))
    candidates = {}
    for frame in frames:
        uid = frame["id"]
        folder = DATA/"dev20"/uid
        for name, digest in frame["sha256"].items():
            verify(folder/name, digest)
        rgb = Image.open(folder/"rgb.jpg").convert("RGB")
        candidates[uid] = detect(rgb, model, processor, args.threshold, uid)
        print(uid, len(candidates[uid]), flush=True)
    write(out/"candidates.json", candidates)
    from evaluate import process
    process(out)


if __name__ == "__main__":
    main()
