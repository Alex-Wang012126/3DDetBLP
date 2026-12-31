"""P0 (A) fixed vocabulary or P1 (B) per-frame positive class names."""
from prepare import select

DEFAULT_PROMPT_MODE = "A"


def caption(names):
    return ". ".join(x.replace("_", " ") for x in names) + "." if names else ""


def frame_prompts(frames, vocabulary, mode, annotations=select):
    if mode not in ("A", "B"):
        raise ValueError("Unknown prompt mode")
    if mode == "A" and vocabulary is None:
        raise ValueError("A requires a fixed vocabulary")
    present = {}
    if mode == "B":
        # Retain no counts, object order, box coordinates or other instance data.
        for i, row in annotations():
            objects = row["groundtruth3DBB"]
            if isinstance(objects, dict):
                objects = [objects]
            present[f"{i:06d}"] = (row["sequenceName"], {o["classname"] for o in objects})
    result = {}
    for f in frames:
        uid = f["id"]
        names = list(vocabulary or [])
        if mode == "B":
            sequence, classes = present[uid]
            if sequence != f["sequence"]:
                raise ValueError("Annotation mismatch: " + uid)
            # An unrestricted B query depends only on this frame's distinct class names.
            names = sorted(classes) if vocabulary is None else [x for x in names if x in classes]
        result[uid] = dict(labels=names, text=caption(names))
    return result
