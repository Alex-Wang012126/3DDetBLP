"""Download fixed, checksummed SAM ViT-B artifacts."""
from pathlib import Path
import argparse, hashlib, subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[2]/"pretrained_weights/sam-vit-base"
REV="70c1a07f894ebb5b307fd9eaaee97b9dfc16068f"
FILES={
 "config.json":(6566,"5ebd0d8643b486f3a716bf17c2a15531eb818b2b96ff0c6c5dcc88fa015161af"),
 "preprocessor_config.json":(466,"225545a743c654e3c495ec6f545a0eaba57c8ba3fbbd8483b3cb1c0fc58db517"),
 "model.safetensors":(374979480,"892c410e496344e527255ccdcb2cb7244a609acb5389c7c4fdba1288f861c579")
}
def valid(path,digest):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()==digest

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mirror",action="store_true")
    host="hf-mirror.com" if parser.parse_args().mirror else "huggingface.co"
    ROOT.mkdir(exist_ok=True,parents=True)
    step=8*1024*1024
    for name,(size,digest) in FILES.items():
        path=ROOT/name
        if valid(path,digest):
            continue
        url=f"https://{host}/facebook/sam-vit-base/resolve/{REV}/{name}"
        def part(start):
            n=min(step,size-start)
            data=subprocess.check_output(["curl","-fsSL","--max-time","120","--retry","3",
              "--max-filesize",str(n),"--range",f"{start}-{start+n-1}",url])
            if len(data)!=n:
                raise IOError(f"Bad length at {start}")
            return data
        temp=path.with_suffix(".download")
        with ThreadPoolExecutor(6) as pool, temp.open("wb") as f:
            for chunk in pool.map(part,range(0,size,step)):
                f.write(chunk)
                print(name,f.tell(),flush=True)
        if not valid(temp,digest):
            raise IOError("Checksum mismatch")
        if valid(path,digest):
            temp.unlink()
        else:
            temp.replace(path)

if __name__=="__main__":
    main()
