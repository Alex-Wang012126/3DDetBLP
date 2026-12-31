"""Resumable download. Metadata pinned to the LibreYOLO mirror of DetAny3D."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess, hashlib, time,sys,shutil
ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'pretrained_weights/DetAny3D/detany3d.pth'
SHA="cd5f737ddbf3ceb64f969141672d04c0a3d785ad3b8a72668619a530840cd217"
SIZE=4334195618
HOST="hf-mirror.com" if "--mirror" in sys.argv else "huggingface.co"
URL=f"https://{HOST}/LibreYOLO/LibreDetAny3D/resolve/33170af105ee57db4ec551452f764752a8e6db26/detany3d.pth"
STEP=16*1024**2
def verify(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA:
            raise ValueError("Checkpoint SHA256 mismatch")
def part(i):
    n=min(SIZE-i,STEP)
    dst=DEST.parent/f"{i}.chunk"
    if dst.exists() and dst.stat().st_size==n:
        return dst
    for trial in range(5):
        p=subprocess.run(["curl","-fsSL","--connect-timeout","15","--max-time","110","--range",f"{i}-{i+n-1}","--max-filesize",str(n),URL],stdout=subprocess.PIPE)
        if p.returncode==0 and len(p.stdout)==n:
            dst.write_bytes(p.stdout)
            return dst
        time.sleep(trial+1)
    raise IOError(i)
if __name__=="__main__":
    DEST.parent.mkdir(exist_ok=True,parents=True)
    if DEST.exists():
        verify(DEST)
        sys.exit()
    with ThreadPoolExecutor(8) as pool:
        chunks=[]
        for future in as_completed([pool.submit(part,i) for i in range(0,SIZE,STEP)]):
            chunks.append(future.result())
            if len(chunks)%10==0:print(len(chunks),flush=True)
    tmp=DEST.with_suffix(".partial")
    with tmp.open("wb") as out:
        for f in sorted(chunks,key=lambda p:int(p.stem)):
            with f.open("rb") as src: shutil.copyfileobj(src,out)
    verify(tmp)
    tmp.replace(DEST)
    for f in chunks:f.unlink()
    print("Verified",DEST)
