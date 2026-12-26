"""Fetch the 20-frame development set without downloading the full SUNRGBD archive."""
from pathlib import Path
import hashlib
import json
import subprocess
import zlib
import zipfile

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets" / "SUN_RGBD"
BASE = "https://rgbd.cs.princeton.edu/data/"
CACHE = DATA / ".cache"


def fetch(url, start, size):
    data = subprocess.check_output([
        "curl", "-fsSL", "--retry", "3", "--max-time", "180",
        "--range", f"{start}-{start+size-1}", "--max-filesize", str(size), url
    ])
    if len(data) != size:
        raise IOError(f"Short range from {url}")
    return data


class Ranges:
    """Seekable file backed by a cache of byte ranges from a fixed ZIP revision."""
    def __init__(self, name, length, tail, index):
        self.url = BASE + name
        self.length = length
        self.pos = 0
        self.parts = {}
        CACHE.mkdir(exist_ok=True)
        file = CACHE / index
        if not file.exists():
            file.write_bytes(fetch(self.url, length-tail, tail))
        self.parts[length-tail] = file.read_bytes()

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.length][whence] + offset
        return self.pos

    def read(self, n=-1):
        start = self.pos
        end = self.length if n < 0 else min(self.length, start+n)
        self.pos = end
        for base, chunk in self.parts.items():
            if base <= start and end <= base + len(chunk):
                return chunk[start-base:end-base]
        return fetch(self.url, start, end-start)


def metadata():
    DATA.mkdir(exist_ok=True, parents=True)
    path = DATA / "SUNRGBDMeta3DBB_v2.mat"
    if not path.exists():
        path.write_bytes(fetch(BASE+path.name, 0, 9873056))
    split = DATA / "allsplit.mat"
    if not split.exists():
        tool = Ranges("SUNRGBDtoolbox.zip", 570324301, 1000000, "toolbox.tail")
        head = CACHE / "toolbox.head"
        tool.parts[0] = head.read_bytes() if head.exists() else fetch(tool.url, 0, 266000)
        with zipfile.ZipFile(tool) as z:
            split.write_bytes(z.read("SUNRGBDtoolbox/traintestSUNRGBD/allsplit.mat"))
    for source, expected in (
        (path, "0f8c97ab95630d2461212ffc9589facb8cf3444cafab4c6d93d97541b347e36b"),
        (split, "b99846d7833728f40a02d73e0724f5bdc5a3de89573ec7ba882c9e9e7e206ee4"),
    ):
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected metadata version: {source}")
    return loadmat(path, simplify_cells=True)["SUNRGBDMeta"], loadmat(split, simplify_cells=True)


def select():
    meta, split = metadata()
    train = {"SUNRGBD/" + str(s).split("SUNRGBD/")[-1].rstrip("/") for s in split["alltrain"]}
    pool = [(i, r) for i, r in enumerate(meta, 1) if r["sequenceName"] in train and r["valid"]]
    if len(pool) < 5000:
        raise ValueError(f"Unexpected train split: {len(pool)}")
    chosen = [pool[int((i+0.5)*len(pool)/20)] for i in range(20)]
    if len({r["sequenceName"] for _, r in chosen}) != 20:
        raise ValueError("Duplicate sequence")
    return chosen


def main():
    chosen = select()
    archive = Ranges("SUNRGBD.zip", 6885481608, 66500000, "dataset.tail")
    manifest = []
    with zipfile.ZipFile(archive) as z:
        for i, r in chosen:
            uid = f"{i:06d}"
            folder = DATA / "dev20" / uid
            folder.mkdir(parents=True, exist_ok=True)
            seq = r["sequenceName"]
            members = {"rgb.jpg": seq+"/image/"+r["rgbname"], "depth.png": seq+"/depth/"+r["depthname"]}
            info = [z.getinfo(name) for name in members.values()]
            start = min(x.header_offset for x in info)
            end = max(x.header_offset+x.compress_size+1024 for x in info)
            if not all((folder / f).exists() for f in members) and end-start < 3000000:
                archive.parts[start] = fetch(archive.url, start, end-start)
            hashes = {}
            for target, name in members.items():
                dst = folder / target
                if not dst.exists() or zlib.crc32(dst.read_bytes()) != z.getinfo(name).CRC:
                    dst.write_bytes(z.read(name))
                hashes[target] = hashlib.sha256(dst.read_bytes()).hexdigest()
            manifest.append(dict(id=uid, sequence=seq, sensor=r["sensorType"], files=members,
                                 sha256=hashes, K=r["K"].tolist(), Rtilt=r["Rtilt"].tolist()))
            print(uid, seq, flush=True)
    (DATA / "dev20.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
