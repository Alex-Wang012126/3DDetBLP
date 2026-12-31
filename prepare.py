"""Fetch the 100-frame development set without downloading the full SUNRGBD archive."""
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


def select(dataset="dev100"):
    meta, split = metadata()
    train = {"SUNRGBD/" + str(s).split("SUNRGBD/")[-1].rstrip("/") for s in split["alltrain"]}
    pool = [(i, r) for i, r in enumerate(meta, 1) if r["sequenceName"] in train and r["valid"]]
    if len(pool) < 5000:
        raise ValueError(f"Unexpected train split: {len(pool)}")
    chosen = [pool[int((i+0.5)*len(pool)/100)] for i in range(100)]
    if len({r["sequenceName"] for _, r in chosen}) != 100:
        raise ValueError("Duplicate sequence")
    if dataset == "dev1000":
        import random
        test = {"SUNRGBD/" + str(s).split("SUNRGBD/")[-1].rstrip("/") for s in split["alltest"]}
        if len(pool) != 5285 or len(test) != 5050 or train & test:
            raise ValueError("Invalid SUN RGB-D split")
        old = {i for i, _ in chosen}
        extra = random.Random(20261228).sample([a for a in pool if a[0] not in old], 900)
        chosen = sorted(chosen + extra, key=lambda a: a[0])
        sequences = {r["sequenceName"] for _, r in chosen}
        if len(sequences) != 1000 or not sequences <= train or sequences & test:
            raise ValueError("Expected 1000 distinct training sequences")
    elif dataset != "dev100":
        raise ValueError(dataset)
    return chosen



def main():
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    chosen = select()
    old = {f['id'] for f in json.loads((DATA/'dev20.json').read_bytes())} if (DATA/'dev20.json').exists() else set()
    assert old.issubset({f"{i:06d}" for i,_ in chosen})
    archive = Ranges("SUNRGBD.zip", 6885481608, 66500000, "dataset.tail")
    with zipfile.ZipFile(archive) as z:
        def get_frame(item):
            i,r = item
            uid = f"{i:06d}"
            folder = DATA / "dev100" / uid
            folder.mkdir(parents=True, exist_ok=True)
            seq = r["sequenceName"]
            members = {"rgb.jpg": seq+"/image/"+r["rgbname"], "depth.png": seq+"/depth/"+r["depthname"]}
            info = [z.getinfo(name) for name in members.values()]
            missing = {}
            for f,entry in zip(members,info):
                dst = folder/f
                src = DATA/'dev20'/uid/f
                if not dst.exists() and src.exists():
                    shutil.copyfile(src, dst)
                if not dst.exists() or zlib.crc32(dst.read_bytes()) != entry.CRC:
                    missing[f] = entry
            if missing:
                start = min(x.header_offset for x in info)
                end = min(archive.length, max(x.header_offset+x.compress_size+1024 for x in info))
                import struct
                chunk = fetch(archive.url, start, end-start) if end-start < 3000000 else None
                for f,entry in missing.items():
                    k = entry.header_offset-start
                    part = chunk[k:] if chunk else fetch(archive.url,entry.header_offset,entry.compress_size+1024)
                    assert part[:4] == b"PK\x03\x04"
                    offset = 30+sum(struct.unpack_from("<HH",part,26))
                    data = part[offset:offset+entry.compress_size]
                    if entry.compress_type == zipfile.ZIP_DEFLATED:
                        data = zlib.decompress(data, -15)
                    if len(data)!=entry.file_size or zlib.crc32(data)!=entry.CRC:
                        raise IOError("Bad archive member: "+entry.filename)
                    (folder/f).write_bytes(data)
            hashes = {f:hashlib.sha256((folder/f).read_bytes()).hexdigest() for f in members}
            print(uid, flush=True)
            return dict(id=uid,sequence=seq,sensor=r["sensorType"],files=members,
                        sha256=hashes,K=r["K"].tolist(),Rtilt=r["Rtilt"].tolist())
        with ThreadPoolExecutor(6) as pool:
            manifest = list(pool.map(get_frame, chosen))
    (DATA / "dev100.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
