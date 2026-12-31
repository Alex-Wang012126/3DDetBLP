"""Verify the official ZIP and materialize only the selected training inputs."""
import argparse
import hashlib
import json
import zipfile
from prepare import DATA, select

ARCHIVE = DATA / 'SUNRGBD.zip'
SIZE = 6885481608

def verify():
    if ARCHIVE.stat().st_size != SIZE:
        raise ValueError("SUNRGBD.zip is incomplete")
    tail = (DATA/'.cache/dataset.tail')
    if tail.exists():
        with ARCHIVE.open('rb') as f:
            f.seek(-tail.stat().st_size,2)
            if f.read()!=tail.read_bytes():
                raise ValueError('Different ZIP index')
    with zipfile.ZipFile(ARCHIVE) as z:
        files = [i for i in z.infolist() if not i.is_dir()]
        if len(files)!=285925 or sum(i.file_size for i in files)!=7174366246:
            raise ValueError("Unexpected ZIP directory")
        bad = z.testzip()
        if bad is not None:
            raise ValueError("Failed ZIP CRC: "+bad)
    with ARCHIVE.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    print('CRC OK for',len(files),'files. SHA256',digest)
    (DATA/'SUNRGBD.zip.sha256').write_text(digest+"  SUNRGBD.zip\n",encoding="ascii")

def prepare():
    rows=select('dev1000')
    old={f['id']: f for f in json.loads((DATA/'dev100.json').read_bytes())}
    manifest=[]
    with zipfile.ZipFile(ARCHIVE) as archive:
        for i,r in rows:
            uid=f"{i:06d}"
            d=DATA/'dev1000'/uid
            d.mkdir(exist_ok=True,parents=True)
            seq=r['sequenceName']
            files={'rgb.jpg':seq+'/image/'+r['rgbname'],'depth.png':seq+'/depth/'+r['depthname']}
            hashes={}
            for name,member in files.items():
                raw=archive.read(member)
                hashes[name]=hashlib.sha256(raw).hexdigest()
                dst=d/name
                if not dst.exists() or dst.read_bytes()!=raw:
                    dst.write_bytes(raw)
            frame=dict(id=uid,sequence=seq,sensor=r['sensorType'],files=files,sha256=hashes,
                       K=r['K'].tolist(),Rtilt=r['Rtilt'].tolist())
            if uid in old and frame!=old[uid]:
                raise ValueError("Input changed: "+uid)
            manifest.append(frame)
    if len(old)!=100 or not old.keys() <= {f['id'] for f in manifest}:
        raise ValueError("Original 100 frames missing")
    (DATA/'dev1000.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('1000 train, 0 test, includes all 100 original frames')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    args=parser.parse_args()
    if not args.prepare_only: verify()
    if not args.verify_only: prepare()
