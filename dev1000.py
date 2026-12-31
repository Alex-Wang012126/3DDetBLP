"""Run/continue the unrestricted B experiment on the frozen training sample."""
from pathlib import Path
import subprocess
import sys
import os
import time
import json
import argparse
from datetime import datetime
from prepare import ROOT, DATA
from prepare1000 import ARCHIVE,SIZE

BASE=ROOT/'code/baseline_SAM'
DET=ROOT/'code/DetAny3D'
PY=[sys.executable,'-B','-u']
ENV=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUTF8='1',HF_HUB_OFFLINE='1')

def launch(log,cmd):
    print(datetime.now().isoformat(timespec='seconds'),log.name,flush=True)
    with log.open('a',encoding='utf8') as f:
        return subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=ENV)

def finish(proc,log):
    if proc.wait()!=0:
        print(log.read_text(encoding='utf8',errors='replace')[-1500:],flush=True)
        raise RuntimeError(str(log))

def execute(log,cmd):
    finish(launch(log,cmd),log)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--wait-download',action='store_true')
    p.add_argument('--resume',help='Name of this experiment directory, same code and inputs only')
    a=p.parse_args()
    job=a.resume or datetime.now().strftime('allGT_B_dev1000_%Y%m%d_%H%M%S')
    if not job.startswith('allGT_B_dev1000_') or Path(job).name!=job:
        raise ValueError(job)
    out=ROOT/'outputs/baseline_SAM'/job
    other=ROOT/'outputs/DetAny3D'/job/'allGT'
    logs=ROOT/'outputs/baseline_SAM'/(job+'.logs')
    logs.mkdir(exist_ok=True)
    print('Run:',job,flush=True)
    if a.wait_download:
        stale=time.monotonic()
        size=-1
        while True:
            n=ARCHIVE.stat().st_size
            if n>=SIZE:break
            if n!=size:stale=time.monotonic()
            if time.monotonic()-stale>900:raise TimeoutError('ZIP download stalled')
            size=n
            time.sleep(4)
    if ARCHIVE.stat().st_size!=SIZE:raise ValueError('Incomplete SUNRGBD.zip')
    if not a.resume or not (DATA/'SUNRGBD.zip.sha256').exists() or not (DATA/'dev1000.json').exists():
        execute(logs/'01_data.txt',PY+[BASE/'prepare1000.py'])
    if not (out/'candidates.json').exists():
        if out.exists():raise ValueError('Start a new job for incomplete DINO output')
        execute(logs/'02_dino.txt',PY+[BASE/'run.py','--dataset','dev1000','--prompt-mode','B','--all-gt',
                                    '--detect-only','--output-name',job])
    cfg=json.loads((out/'config.json').read_bytes())
    if not cfg['all_gt'] or cfg['prompt_mode']!='B' or cfg['dataset']!='dev1000':raise ValueError(job)
    baseline=None
    if not (out/'A1_wide/summary.csv').exists():
        baseline=launch(logs/'03_sam.txt',PY+[BASE/'run.py','--from-detections',out,'--wide'])
        while not (out/'sam.json').exists() and baseline.poll() is None:time.sleep(2)
        if baseline.poll() is not None:finish(baseline,logs/'03_sam.txt')
    # Once SAM finishes, the remaining PCA and AP work uses CPU only.
    if not (other/'predictions.json').exists():
        execute(logs/'04_det.txt',PY+[DET/'run.py','--source',job,'--out',job])
    if baseline:finish(baseline,logs/'03_sam.txt')
    execute(logs/'05_score.txt',PY+[DET/'report.py',other])
    execute(logs/'06_viewer.txt',PY+[BASE/'inspect_lazy.py',out,'--det',other])
    execute(logs/'07_check.txt',['node',BASE/'verify_viewer.cjs',out])
    execute(logs/'08_summary.txt',PY+[BASE/'summarize1000.py',out,other])
    print('Complete',out,flush=True)

if __name__=='__main__':
    main()
