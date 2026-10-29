#!/usr/bin/env python3
"""HOST public pinned LFM download into an explicit directory; no CUDA calls."""
import argparse
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pins',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args(); pins=json.loads(a.pins.read_text())
    a.out.mkdir(parents=True,exist_ok=True)
    if not a.verify_only:
        if dt.datetime.now(dt.timezone.utc)>=dt.datetime(2026,10,29,18,tzinfo=dt.timezone.utc):
            raise RuntimeError('cutoff: initiate nothing at/after 18:00Z')
        need=sum(f['bytes'] for f in pins['files'] if not (a.out/f['file']).exists())
        if shutil.disk_usage(a.out).free < need+20*(1<<30):
            raise RuntimeError('download would breach 20 GiB reserve')
        from huggingface_hub import snapshot_download
        snapshot_download(pins['model'],revision=pins['revision'],local_dir=a.out,
                          token=False,allow_patterns=['*.safetensors','*.json','README.md','LICENSE*'],max_workers=4)
    files=[]
    for f in pins['files']:
        path=a.out/f['file']
        if path.stat().st_size!=f['bytes'] or digest(path)!=f['sha256']:
            raise ValueError('weight size/hash mismatch: '+f['file'])
        files.append(f)
    receipt=dict(evidence='HOST',label='UNCLEAN',model=pins['model'],revision=pins['revision'],
                 files=files,completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                 free_bytes=shutil.disk_usage(a.out).free,
                 not_shown='Weights verified only; no GPU fit, logits, quality, throughput, or clean-data claim.')
    (a.out/'SCO139_WEIGHTS_VERIFIED.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
