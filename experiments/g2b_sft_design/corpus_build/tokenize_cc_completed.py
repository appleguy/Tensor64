#!/usr/bin/env python3
"""Tokenize checksum-verified local Common Corpus shards; safe to resume."""
import argparse
import hashlib
import json
from pathlib import Path

from tokenize_parquet import MANIFEST_SCHEMA_VERSION, TOKENIZER_ID8, load_tokenizer, tokenize_file


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--max-files',type=int);p.add_argument('--batch-size',type=int,default=2048);a=p.parse_args()
    manifest=json.loads(a.manifest.read_text());files=[x for x in manifest['files'] if x.get('name')=='common_corpus']
    outroot=a.output_root/'common_corpus';outroot.mkdir(parents=True,exist_ok=True)
    tok=load_tokenizer(); completed=0
    for rec in files:
        src=a.data_root/rec['path']; dst=outroot/(rec['path']+'.jsonl'); marker=dst.with_suffix(dst.suffix+'.done.json')
        if not src.exists() or src.with_suffix(src.suffix+'.aria2').exists(): continue
        if marker.exists() and dst.exists():
            state=json.loads(marker.read_text())
            if (state.get('input_sha256')==rec['sha256']
                    and state.get('output_sha256')==sha256(dst)
                    and state.get('manifest_schema_version')==MANIFEST_SCHEMA_VERSION
                    and state.get('tokenizer_ids')==[TOKENIZER_ID8]):
                continue
        if src.stat().st_size!=int(rec['size']): raise ValueError(f'size mismatch: {src}')
        actual=sha256(src)
        if actual!=rec['sha256']: raise ValueError(f'checksum mismatch: {src}')
        result=tokenize_file('common_corpus',src,dst,tok,a.batch_size)
        state={'path':rec['path'],'input_sha256':actual,'output_sha256':sha256(dst),**result}
        tmp=marker.with_suffix(marker.suffix+'.tmp');tmp.write_text(json.dumps(state,sort_keys=True)+'\n');tmp.replace(marker)
        completed+=1;print(json.dumps({'processed':completed,**result}),flush=True)
        if a.max_files and completed>=a.max_files: break
if __name__=='__main__': main()
