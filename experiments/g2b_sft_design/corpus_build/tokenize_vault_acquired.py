#!/usr/bin/env python3
"""Resume tokenization of all currently acquired Vault candidate parquet files."""
import argparse
import hashlib
import json
from pathlib import Path

from tokenize_parquet import MANIFEST_SCHEMA_VERSION, TOKENIZER_ID8, load_tokenizer, tokenize_file

SOURCES=('fineweb_edu_dedup','dclm_edu','cosmopedia_v2')
def sha256(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--acquisition-root',type=Path,default=Path('/Volumes/Vault/Tensor64/acquisition_20261115'));p.add_argument('--output-root',type=Path,required=True);p.add_argument('--batch-size',type=int,default=2048);a=p.parse_args()
 tok=load_tokenizer();outbase=a.output_root
 for source in SOURCES:
  root=a.acquisition_root/source
  for src in sorted(root.rglob('*.parquet')):
   rel=src.relative_to(root);dst=outbase/source/(str(rel)+'.jsonl');dst.parent.mkdir(parents=True,exist_ok=True);mark=dst.with_suffix(dst.suffix+'.done.json')
   digest=sha256(src)
   if mark.exists() and dst.exists():
    state=json.loads(mark.read_text())
    if (state.get('input_sha256')==digest and state.get('output_sha256')==sha256(dst)
        and state.get('manifest_schema_version')==MANIFEST_SCHEMA_VERSION
        and state.get('tokenizer_ids')==[TOKENIZER_ID8]):continue
   result=tokenize_file(source,src,dst,tok,a.batch_size)
   state={'path':str(rel),'input_sha256':digest,'output_sha256':sha256(dst),**result}
   tmp=mark.with_suffix(mark.suffix+'.tmp');tmp.write_text(json.dumps(state,sort_keys=True)+'\n');tmp.replace(mark)
   print(json.dumps(result),flush=True)
if __name__=='__main__':main()
