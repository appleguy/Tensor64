#!/usr/bin/env python3
"""SHA-pinned Markdown references to document-disjoint, private JSONL.
Reads compressed archives without extracting files or running repository code.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import unicodedata
from .acquire_quality_sources_v3 import sha256_file as sha256

SOURCES={
 "rust_reference":{
  "archive":"rust_reference_5baa209f.tar.gz",
  "sha256":"8a09d9b9feb58bd44da7138721a6addee607e9503417d167d2fa4d4a92606702",
  "revision":"5baa209fc1998b8425be2ea1e8a57b613fed52d2",
  "repository":"rust-lang/reference","license":"Apache-2.0","family":"technical",
  "temporal_class":"modern_reference"},
 "gbdev_pandocs":{
  "archive":"gbdev_pandocs_0191af06.tar.gz",
  "sha256":"b92a3c8c6ad7557d75652cceb66b1f1e7a36a12cbc9f0b893976222afede8799",
  "revision":"0191af06ac49661587dcde3d57a241a626b8df75",
  "repository":"gbdev/pandocs","license":"CC0-1.0","family":"retro",
  "temporal_class":"era_topic_modern_editorial"}}
EXCLUDE={"404.md","SUMMARY.md","About.md","Authors.md","README.md"}
def extract(raw_root:Path,out:Path):
 if out.exists():raise FileExistsError(out)
 out.mkdir(parents=True,mode=0o700,exist_ok=False)
 generated=[]
 for name,src in SOURCES.items():
  archive=raw_root/src["archive"]
  if sha256(archive)!=src["sha256"]:raise ValueError("archive SHA mismatch")
  accepted=0
  output=out/(name+".jsonl")
  with tarfile.open(archive,"r:gz") as tar,output.open("x",encoding="utf-8") as f:
   for member in tar:
    if not member.isfile() or member.size>400000:continue
    rel=Path(*Path(member.name).parts[1:])
    if rel.suffix.lower()!=".md" or rel.name in EXCLUDE or "src" not in rel.parts:
     continue
    if name=="rust_reference" and rel.parts[0]!="src":continue
    stream=tar.extractfile(member)
    if stream is None:continue
    txt=unicodedata.normalize("NFC",stream.read().decode("utf-8","replace")).strip()
    if len(txt)<350:continue
    # All repository-relative source references remain in the private manifest.
    origin=f"https://github.com/{src['repository']}/blob/{src['revision']}/{rel.as_posix()}"
    group=src["repository"]+":"+rel.parts[1].lower()
    obj={"id":name+":"+hashlib.sha256(rel.as_posix().encode()).hexdigest()[:24],
     "text":txt,"source_group":group,"source_id":name,"source_revision":src["revision"],
     "origin_url":origin,"source_license":src["license"],"temporal_class":src["temporal_class"],
     "rights_status":"private_research_only_release_unreviewed",
     "provenance":{"relative_path":rel.as_posix(),"archive_sha256":src["sha256"]}}
    f.write(json.dumps(obj,ensure_ascii=False)+"\n");accepted+=1
  if not accepted:raise ValueError("no useful technical documents")
  generated.append({"name":name,"family":src["family"],"path":str(output),
   "sha256":sha256(output),"bytes":output.stat().st_size,
   "documents":accepted,"upstream_archive_sha256":src["sha256"],
   "source_revision":src["revision"],"source_license":src["license"]})
  print("EXTRACTED",name,accepted,"docs",output.stat().st_size,"bytes",flush=True)
 receipt={"schema":"t64-technical-reference-extraction-v1",
 "source_files":generated,"source_archives_are_immutable":True,
 "private_research_only":True}
 (out/"technical_inventory_v1.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
 return receipt
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--raw-root",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True)
 a=p.parse_args()
 extract(a.raw_root,a.out)
if __name__=="__main__":
 if __package__ is None or __package__=="":
  import sys
  sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
  from experiments.t64_quality.extract_open_technical_references_v1 import main as _main
  _main()
 else:main()
