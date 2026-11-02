"""Independent read-only audit of private WRX-target corpus panel receipts.

Uses no ML dependencies, exposes only aggregate fields and SHA digests.
"""
from pathlib import Path
from collections import Counter
import hashlib
import json

ROOT=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/lineage_ascii_v2")
EXPECTED_MANIFEST_SHA="b79f04891ceff6cb2f7ba589a06ae9705bde67eaa740b8d47f03dd16b75fd831"
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1<<20),b""):
            h.update(data)
    return h.hexdigest()
if sha(ROOT/"PANEL_MANIFEST_V2.json")!=EXPECTED_MANIFEST_SHA:
    raise RuntimeError("Panel manifest source identity changed")
meta=json.loads((ROOT/"PANEL_MANIFEST_V2.json").read_text(encoding="utf8"))
docs={}
groups={}
for role,expect in meta["panels"].items():
    path=ROOT/(role+".jsonl")
    if sha(path)!=expect["sha256"]:
        raise ValueError("Source panel hash mismatch: "+role)
    rows=[json.loads(l) for l in path.read_text(encoding="utf8").splitlines() if l.strip()]
    if len(rows)!=expect["documents"]:
        raise ValueError("Panel count drift")
    if any(x.get("diagnostic_split")!=role or x.get("source_role")!="research_only_tokenizer"
           or not isinstance(x.get("text"),str) or not x["text"].isascii()
           or not (512<=len(x["text"])<=1024) for x in rows):
        raise ValueError("Role/ASCII/length policy breach")
    if sum(len(x["text"]) for x in rows)!=expect["ascii_bytes"]:
        raise ValueError("Text byte count changed")
    docs[role]={hashlib.sha256(x["text"].encode("ascii")).hexdigest() for x in rows}
    groups[role]={x["source_group_hash"] for x in rows}
    if len(docs[role])!=len(rows):
        raise ValueError("Duplicate text *within* role")
for a in docs:
    for b in docs:
        if a>=b:continue
        if docs[a]&docs[b]:raise ValueError("Cross-role duplicated text")
        if groups[a]&groups[b]:raise ValueError("Cross-role source group leakage")
print("PANELS_AUDIT_OK",json.dumps({
    "manifest_sha256":EXPECTED_MANIFEST_SHA,
    "source_group_disjoint":True,
    "exact_text_duplicate_count":0,
    "source_rights_flag":meta["source_rights_flag"],
    "counts":{role:{"docs":len(v),"groups":len(groups[role])} for role,v in docs.items()},
    "candidate_student_training_approved":False},sort_keys=True))
