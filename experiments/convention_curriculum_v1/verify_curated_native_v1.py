#!/usr/bin/env python3
"""Readback verification for existing native Ultra16K curated scorer-input handoff.

Never launches teacher or reads the locked evaluation corpus.
"""
from __future__ import annotations
import argparse,hashlib,json,struct
from pathlib import Path

def sha(blob):return hashlib.sha256(blob).hexdigest()
def check(root:Path):
    manifest=json.loads((root/"ULTRA16K_TRAIN_EXPORT_v1.json").read_text())
    assert manifest["schema"]=="tensor64-ultra16k-curated-native-train-v1"
    assert manifest["student_tokenizer_sha256"]=="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
    assert manifest["eos_token_id"]==0 and manifest["pad_token_id"]==1
    assert manifest["production_training_ready"] is False
    assert manifest["external_eval_disjointness_certified"] is False
    assert manifest["teacher_logits_present"] is False
    for name,digest in manifest["files"].items():
        data=(root/name).read_bytes()
        if sha(data)!=digest["sha256"] or len(data)!=digest["bytes"]:
            raise ValueError("file SHA/size mismatch: "+name)
    ids_raw=(root/"train_ultra.bin").read_bytes()
    masks=(root/"train_ultra.assistant_mask.bin").read_bytes()
    ids=struct.unpack("<"+"H"*(len(ids_raw)//2),ids_raw)
    spans=[json.loads(x) for x in (root/"train_ultra.doc_spans.jsonl").read_text().splitlines()]
    handoff=[json.loads(x) for x in (root/"TEACHER_SCORING_INPUTS_v1.jsonl").read_text().splitlines()]
    assert len(ids)==len(masks)==manifest["total_native_positions"]
    assert len(spans)==len(handoff)==manifest["records"]
    assert sum(masks)==manifest["assistant_target_positions"]
    assert set(masks)<={0,1} and 1 not in ids
    assert all(x<16384 for x in ids)
    assert len({r["record_id"] for r in handoff})==len(handoff)
    assert len({r["lineage_sha256"] for r in handoff})==len(handoff)
    cursor=0
    for span,row in zip(spans,handoff):
        start,end=span["start"],span["end"]
        assert start==cursor and 0<end-start<=256 and end<=len(ids)
        segment=ids[start:end]
        flags=masks[start:end]
        assert sha(struct.pack("<"+"H"*len(segment),*segment))==span["sha256"]
        assert sha(flags)==span["mask_sha256"]==row["mask_sha256"]
        assert segment[-1]==0 and flags[-1]==1
        assert sum(flags)==span["assistant_target_tokens"]==row["assistant_target_positions"]
        assert span["record_id"]==row["record_id"]
        assert row["accepted_for_teacher_scoring"] is True
        assert row["accepted_for_training"] is False
        assert row["student_tokenizer_sha256"]==manifest["student_tokenizer_sha256"]
        assert all(m["role"] in ("user","assistant") for m in row["student_visible_messages"])
        assert not any(m["role"]=="system" for m in row["student_visible_messages"])
        assert row["lineage_sha256"]==sha(json.dumps(
            {k:v for k,v in row.items() if k!="lineage_sha256"},
            sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode())
        for role in span["role_segments"]:
            assert (set(flags[role["start"]:role["content_start"]])<={0})
            expected=1 if role["role"]=="assistant" else 0
            assert set(flags[role["content_start"]:role["end"]])=={expected}
        cursor=end
    assert cursor==len(ids)
    return {"schema":"t64-curated-readback-check-v1","records":len(spans),
        "total_native_positions":len(ids),"assistant_target_positions":sum(masks),
        "eos_targets":len(spans),"all_file_shas_verified":True,
        "contiguous_document_spans_verified":True,"assistant_only_mask_verified":True,
        "no_pad_and_eos_verified":True,"teacher_logits_present":False,
        "global_eval_certified":False,
        "manifest_sha256":sha((root/"ULTRA16K_TRAIN_EXPORT_v1.json").read_bytes())}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--receipt",type=Path)
    a=p.parse_args()
    receipt=check(a.root)
    if a.receipt:
        with a.receipt.open("x") as f:f.write(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print(json.dumps(receipt,sort_keys=True))
if __name__=="__main__":main()
