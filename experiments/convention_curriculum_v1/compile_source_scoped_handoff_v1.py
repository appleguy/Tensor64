#!/usr/bin/env python3
"""SCO-309: scoped 16K TRAIN/INNER_DEV corpus, assistant masks and audit receipts.

Runs after build_source_reviewed_panel_v1.py. Input sources were verified by
the primary-source authoring program. This compiler does NOT certify global
heldout disjointness nor authorize production training. The val filename is an
INNER_DEV diagnostic, never locked confirmation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import struct
import unicodedata

from tokenizers import Tokenizer
from prepare_short_reasoning_arms_v1 import TOKENIZER_SHA
from compile_short_reasoning_reference_v1 import serial_segments

SCHEMA="t64-sco309-source-scoped-16k-handoff-v1"
SPLIT_FILES={"train":"train_ultra","inner_dev":"val_ultra"}
PRIOR_TRAIN_MACRO_KNOWN={"space_astronomy": "previous starter Moon phases source is TRAIN"}
ALL_TERMS=("source_group","macro_family","fact_cluster","source_snapshot_sha256")


def sha(data:bytes):
    return hashlib.sha256(data).hexdigest()


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines() if x.strip()]


def nfkc_words(s):
    import re
    return re.findall(r"[a-z0-9]+",unicodedata.normalize("NFKC",s).casefold())


def audit_pairwise(train,dev,legacy):
    # Only *visible enumerated* older records, not hidden locked role files.
    train_groups={x["source_group"] for x in train}
    dev_groups={x["source_group"] for x in dev}
    train_macros={x["macro_family"] for x in train}
    dev_macros={x["macro_family"] for x in dev}
    if train_groups & dev_groups or train_macros & dev_macros:
        raise ValueError("source or macro family crosses train and inner_dev")
    def spans(data):
        for x in data:
            context="\n".join(m["content"] for m in x["messages"])
            yield x["id"],tuple(nfkc_words(context)),x
    a=list(spans(train));b=list(spans(dev))
    hits=[]
    for x,w,_ in a:
        sx=set(tuple(w[i:i+6]) for i in range(max(0,len(w)-5)))
        for y,v,_ in b:
            sy=set(tuple(v[i:i+6]) for i in range(max(0,len(v)-5)))
            common=sx & sy
            if common:
                hits.append({"train_id":x,"dev_id":y,
                             "sixgram_count":len(common),
                             "sample_sixgram":" ".join(sorted(common)[0])})
    if hits:
        raise ValueError("train/inner_dev question-answer lexical overlap: "+str(hits[:3]))
    legacy_exact=set()
    for x in legacy:
        for m in x.get("messages",[]):
            legacy_exact.add(" ".join(nfkc_words(m["content"])))
    repeated=[x["id"] for x in train+dev for m in x["messages"]
              if " ".join(nfkc_words(m["content"])) in legacy_exact]
    if repeated:
        raise ValueError("exact legacy source answer/question collision: "+str(repeated))
    return {
        "train_source_groups":sorted(train_groups),
        "inner_dev_source_groups":sorted(dev_groups),
        "macro_train":sorted(train_macros),
        "macro_inner_dev":sorted(dev_macros),
        "within_panel_source_and_macro_disjoint":True,
        "within_panel_cross_split_6gram_hits":0,
        "legacy_exact_message_hits":0,
        "prior_starter_macro_overlap":{k:v for k,v in PRIOR_TRAIN_MACRO_KNOWN.items()
                                        if k in dev_macros},
        "historical_global_corpus_scanned":False,
        "locked_eval_role_content_read":False,
        "selection_confirmation_global_certification":False
    }


def compile_split(records,tokenizer):
    stream=bytearray();mask=bytearray();spans=[];cursor=0
    for r in records:
        if r["record_type"]!="qa" or r["messages"][-1]["role"]!="assistant":
            raise ValueError("unsupported record structure")
        ids,flags,segments=serial_segments(r["messages"],tokenizer,0)
        if len(ids)>256 or len(ids)!=len(flags) or ids[-1]!=0 or flags[-1]!=1:
            raise ValueError("invalid native output context/EOS")
        answer_count=len(tokenizer.encode(r["messages"][-1]["content"],add_special_tokens=False).ids)
        if answer_count>96:
            raise ValueError("assistant answer exceeds cap")
        if len(ids)!=r["serialized_tokens"] or sum(flags)!=r["masked_assistant_tokens"]:
            raise ValueError("authoring/native ABI disagreement")
        content_start=segments[-1]["content_start"]
        prefix=ids[:content_start]
        entry={
            "id":r["id"],"role":r["role"],"source_group":r["source_group"],
            "fact_cluster":r["fact_cluster"],"macro_family":r["macro_family"],
            "source_id":r["source_id"],
            "source_snapshot_sha256":r["source_snapshot_sha256"],
            "start":cursor,"end":cursor+len(ids),
            "sha256":sha(struct.pack("<"+"H"*len(ids),*ids)),
            "assistant_target_tokens":sum(flags),
            "assistant_turns":1,
            "eos_token_id":0,
            "inference_prefix_ids_sha256":sha(struct.pack("<"+"H"*len(prefix),*prefix)),
            "inference_prefix_token_count":len(prefix),
            "last_assistant_answer_sha256":r["answer_sha256"],
            "role_segments":segments}
        spans.append(entry)
        stream.extend(struct.pack("<"+"H"*len(ids),*ids))
        mask.extend(bytes(flags))
        cursor+=len(ids)
    if not spans or len(stream)!=2*len(mask) or spans[-1]["end"]!=len(mask):
        raise ValueError("invalid compiled corpus geometry")
    return bytes(stream),bytes(mask),spans


def create(panel,tokenizer_path,out,legacy_source_jsonl):
    if out.exists():
        raise FileExistsError("never overwrite private compiled root")
    source_report=json.loads((panel/"REVIEWED_SOURCE_PANEL.json").read_text())
    if source_report["production_training_approved"] is not False:
        raise ValueError("unsafe source authorization")
    for name,receipt in source_report["files"].items():
        f=panel/name
        if sha(f.read_bytes())!=receipt["sha256"] or f.stat().st_size!=receipt["bytes"]:
            raise ValueError("changed reviewed panel artifact")
    tok=tokenizer_path.read_bytes()
    if sha(tok)!=TOKENIZER_SHA:
        raise ValueError("wrong exact student tokenizer")
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size()!=16384 or tokenizer.token_to_id("<|endoftext|>")!=0:
        raise ValueError("native vocab/EOS mismatch")
    train=rows(panel/"train.jsonl")
    dev=rows(panel/"inner_dev.jsonl")
    legacy=rows(legacy_source_jsonl)
    audit=audit_pairwise(train,dev,legacy)
    # Bind records to source snapshot receipts; only authorship approved for
    # isolated pilot, not independent human or locked-data guarantees.
    sources={s["source_id"]:s for s in rows(panel/"sources.jsonl")}
    for r in train+dev:
        s=sources[r["source_id"]]
        if (r["source_snapshot_sha256"]!=s["source_snapshot_sha256"] or
            r["source_group"]!=s["source_group"] or
            r["role"]!=s["role"] or
            r["approved_for_production"] is not False or
            r["approved_for_pilot_only"] is not True):
            raise ValueError("source provenance/role collision")
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    data_bytes={"tokenizer.json":tok}
    per_role={}
    for role,records in (("train",train),("inner_dev",dev)):
        data,mask,spans=compile_split(records,tokenizer)
        stem=SPLIT_FILES[role]
        files={stem+".bin":data,stem+".assistant_mask.bin":mask,
               stem+".doc_spans.jsonl":("".join(json.dumps(x,sort_keys=True)+"\n" for x in spans)).encode()}
        data_bytes.update(files)
        per_role[role]={"source_groups":sorted({r["source_group"] for r in records}),
                        "macro_families":sorted({r["macro_family"] for r in records}),
                        "records":len(records),
                        "tokens":len(mask),
                        "assistant_target_tokens":sum(mask),
                        "masked_context_tokens":len(mask)-sum(mask),
                        "eos_supervised_records":len(records),
                        "max_record_tokens":max(x["end"]-x["start"] for x in spans),
                        "file_prefix":stem,
                        "not_a_locked_val":role=="inner_dev"}
    for name,body in data_bytes.items():
        with (out/name).open("xb") as f:f.write(body)
    receipt={
        "schema":SCHEMA,"evidence_class":"HOST / ASSISTANT PRIMARY CHECK / NOT FINAL CLEAN",
        "source_review_sha256":sha((panel/"REVIEWED_SOURCE_PANEL.json").read_bytes()),
        "source_registry_sha256":sha((panel/"sources.jsonl").read_bytes()),
        "legacy_starter_sha256":sha(legacy_source_jsonl.read_bytes()),
        "tokenizer_sha256":TOKENIZER_SHA,"eos_token_id":0,"pad_token_id":1,
        "context_limit":256,"assistant_max_tokens":96,
        "actual_native_document_mask_geometry_verified":True,
        "assistant_only_labels":True,
        "source_family_scope_audit":audit,
        "files":{name:{"bytes":len(body),"sha256":sha(body)} for name,body in data_bytes.items()},
        "per_role":per_role,"inner_dev_usage":"exploratory development only; never frozen confirmation",
        "global_disjointness_proven":False,"human_independent_review_complete":False,
        "legacy_locked_eval_residuals_resolved":False,
        "production_training_ready":False,
        "scoped_pilot_binary_ready":True,
        "trainer_consumer_live_tested":False}
    (out/"NATIVE_HANDOFF.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n",encoding="utf8")
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--legacy-starters",type=Path,required=True)
    a=p.parse_args()
    result=create(a.panel,a.tokenizer,a.out,a.legacy_starters)
    print(json.dumps({"scoped_pilot_binary_ready":True,"production_ready":False,
                      "per_role":result["per_role"],
                      "source_audit":result["source_family_scope_audit"]},indent=2))


if __name__=="__main__":
    main()
