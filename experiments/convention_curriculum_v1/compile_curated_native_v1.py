#!/usr/bin/env python3
"""Compile reviewed forge TRAIN records to the existing native Ultra16K ABI.

Strict read-only inputs, create-new private outputs, no model inference/training.
Teacher probability provenance remains in SCO-295, not in these records.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import struct

from tokenizers import Tokenizer
from compile_short_reasoning_reference_v1 import serial_segments
import forge

TOK_SHA="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
def sha(blob:bytes)->str:return hashlib.sha256(blob).hexdigest()
def dump(obj):return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)
def jl(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def payload(rows):return ("".join(dump(x)+"\n" for x in rows)).encode()
def compile_records(rows,accepted,registry,tok,spec):
    ids_blob=bytearray();mask_blob=bytearray();spans=[];handoff=[]
    breakdown=defaultdict(Counter); cursor=0; seen=set()
    if "families" not in registry or registry.get("spec_id")!=spec.get("spec_id"):
        raise ValueError("require authoritative C1 contract_v1 registry and matching spec")
    source_index={s["source_id"]:s for s in registry["sources"]}
    families={f["family_id"]:f for f in registry["families"]}
    if len(source_index)!=len(registry["sources"]):raise ValueError("duplicate source registry")
    open_families={fid for edge in registry.get("overlap_edges",[])
                   if edge.get("status")=="open" for fid in edge.get("a",[])+edge.get("b",[])}
    for row in sorted(rows,key=lambda r:r["id"]):
        cid=row["id"]
        if cid in seen:raise ValueError("duplicate native candidate")
        seen.add(cid)
        candidate,bundle=accepted.get(cid,(None,None))
        if candidate is None or row["candidate_sha256"]!=candidate["candidate_sha256"]:
            raise ValueError("forge export lacks hash-bound acceptance")
        if (row["role"]!="train" or not row["teacher_scoring_candidate"]
            or row["fixture_only"] or not row["source_approved_for_training"]
            or row["native_teacher_cache_ready"] or row["student_tokenizer_sha256"]!=TOK_SHA):
            raise ValueError("record not source-approved TRAIN scorer candidate")
        if candidate["role"]!="train" or row["format"]!=candidate["format"]:
            raise ValueError("role/format mismatch between candidate and export")
        if (bundle["reviewer"]==candidate["generator"]):
            raise ValueError("author and critic must be independent")
        joint=spec["weights"]["joint_topic_format_bp"]
        if joint.get(row["topic"],{}).get(row["format"],0)<=0:
            raise ValueError("forbidden C1 topic x format cell: "+row["topic"]+" / "+row["format"])
        for sid in row["source_ids"]:
            s=source_index[sid]
            family=families[s["family_id"]]
            rights=spec["rights"]["classes"][s["rights_class"]]
            if (s["role"]!="train" or family["role"]!="train" or
                s["source_group"]!=row["source_group"] or
                s["source_sha256"]!=row["source_shas"][sid] or
                s["fact_cluster"]!=row["fact_cluster"] or
                s.get("fixture_only") or
                not rights.get("creditable") or
                s["family_id"] in open_families or
                family["credit_state"]=="held_overlap"):
                raise ValueError("authoritative C1 registry role/rights/overlap gate failed: "+sid)
        messages=row["messages"]
        if messages and messages[0]["role"]=="system":
            if messages[0]["content"]!=forge.SYSTEM_PROMPT:
                raise ValueError("noncanonical system prefix")
            messages=messages[1:]
        if not messages or any(m["role"] not in ("user","assistant") for m in messages):
            raise ValueError("non-native dialogue roles")
        if (row["format"]=="prose" and [m["role"] for m in messages]!=["assistant"]):
            raise ValueError("prose role mismatch")
        tkn,flags,segments=serial_segments(messages,tok,0)
        if len(tkn)>256 or tkn[-1]!=0 or flags[-1]!=1:
            raise ValueError("native ABI/context/EOS mismatch")
        if len(tkn)!=len(flags) or sum(flags)!=sum(s["assistant_target_tokens"] for s in segments)+1:
            raise ValueError("native mask count mismatch")
        if 1 in tkn:raise ValueError("PAD token appears inside document")
        for s in segments:
            if any(flags[s["start"]:s["content_start"]]):raise ValueError("role marker got loss")
            if (set(flags[s["content_start"]:s["end"]])!={1 if s["role"]=="assistant" else 0}):
                raise ValueError("content got wrong assistant-only loss")
        answer_messages=[m["content"] for m in messages if m["role"]=="assistant"]
        if not answer_messages:raise ValueError("no assistant content")
        if any(len(tok.encode(x,add_special_tokens=False).ids)>96 for x in answer_messages):
            raise ValueError("overlong assistant answer")
        if row["format"]!="prose" and (segments[-1]["role"]!="assistant"):
            raise ValueError("native final assistant required")
        local_ids=struct.pack("<"+"H"*len(tkn),*tkn)
        local_mask=bytes(flags)
        before_last=segments[-1]["content_start"]
        prefix_sha=sha(struct.pack("<"+"H"*before_last,*tkn[:before_last]))
        source=source_index[row["source_ids"][0]]
        # Exclude canonical generic system directive. The N64 native training
        # renderer carries "User: "/"Assistant: " role prefixes instead.
        standard={
            "record_id":cid,"curriculum_version":"1.0.0",
            "topic_id":row["topic"],"concept_id":row["fact_cluster"],
            "source_family":row["source_group"],"fact_cluster":row["fact_cluster"],
            "source_locator":source["locator"],
            "source_sha256":row["source_shas"],"rights_status":source["rights_class"],
            "c1_family_id":source["family_id"],
            "c1_credit_state_before_native_review":families[source["family_id"]]["credit_state"],
            "role":"train","format":row["format"],"difficulty":candidate["difficulty"],
            "student_visible_messages":messages,"canonical_answer":answer_messages[-1],
            "persona_variant_id":candidate["parent_candidate_id"] if candidate["style"]=="ultra" else None,
            "persona_treatment":candidate["style"],
            "author_model_revision":candidate["generator"],
            "reviewer_model_revision":bundle["reviewer"],
            "review_receipt_sha256":bundle["review_bundle_sha256"],
            "student_tokenizer_sha256":TOK_SHA,
            "assistant_target_positions":sum(flags),
            "eos_policy":{"token_id":0,"included_in_loss":True,"after_last_assistant":True},
            "mask_sha256":sha(local_mask),
            "accepted_for_training":False, # Global eval disjointness remains UNCLEAN
            "accepted_for_teacher_scoring":True,
            "source_global_disjointness_certified":False,
            "native_context_policy":"User/Assistant role markers; no system/reference/critic text",
            "candidate_sha256":row["candidate_sha256"],
            "lineage_sha256":"",
        }
        standard["lineage_sha256"]=sha(dump({k:v for k,v in standard.items() if k!="lineage_sha256"}).encode())
        span={
            "record_id":cid,"start":cursor,"end":cursor+len(tkn),
            "sha256":sha(local_ids),"mask_sha256":sha(local_mask),
            "assistant_target_tokens":sum(flags),
            "assistant_turns":len(answer_messages),
            "eos_token_id":0,"pad_token_id":1,
            "inference_prefix_ids_sha256":prefix_sha,
            "inference_prefix_token_count":before_last,
            "candidate_sha256":row["candidate_sha256"],
            "source_group":row["source_group"],"fact_cluster":row["fact_cluster"],
            "role":"train","role_segments":segments,
        }
        spans.append(span);handoff.append(standard)
        ids_blob.extend(local_ids);mask_blob.extend(local_mask)
        cursor+=len(tkn)
        for label in ("topic_id","format","difficulty","persona_treatment","source_family"):
            breakdown[label][str(standard[label])]+=sum(flags)
    if not rows or 2*len(mask_blob)!=len(ids_blob):raise ValueError("empty or corrupt corpus")
    if spans[-1]["end"]!=len(mask_blob):raise ValueError("noncontiguous spans")
    # Read back every id/mask byte before saving, including EOS and PAD absence.
    decoded=struct.unpack("<"+"H"*(len(ids_blob)//2),ids_blob)
    assert len(decoded)==len(mask_blob)
    assert sum(mask_blob)==sum(s["assistant_target_tokens"] for s in spans)
    assert all(decoded[s["end"]-1]==0 and mask_blob[s["end"]-1]==1 for s in spans)
    return bytes(ids_blob),bytes(mask_blob),spans,handoff,{k:dict(v) for k,v in breakdown.items()}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--forge-export",type=Path,required=True)
    ap.add_argument("--reviewed",type=Path,action="append",required=True)
    ap.add_argument("--source-registry",type=Path,required=True)
    ap.add_argument("--curriculum-spec",type=Path,required=True)
    ap.add_argument("--tokenizer",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    if sha(a.tokenizer.read_bytes())!=TOK_SHA:raise ValueError("wrong pinned Ultra16K tokenizer")
    tok=Tokenizer.from_file(str(a.tokenizer))
    if tok.get_vocab_size()!=16384 or tok.token_to_id("<|endoftext|>")!=0 or tok.token_to_id("<|padding|>") not in (1,None):
        raise ValueError("student tokenizer vocabulary/EOS mismatch")
    bundles=[forge.read_json(p) for p in a.reviewed]
    approvals=forge.validate_export_bundles(bundles)
    accepted={c["candidate_id"]:(c,next(b for b in bundles if c in b["drafts"]["candidates"])) for c,_ in approvals}
    registry=forge.read_json(a.source_registry)
    spec=forge.read_json(a.curriculum_spec)
    examples=jl(a.forge_export/"examples.jsonl")
    ids,mask,spans,handoff,coverage=compile_records(examples,accepted,registry,tok,spec)
    a.out.mkdir(parents=True,mode=0o700,exist_ok=False)
    files={
        "train_ultra.bin":ids,
        "train_ultra.assistant_mask.bin":mask,
        "train_ultra.doc_spans.jsonl":payload(spans),
        "TEACHER_SCORING_INPUTS_v1.jsonl":payload(handoff),
        "tokenizer.json":a.tokenizer.read_bytes(),
    }
    for name,data in files.items():
        with (a.out/name).open("xb") as f:f.write(data)
    source_file=a.forge_export/"examples.jsonl"
    manifest={
        "schema":"tensor64-ultra16k-curated-native-train-v1",
        "curriculum_version":"1.0.0","student_tokenizer_sha256":TOK_SHA,
        "eos_token_id":0,"pad_token_id":1,"context_max":256,
        "assistant_only_masks_verified":True,
        "system_prompt_disposition":"excluded from native Student User/Assistant ABI; see per-row context_policy",
        "source_export_sha256":sha(source_file.read_bytes()),
        "source_registry_sha256":sha(a.source_registry.read_bytes()),
        "canonical_c1_spec_sha256":sha(a.curriculum_spec.read_bytes()),
        "canonical_c1_spec_id":spec["spec_id"],
        "reviewed_bundle_sha256":[sha(p.read_bytes()) for p in a.reviewed],
        "records":len(handoff),"total_native_positions":len(mask),
        "assistant_target_positions":sum(mask),
        "eos_target_positions":len(spans),
        "supervised_positions_by_axis":coverage,
        "teacher_scoring_inputs_qualified_scoped":True,
        "teacher_logits_present":False,"teacher_scored_shard_count":0,
        "external_eval_disjointness_certified":False,"production_training_ready":False,
        "unclean_residual":"historical lockbox hits and Moon/astronomy semantic overlap remain",
        "files":{n:{"bytes":len(b),"sha256":sha(b)} for n,b in files.items()},
    }
    mbytes=(json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode()
    with (a.out/"ULTRA16K_TRAIN_EXPORT_v1.json").open("xb") as f:f.write(mbytes)
    # Verify on-disk readback instead of reporting writes alone.
    for name,receipt in manifest["files"].items():
        actual=(a.out/name).read_bytes()
        if len(actual)!=receipt["bytes"] or sha(actual)!=receipt["sha256"]:
            raise IOError("readback/hash failed: "+name)
    print(json.dumps({"records":manifest["records"],"native_positions":len(mask),
                      "assistant_target_positions":sum(mask),"eos":len(spans),
                      "by_topic":coverage["topic_id"],"manifest_sha256":sha(mbytes),
                      "scored_teacher_shards":0,"production_ready":False}))
if __name__=="__main__":main()
