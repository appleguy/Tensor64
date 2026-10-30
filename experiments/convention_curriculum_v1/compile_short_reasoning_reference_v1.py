#!/usr/bin/env python3
"""CPU-only *reference* 16K serialization for Ultra short-reasoning paired arms.

Output is NOT trainer-ready until the actual 16K student native serializer,
boundary-aware sampler, loss mask and EOS are qualified by Training owner.
Uses user/assistant text segments and byte-exact pinned tokenizer, writes u16
token ids and u8 assistant-only masks plus source-family pinned doc spans.
No weights/GPU, no locked evaluation, no model calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import sys

from tokenizers import Tokenizer
import verify_short_reasoning_arms_v1 as verify

EOS_TOKEN = "<|endoftext|>"
PAD_TOKEN = "<|pad|>"
CONTEXT_LIMIT = 256
ARMS = verify.ARMS


def sha(data):
    return hashlib.sha256(data).hexdigest()


def serial_segments(messages, tok: Tokenizer, eos: int):
    ids, masks, details = [], [], []
    for message in messages:
        role = message["role"]
        if role not in ("user", "assistant"):
            raise ValueError("unsupported role in pilot")
        text = message["content"]
        if not isinstance(text, str) or not text:
            raise ValueError("empty content")
        prefix = ("User: " if role == "user" else "Assistant: ")
        # Explicitly tokenize the label separately, so the mask excludes
        # role tokens and all prior user/system content.
        prefix_ids = tok.encode(prefix,add_special_tokens=False).ids
        content_ids = tok.encode(text+"\n",add_special_tokens=False).ids
        start = len(ids)
        ids.extend(prefix_ids)
        masks.extend([0]*len(prefix_ids))
        content_start = len(ids)
        ids.extend(content_ids)
        masks.extend([1 if role == "assistant" else 0]*len(content_ids))
        details.append({"role":role, "start":start, "content_start":content_start,
                        "end":len(ids),"assistant_target_tokens":
                        len(content_ids) if role=="assistant" else 0})
    ids.append(eos)
    masks.append(1)
    if len(ids) != len(masks):
        raise AssertionError("mask and tokens diverged")
    if not any(masks):
        raise ValueError("no assistant tokens")
    if len(ids) > CONTEXT_LIMIT:
        raise ValueError(f"serialized record exceeded {CONTEXT_LIMIT} tokens")
    if any(x < 0 or x >= tok.get_vocab_size() for x in ids):
        raise ValueError("token outside tokenizer vocab")
    return ids, masks, details


def compile_arm(rows, tok, eos):
    data = bytearray()
    mask = bytearray()
    spans = []
    offset = 0
    seen = set()
    for row in sorted(rows,key=lambda r:r["candidate_id"]):
        cid = row["candidate_id"]
        if cid in seen:
            raise ValueError("duplicate candidate " + cid)
        seen.add(cid)
        if row["role"] != "train" or row["teacher_scoring_candidate"] or row["native_teacher_cache_ready"]:
            raise ValueError("arm contains admitted/non-train artifact")
        ids, masks, details = serial_segments(row["messages"],tok,eos)
        data.extend(struct.pack("<"+"H"*len(ids),*ids))
        mask.extend(bytes(masks))
        spans.append({"id":cid,"candidate_sha256":row["candidate_sha256"],
                      "source_group":row["source_group"],
                      "fact_cluster":row["fact_cluster"],"source_ids":row["source_ids"],
                      "role":"train","start":offset,"end":offset+len(ids),
                      "supervised_tokens":sum(masks),"input_tokens":len(ids)-sum(masks),
                      "rationale_tokens":row["rationale_tokens"],
                      "extra_output_tokens":row["extra_output_tokens"],
                      "final_answer_sha256":row["final_answer_sha256"],
                      "role_segments":details})
        offset+=len(ids)
    return bytes(data),bytes(mask),spans


def compile_all(prepared: pathlib.Path, tokenizer: pathlib.Path, out: pathlib.Path):
    verify.check(prepared,tokenizer)
    if out.exists():
        raise FileExistsError("new output destination required")
    tok=Tokenizer.from_file(str(tokenizer))
    if tok.get_vocab_size() != 16384:
        raise ValueError("expected frozen 16K vocab")
    eos=tok.token_to_id(EOS_TOKEN)
    pad=tok.token_to_id(PAD_TOKEN)
    if eos is None or pad is None or eos == pad:
        raise ValueError("explicit EOS/PAD must exist")
    out.mkdir(parents=True,exist_ok=False)
    manifest={
        "schema":"t64-short-reasoning-reference-tokenization-v1",
        "tokenizer_sha256":sha(tokenizer.read_bytes()),
        "source_prepare_receipt_sha256":sha((prepared/"PREPARE_RECEIPT.json").read_bytes()),
        "serializer":"REFERENCE_ONLY user/assistant literal roles with separately encoded role labels",
        "serializer_consumer_proven":False,"training_ready":False,
        "sampler_assistant_mask_consumption_proven":False,
        "source_disjointness_proven":False,
        "native_eos_and_loss_mask_qualified":False,
        "eos_id":eos,"pad_id":pad,"context_limit":CONTEXT_LIMIT,
        "arms":{}
    }
    prompt_hashes = {}
    for arm in ARMS:
        rows=verify.load(prepared/(arm+".jsonl"))
        stream, masks, spans=compile_arm(rows,tok,eos)
        (out/(arm+".tokens.u16le")).write_bytes(stream)
        (out/(arm+".assistant_mask.u8")).write_bytes(masks)
        span_bytes="".join(json.dumps(s,sort_keys=True)+"\n" for s in spans).encode()
        (out/(arm+".doc_spans.jsonl")).write_bytes(span_bytes)
        if len(stream)//2 != len(masks) or spans[-1]["end"] != len(masks):
            raise AssertionError("cross-stream lengths diverged")
        ids = struct.unpack("<"+"H"*(len(stream)//2),stream)
        masked_prompt_ids = [i for i,m in zip(ids,masks) if m==0]
        prompt_hashes[arm]=sha(struct.pack("<"+"H"*len(masked_prompt_ids),*masked_prompt_ids))
        manifest["arms"][arm]={
            "records":len(spans),
            "tokens":len(masks),"supervised_tokens":sum(masks),
            "masked_input_tokens":len(masks)-sum(masks),
            "masked_prompt_token_ids_sha256":prompt_hashes[arm],
            "assistant_target_rate":round(sum(masks)/max(len(masks),1),4),
            "max_record_tokens":max(s["end"]-s["start"] for s in spans),
            "sha256":{
                "tokens":sha(stream),"assistant_mask":sha(masks),"doc_spans":sha(span_bytes)}
        }
    if len(set(prompt_hashes.values())) != 1:
        raise ValueError("masked prompt token IDs differ across matched arms")
    manifest["paired_masked_inputs_identical"] = True
    (out/"REFERENCE_COMPILATION.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared",type=pathlib.Path,required=True)
    p.add_argument("--tokenizer",type=pathlib.Path,required=True)
    p.add_argument("--out",type=pathlib.Path,required=True)
    a=p.parse_args()
    j=compile_all(a.prepared,a.tokenizer,a.out)
    print(json.dumps({"compiled":True,"source_dataset_validated":True,
        "arms":j["arms"],"trainer_ready":False},indent=2))


if __name__=="__main__":
    main()
