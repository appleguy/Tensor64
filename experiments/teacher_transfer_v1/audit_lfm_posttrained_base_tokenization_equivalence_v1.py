#!/usr/bin/env python3
"""Pinned LFM2.5 8B Base vs post-trained token-ID behavior audit.

This studies a known difference in pretokenizer regex. It does NOT authorize
substitution of Base teacher logits, Base weights, Base chat template or
training inputs for the post-trained instruction teacher. C1 text is accessed
only from the existing private source export; output is aggregate receipts.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from tokenizers import Tokenizer

BASE_SHA="c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689"
POST_SHA="695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41"
C1_SHA="cff97d4a5053119befe47723db1f87966ae1aaac53777fe01a864086f6d57708"
SCHEMA="t64-lfm25-official-posttrained-vs-base-tokenizer-behavior-audit-v1"
SEED=20261101
TRIALS=20000
ATOMS=("I","she","it","we","they","can't","won't","hello","world",
       "'s","'t","'d","'re","'ve","'m","'ll","it's","don't","hello!",
       "42","é","東京","N64","a","b",".",",","\n","\r","\r\n",
       "\n\n","\t","  ","    ","\n   \n","\r\n\r\n","  \n  ","\t\n","\u00a0")

def digest(path:Path)->str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def count_difference(base:Tokenizer, post:Tokenizer, content:str):
    a=base.encode(content,add_special_tokens=False).ids
    b=post.encode(content,add_special_tokens=False).ids
    pre_diff=(base.pre_tokenizer.pre_tokenize_str(content)!=
              post.pre_tokenizer.pre_tokenize_str(content))
    return a!=b,pre_diff,(len(a),len(b))

def run(base_path:Path,post_path:Path,c1:Path,out:Path):
    if out.exists() or out.is_symlink():raise FileExistsError("create-only audit result")
    if digest(base_path)!=BASE_SHA or digest(post_path)!=POST_SHA:
        raise ValueError("expected official native tokenizer SHA mismatch")
    if digest(c1/"ULTRA16K_TRAIN_EXPORT_v1.json")!=C1_SHA:
        raise ValueError("C1 source manifest changed")
    historical=json.loads(base_path.read_text(encoding="utf8"))
    official=json.loads(post_path.read_text(encoding="utf8"))
    if (historical["model"]["vocab"]!=official["model"]["vocab"] or
        historical["model"]["merges"]!=official["model"]["merges"] or
        historical["added_tokens"]!=official["added_tokens"] or
        historical["pre_tokenizer"]==official["pre_tokenizer"]):
        raise ValueError("the known Base/post-trained tokenizer research hypothesis changed")
    base=Tokenizer.from_file(str(base_path))
    post=Tokenizer.from_file(str(post_path))
    records=[json.loads(s) for s in (c1/"TEACHER_SCORING_INPUTS_v1.jsonl").read_text().splitlines() if s.strip()]
    if len(records)!=21 or any(x.get("role")!="train" or not x.get(
            "accepted_for_teacher_scoring") or x.get("accepted_for_training") for x in records):
        raise ValueError("C1 source review role/acceptance changed")
    n=0
    diff=pre_diff=0
    mismatch_hashes=[]
    for row in records:
        for msg in row["student_visible_messages"]:
            text=msg["content"]
            n+=1
            differs,pretokenizer_diff,token_lengths=count_difference(base,post,text)
            diff+=differs
            pre_diff+=pretokenizer_diff
            if differs and len(mismatch_hashes)<10:
                mismatch_hashes.append(hashlib.sha256(text.encode()).hexdigest())
    rng=random.Random(SEED)
    synthetic_diff=synthetic_split_diff=0
    pairs=Counter()
    probe_hash=[]
    for _ in range(TRIALS):
        value="".join(rng.choice(ATOMS) for _ in range(rng.randint(1,28)))
        x,y,ntokens=count_difference(base,post,value)
        synthetic_diff+=x
        synthetic_split_diff+=y
        if x:
            pairs[str(ntokens)]+=1
            if len(probe_hash)<10:probe_hash.append(hashlib.sha256(value.encode()).hexdigest())
    receipt={
        "schema":SCHEMA,"source":"HOST_CPU_TOKENIZER_ONLY_NOT_TEACHER_LOGITS",
        "official_LFM_base_tokenizer_sha256":BASE_SHA,
        "official_LFM_posttrained_tokenizer_sha256":POST_SHA,
        "C1_manifest_sha256":C1_SHA,
        "model_vocabulary_equal":True,
        "model_merges_equal":True,
        "added_token_table_equal":True,
        "pretokenizer_regex_structurally_differs":True,
        "C1_records":len(records),
        "C1_visible_messages_compared":n,
        "C1_token_id_mismatches":diff,
        "C1_pretokenizer_split_mismatches":pre_diff,
        "C1_first_mismatch_message_sha256":mismatch_hashes,
        "synthetic_seed":SEED,
        "synthetic_trial_count":TRIALS,
        "synthetic_token_id_mismatches":synthetic_diff,
        "synthetic_pretokenizer_split_mismatches":synthetic_split_diff,
        "synthetic_mismatch_token_length_pairs":dict(pairs),
        "synthetic_first_mismatch_text_sha256":probe_hash,
        "limitations":[
            "Twenty thousand fixed pseudorandom examples and 51 observed C1 messages do not prove universal equivalence.",
            "A modified pretokenizer regex is a real file-level difference; unusual strings may differ.",
            "Even exact native tokenization cannot authorize Base checkpoint teacher behavior or Base full-logit caches.",
            "No model inference, no training or GPU use, no C1 promotion to production training."],
        "gpu_used":False,"teacher_weights_loaded":False,
    }
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf8") as f:
        json.dump(receipt,f,indent=2,sort_keys=True)
        f.write("\n")
    if json.loads(out.read_text(encoding="utf8"))!=receipt:
        raise IOError("diagnostic result readback failed")
    print(json.dumps({"records":receipt["C1_records"],
                      "C1_messages":n,"C1_differing_token_ids":diff,
                      "seed":SEED,"synthetic_trials":TRIALS,
                      "synthetic_differing_token_ids":synthetic_diff,
                      "pretokenizer_json_diff":True,
                      "receipt_sha256":digest(out)},indent=2))
    return receipt

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--post",type=Path,required=True)
    p.add_argument("--c1",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.base,a.post,a.c1,a.out)
