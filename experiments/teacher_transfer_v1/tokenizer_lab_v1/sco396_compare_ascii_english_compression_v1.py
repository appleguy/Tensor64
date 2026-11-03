#!/usr/bin/env python3
"""CPU-only FIT-SPLIT token economy: new ASCII 16K vs original Mellum 16K.

This sample is the same original assistant-answer corpus that trained the NEW
ASCII BPE. This is a DESIGN/FIT diagnostic, NOT held-out predictive quality
or confirmation. Neither teacher nor student model weights or GPU are used.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter
from sco396_ascii_native_student_v1 import (
    SOURCE_SHA,WIDTH,sha,require_ascii,content_ids,bytepiece_table,
    decode_visible,SPECIALS,BASE_COUNT,LEARNED_COUNT)

ORIGINAL_STUDENT_SHA="cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582"

def run(args):
    if args.out.exists():raise FileExistsError("Write-once English compression receipt")
    if sha(args.source)!=SOURCE_SHA or sha(args.old)!=ORIGINAL_STUDENT_SHA:
        raise RuntimeError("Source original TRAIN or historical Mellum BPE SHA drift")
    from tokenizers import Tokenizer
    newmanifest=json.loads(args.manifest.read_text(encoding="utf-8"))
    if (newmanifest["student_vocab_size"]!=WIDTH or
        newmanifest["tokenizer_SHA256"]!=sha(args.new)):
        raise RuntimeError("New owner ASCII native student candidate SHA drift")
    current=Tokenizer.from_file(str(args.new))
    prior=Tokenizer.from_file(str(args.old))
    if current.get_vocab_size(with_added_tokens=True)!=WIDTH or prior.get_vocab_size(True)!=WIDTH:
        raise RuntimeError("Tokenizer model native output head changed")
    direct,bases=bytepiece_table(json.loads(args.new.read_text(encoding="utf-8")))
    seen=0
    count=Counter()
    t0=perf_counter()
    with args.source.open("r",encoding="utf-8") as f:
        for line in f:
            row=json.loads(line)
            for msg in row.get("messages",[]):
                if msg.get("role")!="assistant":continue
                ans=msg.get("content")
                if not isinstance(ans,str):continue
                try:require_ascii(ans)
                except ValueError:continue
                if len(ans)<2:continue
                old_ids=prior.encode(ans,add_special_tokens=False).ids
                new_ids=content_ids(current,ans)
                if (prior.decode(old_ids,skip_special_tokens=False)!=ans or
                    decode_visible(new_ids,direct)!=ans or
                    current.decode(new_ids,skip_special_tokens=True)!=ans):
                    raise RuntimeError("Source-pinned assistant English text roundtrip drift")
                seen+=1
                count["bytes"]+=len(ans.encode("ascii"))
                count["old_tokens"]+=len(old_ids)
                count["new_tokens"]+=len(new_ids)
                count["new_better"]+=len(new_ids)<len(old_ids)
                count["old_better"]+=len(old_ids)<len(new_ids)
                count["tied"]+=len(old_ids)==len(new_ids)
    if seen!=newmanifest["source_train_counts"]["assistant_answers_kept"] or seen<3000:
        raise RuntimeError("Source selected exact English answer set changed")
    result={
        "schema":"sco396-new-ASCII16K-versus-historical-Mellum16K-fit-compression-v1",
        "source_exploratory_English_TRAIN_SHA256":SOURCE_SHA,
        "sample_role":"same original source TRAIN answers used to FIT new ASCII BPE; NOT heldout",
        "new_ascii_student_SHA256":sha(args.new),
        "old_historical_selected_mellum_SHA256":ORIGINAL_STUDENT_SHA,
        "new_controls_reserved":len(SPECIALS),
        "new_ASCII_byte_bases":BASE_COUNT,
        "new_English_learned_pieces":LEARNED_COUNT,
        "old_historical_fallback_base_bytes":256,
        "old_specials_EOS0_PAD1":True,
        "assistant_answers":seen,
        "original_ASCII_answer_bytes":count["bytes"],
        "historical_student_old_16K_tokens":count["old_tokens"],
        "new_ASCII_student_16K_tokens":count["new_tokens"],
        "new_minus_old_token_count":count["new_tokens"]-count["old_tokens"],
        "new_minus_old_token_percent":100*(count["new_tokens"]/count["old_tokens"]-1),
        "new_bytes_per_token":count["bytes"]/count["new_tokens"],
        "old_bytes_per_token":count["bytes"]/count["old_tokens"],
        "new_token_count_better_responses":count["new_better"],
        "old_token_count_better_responses":count["old_better"],
        "equal_token_responses":count["tied"],
        "English_input_text_exact_byte_roundtrips":True,
        "UTF8_nonascii_unsupported_in_new_candidate":True,
        "new_native_controls_NOT_trained_or_used_in_this_body_only_comparison":True,
        "heldout_model_quality_verified":False,
        "N64_input_encoder_physically_compiled":False,
        "GPU_used":False,
        "source_text_in_report":False,
        "wall_seconds_cpu":round(perf_counter()-t0,3),
    }
    args.out.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,sort_keys=True,indent=2)
        f.write("\n")
    print("SCO396_NEW_ASCII_TOKEN_ECONOMY_FIT_ONLY",json.dumps({
        "answers":seen,"bytes":count["bytes"],
        "old_tokens":count["old_tokens"],
        "new_tokens":count["new_tokens"],
        "change_pct":result["new_minus_old_token_percent"],
        "receipt_sha":sha(args.out),
    },sort_keys=True),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--old",type=Path,required=True)
    p.add_argument("--new",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
if __name__=="__main__":main()
