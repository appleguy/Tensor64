#!/usr/bin/env python3
"""Original LFM 128K logits -> native Ultra Lightning16K student logits, no tokenizer changes.

CPU-only static BPM first-hop routing. LFM special tokens and Ultra special
tokens are DIFFERENT: only the model-config EOS source ID is deliberately mapped
to Ultra EOS=0. The other source native specials remain explicit residual mass;
pad is never an eligible student target. Do not equate strings or IDs by accident.
The student tokenizer source is the SCO-309 immutable 16K native handoff.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from typing import Any
try:
    from . import sco301_byte_prefix_bpm_v1 as bpm
    from . import sco301_byte_marginal_kd_v1 as marginal
except ImportError:
    import sco301_byte_prefix_bpm_v1 as bpm
    import sco301_byte_marginal_kd_v1 as marginal

SOURCE_SHA=marginal.SOURCE_SHA
ULTRA_SHA="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
SOURCE_WIDTH=128_000
STUDENT_WIDTH=16_384
SOURCE_EOS_ID=124900
ULTRA_EOS_ID=0
ULTRA_PAD_ID=1

def sha(path:Path)->str:return marginal.sha(path)

def convert(source:dict[str,Any],student:dict[str,Any],
            *,source_width:int=SOURCE_WIDTH,student_width:int=STUDENT_WIDTH,
            source_eos_id:int=SOURCE_EOS_ID)->dict[str,Any]:
    if source["model"].get("type")!="BPE" or student["model"].get("type")!="BPE":
        raise ValueError("expected ByteLevel BPE models")
    s_added={int(x["id"]):x["content"] for x in source["added_tokens"]}
    t_added={x["content"]:int(x["id"]) for x in student["added_tokens"]}
    if len(s_added)!=124 or t_added!={"<|endoftext|>":ULTRA_EOS_ID,"<|pad|>":ULTRA_PAD_ID}:
        raise ValueError("native teacher/student AddedToken contracts differ")
    if s_added.get(source_eos_id)!="<|im_end|>":
        raise ValueError("teacher model-config EOS is not native im_end")
    decoder=marginal.bytelevel_decoder()
    trie,entries=bpm.make_trie(student,decoder)
    target_vocab=student["model"]["vocab"]
    target_bytes={tid:bytes(decoder[ch] for ch in piece)
                 for piece,tid in target_vocab.items() if tid not in (0,1)}
    ids=[student_width]*source_width
    counts={"exact_byte_piece":0,"mapped_shorter_student_prefix":0,
            "teacher_eos_to_ultra_eos":0,"unmapped_native_special":0,
            "teacher_output_ids_without_token":0,"byte_prefix_missing":0,
            "mapped_source_byte_length":0,"source_byte_length":0}
    seen=set()
    for piece,sid in source["model"]["vocab"].items():
        if type(sid)!=int or not 0<=sid<source_width or sid in seen:
            raise ValueError("source vocabulary ID invalid or duplicate")
        seen.add(sid)
        if sid in s_added:continue
        try:raw=bytes(decoder[ch] for ch in piece)
        except KeyError as exc:raise ValueError("source uses non-ByteLevel piece") from exc
        tid,n=bpm.longest_prefix(trie,raw)
        if tid is None or n<=0:
            counts["byte_prefix_missing"]+=1
            continue
        if tid in (0,1) or target_bytes.get(tid)!=raw[:n]:
            raise ValueError("byte-prefix misrouted to special/incorrect bytes")
        if raw[0]!=target_bytes[tid][0]:
            raise AssertionError("first emitted byte mismatch")
        ids[sid]=tid
        counts["source_byte_length"]+=len(raw)
        counts["mapped_source_byte_length"]+=n
        if n==len(raw):counts["exact_byte_piece"]+=1
        else:counts["mapped_shorter_student_prefix"]+=1
    for sid,text in s_added.items():
        if not 0<=sid<source_width:
            raise ValueError("source added token ID out of output range")
        if sid==source_eos_id:
            ids[sid]=ULTRA_EOS_ID;counts["teacher_eos_to_ultra_eos"]+=1
        else:
            counts["unmapped_native_special"]+=1
    counts["teacher_output_ids_without_token"]=source_width-len(seen|set(s_added))
    counts["explicit_residual_ids"]=ids.count(student_width)
    if counts["teacher_eos_to_ultra_eos"]!=1 or counts["byte_prefix_missing"]!=0:
        raise ValueError("EOS mapping or byte coverage failed")
    if (counts["exact_byte_piece"]+counts["mapped_shorter_student_prefix"]+
        counts["teacher_eos_to_ultra_eos"]+counts["explicit_residual_ids"]!=source_width):
        raise ValueError("teacher full model output mass not covered")
    if ids[source_eos_id]!=0 or 1 in ids:
        raise ValueError("EOS incorrectly projected, or teacher mass mapped to student PAD")
    return {
        "schema":"sco301-original-lfm-to-native-ultra16k-BPM-first-hop-v1",
        "evidence":"HOST_CPU_STATIC_TOKENIZER_MAP_UNCLEAN",
        "source_model_output_width":source_width,
        "target_student_output_width":student_width,
        "source_eos_id":source_eos_id,"student_eos_id":0,"student_pad_id":1,
        "source_to_student_or_residual":ids,
        "explicit_residual_id":student_width,
        "counts":counts,"student_ordinary_trie_entries":entries,
        "special_handling":"teacher im_end -> student endoftext only; all other teacher AddedTokens -> residual; no pad output",
        "validity":"first-hop byte-prefix approximation; n:1 chain completion not implemented",
        "no_model_loaded_or_gpu_used":True,
        "limits":["Source native role/format differs from student; compare only same visible text and verified EOS conditions.",
         "Teacher original model-config EOS is im_end; target Ultra EOS is endoftext.",
         "Original model has 2983 output holes; other teacher specials are explicit residual categories.",
         "If actual teacher orphan/native special probability is high, reject that row, never drop and renormalize blindly.",
         "Full teacher 128000 logits are required, not top32-only cache.",
         "Student EOS and PAD remain distinct; no source token may map to student PAD.",
         "The paper's reported exact-position share is not established for this pair.",
         "Actual Ultra student outputs cannot be inferred from a byte-only static map."],
    }

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--student",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists() or a.output.is_symlink():raise FileExistsError("create-only output")
    if sha(a.source)!=SOURCE_SHA or sha(a.student)!=ULTRA_SHA:
        raise ValueError("original teacher or real Ultra tokenizer identity changed")
    s=json.loads(a.source.read_text(encoding="utf-8"))
    t=json.loads(a.student.read_text(encoding="utf-8"))
    artifact=convert(s,t)
    artifact.update({"source_sha256":SOURCE_SHA,"student_sha256":ULTRA_SHA})
    with a.output.open("x",encoding="utf-8") as f:json.dump(artifact,f,ensure_ascii=False,separators=(",",":"))
    print(json.dumps({"artifact":str(a.output),"sha256":sha(a.output),"counts":artifact["counts"],
          "native_teacher_to_ultra_EOS":True,"student_PAD_receives_no_teacher_mass":True,
          "model_forward_executed":False},indent=2))
if __name__=="__main__":main()
