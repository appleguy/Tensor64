#!/usr/bin/env python3
"""Tensor64 universal *structural* native-head/ASCII16K student bridge.

Use on Mac Pro or WRX80. No teacher weights or inference.
Input original tokenizer files and full student tokenizer JSONs are PRIVATE.
Map output (per native output ID) must stay PRIVATE, never in Git/Paperclip.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

EOS = 0
PAD = 1
STUDENT_WIDTH = 16384
RESIDUAL = 16384
BYTE_MARKER = re.compile(r"^<0x([0-9a-fA-F]{2})>$")

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def bytelevel_inverse() -> dict[str,int]:
    # Independent GPT-2 ByteLevel reversible alphabet. Do not classify its
    # printable glyphs as CJK even when glyphs look non-ASCII.
    ordered = list(range(ord("!"),ord("~")+1))+list(range(161,173))+list(range(174,256))
    remain = [b for b in range(256) if b not in ordered]
    rev = {chr(ch):b for b,ch in zip(ordered,ordered)}
    rev.update({chr(256+i):b for i,b in enumerate(remain)})
    if len(rev)!=256 or set(rev.values())!=set(range(256)):
        raise ValueError("ByteLevel inverse not a bijection")
    return rev

BYTE_INVERSE = bytelevel_inverse()

def student_raw_pieces(document:dict)->dict[bytes,int]:
    vocabulary=document["model"]["vocab"]
    if document["model"]["type"]!="BPE" or len(vocabulary)!=STUDENT_WIDTH:
        raise ValueError("Incorrect student BPE type/width")
    if set(vocabulary.values())!=set(range(STUDENT_WIDTH)):
        raise ValueError("Student must use contiguous IDs")
    special={int(entry["id"]):entry["content"] for entry in document.get("added_tokens",[])}
    if set(special)!={EOS,PAD}:
        raise ValueError("Only EOS0 and PAD1 student special IDs accepted")
    result={}
    for glyph,idx in vocabulary.items():
        if idx in (EOS,PAD):
            continue
        try:
            raw=bytes(BYTE_INVERSE[x] for x in glyph)
        except KeyError as exc:
            raise ValueError("Invalid ByteLevel student glyph") from exc
        if not raw or raw in result:
            raise ValueError("Student ordinary raw byte string is ambiguous")
        result[raw]=idx
    if len(result)!=STUDENT_WIDTH-2 or not all(bytes([i]) in result for i in range(256)):
        raise ValueError("Missing ordinary student IDs/byte bases")
    for raw in result:
        if len(raw)>1 and any(byte>=128 for byte in raw):
            raise ValueError("Student includes learned non-ASCII raw byte merge")
    return result

def trie_from_raw(pieces:dict[bytes,int])->dict:
    root={}
    for raw,idx in pieces.items():
        cur=root
        for byte in raw:
            cur=cur.setdefault(byte,{})
        if None in cur:
            raise ValueError("Student byte trie collision")
        cur[None]=idx
    return root

def longest_prefix(trie:dict,raw:bytes)->tuple[int|None,int]:
    node=trie
    found=None
    depth=0
    for depth_i,byte in enumerate(raw,1):
        node=node.get(byte)
        if node is None:
            break
        if None in node:
            found=node[None];depth=depth_i
    return found,depth

def hf_native_ordinary(config:dict,document:dict):
    vocab=document["model"]["vocab"]
    controls=set(config["controls"])
    for entry in document.get("added_tokens",[]):
        if entry.get("special"):
            controls.add(int(entry["id"]))
    seen=set()
    for glyph,idx in vocab.items():
        idx=int(idx)
        if idx in seen:
            raise ValueError("Native source vocabulary repeats an ID")
        seen.add(idx)
        if idx in controls:
            yield idx,None
            continue
        if config["source_kind"]=="hf_bytelevel_bpe":
            try:raw=bytes(BYTE_INVERSE[x] for x in glyph)
            except KeyError:raw=None
        elif config["source_kind"]=="gemma_bpe_bytefallback":
            m=BYTE_MARKER.fullmatch(glyph)
            if m:
                raw=bytes([int(m.group(1),16)])
            else:
                raw=glyph.replace("▁"," ").encode("utf-8")
        else:
            raise ValueError("Unknown supported HF source kind")
        yield idx,(raw if raw else None)

def sentencepiece_native_ordinary(config:dict,path:Path):
    from sentencepiece import sentencepiece_model_pb2 as pb
    doc=pb.ModelProto()
    doc.ParseFromString(path.read_bytes())
    controls=set(config["controls"])
    pieces=doc.pieces
    for idx,piece in enumerate(pieces):
        if idx in controls or piece.type in (
              pb.ModelProto.SentencePiece.UNKNOWN,
              pb.ModelProto.SentencePiece.CONTROL,
              pb.ModelProto.SentencePiece.UNUSED):
            yield idx,None
            continue
        if piece.type==pb.ModelProto.SentencePiece.BYTE:
            m=BYTE_MARKER.fullmatch(piece.piece)
            if m is None:
                raise ValueError("SentencePiece BYTE symbol is invalid")
            raw=bytes([int(m.group(1),16)])
        elif piece.type in (
             pb.ModelProto.SentencePiece.NORMAL,
             pb.ModelProto.SentencePiece.USER_DEFINED):
            # Context-sensitive dummy-prefix/normalizer semantics must be
            # qualified later. This is a STRUCTURAL single-token surface.
            raw=piece.piece.replace("▁"," ").encode("utf-8")
        else:
            raw=None
        yield idx,(raw if raw else None)

def make_map(spec:dict,private:Path,selected:Path) -> tuple[list[int],dict]:
    native=(private/"teacher_expansion_20261102"/spec["original"])
    student=(selected/(spec["selected_basename"]))
    if sha256_file(native)!=spec["sha256"] or sha256_file(student)!=spec["student_sha256"]:
        raise ValueError("Source-native or student SHA mismatch")
    document=json.loads(student.read_text(encoding="utf-8"))
    trie=trie_from_raw(student_raw_pieces(document))
    if spec["source_kind"]=="sentencepiece_bpe":
        iterator=sentencepiece_native_ordinary(spec,native)
    else:
        original=json.loads(native.read_text(encoding="utf-8"))
        iterator=hf_native_ordinary(spec,original)
    width=spec["native_head"]
    map_ids=[RESIDUAL]*width
    stats=Counter()
    incoming=Counter()
    seen=0
    for idx,raw in iterator:
        if not 0<=idx<width:
            raise ValueError("Teacher source output ID outside head")
        seen+=1
        if not raw:
            stats["source_control_or_nonrepresentable"]+=1
            continue
        chosen,length=longest_prefix(trie,raw)
        if chosen is None or chosen in (EOS,PAD):
            stats["nonempty_ordinary_not_representable"]+=1
            continue
        map_ids[idx]=chosen
        incoming[chosen]+=1
        stats["ordinary_exact_piece" if length==len(raw) else "ordinary_native_piece_longer"]+=1
    if seen>width or sum(map_ids[i] not in (RESIDUAL,) for i in spec["controls"]):
        raise ValueError("Native ID count/special residual policy inconsistent")
    if any(item in (EOS,PAD) for item in map_ids):
        raise ValueError("EOS/PAD assigned without policy qualification")
    stats["source_vocab_entries"]=seen
    stats["native_head_width"]=width
    stats["source_output_holes"]=width-seen
    stats["residual_source_classes"]=map_ids.count(RESIDUAL)
    stats["ordinary_student_ids_without_firsthop"]=sum(incoming.get(i,0)==0 for i in range(2,STUDENT_WIDTH))
    stats["ordinary_student_ids_with_incoming"]=len(incoming)
    stats["native_firsthop_routed"] = width-stats["residual_source_classes"]
    stats["student_eos0_incoming"]=0
    stats["student_pad1_incoming"]=0
    if stats["native_firsthop_routed"]+stats["residual_source_classes"]!=width:
        raise ValueError("Native full-head mass partition does not cover all classes")
    return map_ids,dict(stats)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source-registry",type=Path,default=Path(__file__).with_name("sources.json"))
    parser.add_argument("--private-root",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--models",nargs="+",default=["Mellum2","Gemma4","Xing4"])
    args=parser.parse_args()
    registry=json.loads(args.source_registry.read_text(encoding="utf-8"))
    if registry.get("schema")!="t64-tokenizer-lab-source-registry-v1":
        raise ValueError("Source registry schema incorrect")
    if not registry["research_only"] or registry["student_embedding_or_output_head_training_authorized"]:
        raise ValueError("Source role promoted without authority")
    private=args.private_root or Path(registry["private_root"])
    selected=private/registry["selected_students_folder"]
    if args.output.exists():
        raise FileExistsError("Write-once private source mapping output already exists")
    import os
    prior=os.umask(0o077)
    try:
        args.output.mkdir(parents=True,mode=0o700,exist_ok=False)
    finally: os.umask(prior)
    report={"schema":"t64-tokenizer-lab-source-geometry-v1","private_full_maps":True,
            "teacher_model_weights_loaded":False,"GPU_used":False,
            "student_heads_trained":False,"real_teacher_logits_used":False,
            "source_stop_semantics_qualified":False,
            "firsthop_only_not_general_case_exact":True,
            "models":{}}
    for name in args.models:
        if name not in registry["models"]:
            raise ValueError("Unexpected source teacher "+name)
        spec={**registry["models"][name],
              "selected_basename":name+"_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json"}
        map_ids,stats=make_map(spec,private,selected)
        target=args.output/(name+"_PRIVATE_FULL_NATIVE_HEAD_MAP_V1.json")
        with target.open("x",encoding="utf-8") as f:
            json.dump({"schema":"t64-source-full-head-firsthop-with-explicit-residual-v1",
                       "name":name,"native_output_width":spec["native_head"],
                       "student_output_width":STUDENT_WIDTH,
                       "residual_bucket":RESIDUAL,"source_native_sha256":spec["sha256"],
                       "student_sha256":spec["student_sha256"],
                       "native_to_student_or_residual":map_ids},f,separators=(",",":"),sort_keys=True)
            f.write("\n")
        report["models"][name]={
            "source_native_sha256":spec["sha256"],
            "student_sha256":spec["student_sha256"],
            "mapping_sha256":sha256_file(target),
            "source_kind":spec["source_kind"],
            "native_surface_context_sensitive":spec["source_whitespace_context_sensitive"],
            **stats}
        print("GEOMETRY_OK",json.dumps({"teacher":name,"width":spec["native_head"],
              "zero_firsthop":stats["ordinary_student_ids_without_firsthop"],
              "residual_classes":stats["residual_source_classes"],
              "mapping_sha256":sha256_file(target)},sort_keys=True),flush=True)
    aggregate=args.output/"AGGREGATE.json"
    aggregate.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print("AGGREGATE_OK",json.dumps({"sha256":sha256_file(aggregate),
          "models":sorted(report["models"])},sort_keys=True))

if __name__=="__main__":
    main()
