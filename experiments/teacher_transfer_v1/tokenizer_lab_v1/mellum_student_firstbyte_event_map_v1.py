#!/usr/bin/env python3
"""Pinned Mellum16K STUDENT direct next-byte event mapping for offline KD only.

Use with existing native student logits through posttrained_byte_kd_torch_v1's
generic student_event_probs/ordinary_byte_kd, NOT its hardcoded Ultra map
loader. This mapping is STUDENT ID -> first raw UTF-8 byte; trained output
head still predicts only native STUDENT IDs. No console translator or weights.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

WIDTH=16384
EOS=0
PAD=1
END_EVENT=256
OTHER_EVENT=257
EXPECTED_STUDENT_SHA="cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582"

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""):h.update(chunk)
    return h.hexdigest()

def byte_inverse():
    ordered=list(range(ord("!"),ord("~")+1))+list(range(161,173))+list(range(174,256))
    rem=[b for b in range(256) if b not in ordered]
    out={chr(b):b for b in ordered}
    out.update({chr(256+i):b for i,b in enumerate(rem)})
    if set(out.values())!=set(range(256)):
        raise RuntimeError("ByteLevel alphabet not bijective")
    return out

def mapping_for_student(doc):
    vocab=doc.get("model",{}).get("vocab")
    if doc.get("model",{}).get("type")!="BPE" or not isinstance(vocab,dict) or len(vocab)!=WIDTH:
        raise ValueError("Selected student BPE geometry not original 16K")
    specials={int(t["id"]):t["content"] for t in doc.get("added_tokens",[])
              if t.get("special")}
    if set(specials)!={EOS,PAD}:
        raise ValueError("Original student must have EOS0/PAD1 and no invented roles")
    result=[None]*WIDTH
    inverse=byte_inverse()
    raw_seen=set()
    singleton=set()
    rawmax=0
    for glyph,idx in vocab.items():
        if type(idx) is not int or not 0<=idx<WIDTH or result[idx] is not None:
            raise ValueError("Duplicate/invalid student native output ID")
        if idx==EOS:
            result[idx]=END_EVENT
            continue
        if idx==PAD:
            result[idx]=OTHER_EVENT
            continue
        try:
            raw=bytes(inverse[ch] for ch in glyph)
        except KeyError as exc:
            raise ValueError("Non-ByteLevel glyph in original student") from exc
        if not raw or raw in raw_seen:
            raise ValueError("Ambiguous student ordinary raw token bytes")
        raw_seen.add(raw)
        result[idx]=raw[0]
        rawmax=max(rawmax,len(raw))
        if len(raw)==1:singleton.add(raw[0])
    if None in result or len(raw_seen)!=WIDTH-2 or singleton!=set(range(256)):
        raise ValueError("Missing native student IDs or 256 base bytes")
    return result,{"max_ordinary_raw_token_bytes":rawmax,
                   "ordinary_token_count":len(raw_seen),
                   "ordinary_single_byte_bases":len(singleton),
                   "byte_bins_with_direct_student_support":len(set(result)-{256,257}),
                   "eos0_to_end_event256":result[EOS]==END_EVENT,
                   "pad1_to_unmatched_event257":result[PAD]==OTHER_EVENT}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--student",type=Path,required=True)
    p.add_argument("--out-dir",type=Path,required=True)
    args=p.parse_args()
    if args.out_dir.exists():
        raise FileExistsError("Source student first-byte map output create-only")
    if sha(args.student)!=EXPECTED_STUDENT_SHA:
        raise RuntimeError("Original selected Mellum student SHA drift")
    data=json.loads(args.student.read_text(encoding="utf-8"))
    ids,stats=mapping_for_student(data)
    args.out_dir.mkdir(parents=True,mode=0o700)
    path=args.out_dir/"STUDENT16K_FIRSTBYTE_EVENT_MAP_PRIVATE.u16le"
    with path.open("xb") as f:
        f.write(struct.pack("<"+str(WIDTH)+"H",*ids))
    if path.stat().st_size!=32768:
        raise RuntimeError("Student map binary size mismatch")
    seen=struct.unpack("<"+str(WIDTH)+"H",path.read_bytes())
    if list(seen)!=ids:
        raise RuntimeError("Readback first-byte student map mismatch")
    receipt={
      "schema":"t64-mellum-student16K-id-to-firstbyte-event258-v1",
      "original_selected_student_sha256":EXPECTED_STUDENT_SHA,
      "student_width":WIDTH,
      "ordinary_next_byte_event_bins":256,
      "native_student_EOS0_end_event":256,
      "native_student_PAD1_unmatched":257,
      "binary_file_sha256":sha(path),
      "binary_file_bytes":path.stat().st_size,
      "stats":stats,
      "source_name":"Mellum2 selected original student native16K BPE",
      "one_token_first_byte_event_only":True,
      "must_verify_teacher_student_same_raw_byte_prefix_and_role_control":True,
      "must_exclude_student_EOS0_from_ordinary_byte_KD":True,
      "native_teacher_EOS28_not_equal_to_student_EOS0":True,
      "no_model_weights_added_to_N64":True,
      "on_console_mapping_forbidden":True,
      "originals_unchanged":True,
      "model_training_performed":False,
      "data_source_roles_cleared_for_KD":False,
    }
    with (args.out_dir/"STUDENT_FIRSTBYTE_MAP_AGGREGATE.json").open("x",encoding="utf-8") as f:
        json.dump(receipt,f,sort_keys=True,indent=2)
        f.write("\n")
    print("MELLUM_STUDENT_FIRSTBYTE_EVENT_MAP_OK",json.dumps({
      "student":EXPECTED_STUDENT_SHA,
      "mapping_sha":sha(path),"single_bytes":stats["ordinary_single_byte_bases"],
      "max_raw_bytes":stats["max_ordinary_raw_token_bytes"],
      "agg_sha":sha(args.out_dir/"STUDENT_FIRSTBYTE_MAP_AGGREGATE.json"),
    },sort_keys=True))

if __name__=="__main__":main()
