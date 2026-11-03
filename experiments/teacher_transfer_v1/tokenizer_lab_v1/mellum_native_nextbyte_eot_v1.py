#!/usr/bin/env python3
"""SCO-396 full REAL native head -> first UTF-8 byte + teacher EOS/EOT mass.

Off-console CPU training interface only. Sums complete source native 98,304
probabilities without renormalizing top-K. This is an exact ONE NATIVE
source-token emission first-byte marginal for Mellum ByteLevel BPE, NOT the
exact continuation probability of an arbitrary 16K student token sequence.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

WIDTH=98304
EOS=28
EXPECTED_ORIGINAL_SHA="58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a"

def sha(path):
    d=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):d.update(b)
    return d.hexdigest()

def byte_inverse():
    ordered=list(range(ord("!"),ord("~")+1))+list(range(161,173))+list(range(174,256))
    remain=[b for b in range(256) if b not in ordered]
    rev={chr(b):b for b in ordered}
    rev.update({chr(256+i):b for i,b in enumerate(remain)})
    if set(rev.values())!=set(range(256)):raise AssertionError("ByteLevel inverse not lossless")
    return rev

def extract_native_first_bytes(doc):
    src=doc["model"]["vocab"]
    if doc["model"]["type"]!="BPE" or len(src)!=WIDTH:
        raise ValueError("Original Mellum source vocab must be 98,304 BPE IDs")
    vocab=[None]*WIDTH
    for glyph,i in src.items():
        if not isinstance(i,int) or not 0<=i<WIDTH or vocab[i] is not None:
            raise ValueError("Invalid original BPE source ID")
        vocab[i]=glyph
    if any(x is None for x in vocab):
        raise ValueError("Original Mellum vocabulary has missing ID")
    controls={0,EOS}
    for row in doc.get("added_tokens",[]):
        if row.get("special"):controls.add(int(row["id"]))
    inverse=byte_inverse()
    first=[]
    reasons={}
    invalid=0
    for i,glyph in enumerate(vocab):
        if i==EOS:
            first.append(256)  # explicit teacher end-of-message class
        elif i in controls:
            first.append(257)  # OTHER source control residual, not EOS
        else:
            try: raw=bytes(inverse[ch] for ch in glyph)
            except KeyError:raw=b""
            if not raw:
                first.append(257)
                invalid+=1
            else:
                first.append(raw[0])
    return first,controls,invalid

def run(args):
    if args.out.exists():raise FileExistsError("Create-only source-derived EOT output already exists")
    if sha(args.teacher_tokenizer)!=EXPECTED_ORIGINAL_SHA:
        raise RuntimeError("Original private teacher tokenizer SHA changed")
    orig=json.loads((args.fullhead/"FULLHEAD_PROBE_RESULT.json").read_text(encoding="utf-8"))
    if sha(args.fullhead/"FULLHEAD_PROBE_RESULT.json")!=args.fullhead_sha:
        raise RuntimeError("Fullhead result source SHA changed")
    if not (orig["fullhead"]["full_mass_proven"] and
            orig["fullhead"]["ids_cover_all_0_to_98303"] and
            orig["source_original_EOS_id"]==EOS and
            orig["answer_native_EOS28_was_emitted"] and
            orig["answer_stop_type"]=="eos"):
        raise ValueError("Only after full native head and observed EOT can be scored")
    raw_file=args.fullhead/"FULL_HEAD_NATIVE_RESPONSE_PRIVATE.json"
    if sha(raw_file)!=orig["fullhead_response_sha256"]:
        raise RuntimeError("Original complete teacher fullhead JSON SHA changed")
    data=json.loads(raw_file.read_text(encoding="utf-8"))
    rows=data["completion_probabilities"][0]["top_logprobs"]
    if len(rows)!=WIDTH:raise ValueError("Truncated teacher posterior cannot supply byte/EOT")
    native={}
    for row in rows:
        i=row["id"]
        v=row["logprob"]
        if not isinstance(i,int) or i in native or not 0<=i<WIDTH:
            raise ValueError("Malformed original token ID")
        native[i]=float(v)
    if set(native)!=set(range(WIDTH)):
        raise ValueError("Entire source 98,304 head not represented")
    doc=json.loads(args.teacher_tokenizer.read_text(encoding="utf-8"))
    first,controls,invalid=extract_native_first_bytes(doc)
    bins=[0.0]*258  # 256 bytes + one source EOT + one other-control residual
    for i in range(WIDTH):
        lp=native[i]
        if not math.isfinite(lp):
            raise RuntimeError("Nonfinite native source head logprob")
        p=math.exp(lp) if lp>-745 else 0.
        bins[first[i]]+=p
    full=math.fsum(math.exp(x) if x>-745 else 0. for x in native.values())
    computed=math.fsum(bins)
    if abs(computed-full)>1e-8:
        raise RuntimeError("One-step first-byte EOT mass conservation failed")
    end_native=math.exp(native[EOS]) if native[EOS]>-745 else 0.
    if abs(bins[256]-end_native)>1e-12:
        raise RuntimeError("Native EOS28 probability not isolated as EOT")
    if sum(p>0 for p in bins[:256])<220:
        raise RuntimeError("Unexpected low first-byte coverage from ByteLevel source")
    summary={
        "schema":"t64-mellum-real-first-source-token-nextbyte-EOT258-v1",
        "source_model":"JetBrains Mellum2-12B-A2.5B-Instruct-Q8_0, original source 98304",
        "source_native_tokenizer_sha256":EXPECTED_ORIGINAL_SHA,
        "source_fullhead_result_sha256":args.fullhead_sha,
        "official_chat_template_source":bool(orig.get("official_chat_template_used")),
        "full_native_head_classes":WIDTH,
        "native_non_EOS_control_ids":sorted(controls-{EOS}),
        "source_unknown_noncontrol_glyph_count":invalid,
        "first_byte_bins":256,
        "teacher_eot_bin":256,
        "other_source_control_residual_bin":257,
        "source_original_mass_no_renorm":full,
        "byte_mass_no_renorm":math.fsum(bins[:256]),
        "source_eot28_mass_no_renorm":bins[256],
        "other_control_residual_mass_no_renorm":bins[257],
        "projected_258_mass_no_renorm":computed,
        "source_eot28_independent_agrees":True,
        "first_byte_positive_bins":sum(p>0 for p in bins[:256]),
        "top10_raw_first_byte_ids":sorted(range(256),key=lambda b:bins[b],reverse=True)[:10],
        "one_source_token_next_byte_projection_only":True,
        "full_16K_student_token_conditional_likelihood_NOT_proven":True,
        "candidate_kd_training_NOT_run":True,
        "on_console_teacher_translation_prohibited":True,
        "originals_preserved":True,
        "host":"WRX80 native Windows CPU",
        "utc":dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    args.out.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(summary,f,sort_keys=True,indent=2)
        f.write("\n")
    private=args.out.parent/"SOURCE_NEXTBYTE_EOT258_MASS_PRIVATE.json"
    with private.open("x",encoding="utf-8") as f:
        json.dump({"schema":"t64-native-mellum-real-258-event-training-only-v1",
                   "source_teacher_fullhead_sha256":args.fullhead_sha,
                   "raw_first_byte_and_EOT258_mass":bins},f,separators=(",",":"))
        f.write("\n")
    print("MELLUM_REAL_BYTE_EOT258_OK",json.dumps({
        "original_mass":full,"projected_mass":computed,
        "eot_mass":bins[256],"other_control":bins[257],
        "positive_byte_bins":summary["first_byte_positive_bins"],
        "source_event_sha256":sha(private),
        "aggregate_sha256":sha(args.out),
    },sort_keys=True))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--teacher-tokenizer",type=Path,required=True)
    p.add_argument("--fullhead",type=Path,required=True)
    p.add_argument("--fullhead-sha",required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
if __name__=="__main__":main()
