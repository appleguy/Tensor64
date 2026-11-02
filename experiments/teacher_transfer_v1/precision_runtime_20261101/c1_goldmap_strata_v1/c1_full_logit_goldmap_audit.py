"""C1 original LFM logits -> frozen Ultra first-hop gold-map strata (WRX CPU).

Private source-scoped scoring ONLY. No training authorization, no source text,
no printed raw token strings or model outputs, no GPU, no new logits. Reuses
the existing 660 x 128000 *fully normalized* BF16/Q8_0/Q8_K_XL arrays.
Private output: per-position numeric records and an aggregate-only JSON report.
The direct first-hop projection is NOT exact multi-teacher-token completion.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np

ROWS, WIDTH, ULTRA = 660, 128000, 16384
ROOT = Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101")
INDEX = ROOT / "C1-native-score-inputs"
PROJ = Path(r"E:\Tensor64\sco414_projection_v12_20261102_03\UNCLEAN_C1_GPU_PROJECTION.json")
TOKENIZER = Path(r"F:\Tensor64-TeacherEval\TOKENIZER_COMPARISON_ASCII_20261101\LFM25_8B\tokenizer.json")
STUDENT = Path(r"E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json")
BPM = Path(r"E:\Tensor64\sco301\UNCLEAN_LFM_to_Ultra_BPM_map_20261030.json")
MASK = ROOT / "CPU_C1_GOLDMAP_20261102_01/strict_byte_target_mask.u8"  # exact SHA-verified non-text Mac->WRX copy
FILES = {
    "BF16": ROOT / "BF16-GPU2-20261101-04/SCORING_OUTPUT/BF16_FULL_NATIVE_128K_LOGP.bin",
    "Q8_0": Path(r"E:\Tensor64\sco301\gpu1_lfm_posttrained_c1_q8_run_20261101_04\T64LP001_LFM_POST_Q4_C1_FULL_660_F32LE.bin"),
    "Q8_K_XL": Path(r"E:\Tensor64\sco301\gpu1_lfm_posttrained_c1_q8xl_run_20261101_05\T64LP001_LFM_POST_Q8XL_C1_FULL_660_F32LE.bin"),
}
PINS = {
    TOKENIZER: "695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41",
    STUDENT: "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98",
    BPM: "9c6db7ff93bb9801f57466705f08e3de9d460122036e568e7380607b47b8e3c7",
    MASK: "499d4cec57f5b623265bdd87b26cb5d01528e54d1b3d50c51c921b32f242b680",
    INDEX / "row_index.jsonl": "4489fb032cbb8b558e0b78df58f94058e62059d73ce201954a064a8745f53b4e",
    INDEX / "requests.bin": "ce23cce2cb3ac015b9d435ccbad08d876af008466ca169880dad07e32b20dcd9",
    INDEX / "lfm-post-byte-events.u16": "9299eb4591e64545f21782173b23d683d5ca1145121565a65de57f47c102acdd",
    PROJ: "5bd285ed8b329496751b71e5578ba3e72ec899b9893e8f31ea1ece8e3659eb3b",
    FILES["BF16"]: "0fcbd78a8ac1757e94161fae8ba4bf5f662cefac8bec797b0931a0745bdf44aa",
    FILES["Q8_0"]: "97118609f80386510f50008ad0905efad090ad752d853275a29d076e065d7562",
    FILES["Q8_K_XL"]: "82a16125b23ea0aa2ddd4c6047849ec236d033dfa2ec6ccedccdaf50a2718f3c",
}
WHITESPACE = set(b" \t\r\n\v\f")
TEACHER_EOT = 124900
DECODER_GLYPHS = None


def sha(p: Path):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def glyph_to_byte():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs.copy()
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + len(cs) - 188)
    d = dict(zip(map(chr, cs), bs))
    if len(d) != 256 or set(d.values()) != set(range(256)):
        raise ValueError("GPT-2 byte alphabet not bijective")
    return d


def bytes_of(piece, decoder):
    if piece is None:
        return None
    try:
        return bytes(decoder[c] for c in piece)
    except KeyError:
        raise ValueError("Non-ByteLevel ordinary token encountered")


def byte_class(p):
    if p is None:
        return "special_or_orphan"
    if not p:
        return "empty_ordinary"
    if all(v < 128 for v in p):
        return "ASCII"
    return "contains_nonASCII_byte"


def prefix_class(a, b, direct):
    if a is None or b is None:
        return "native_special_or_orphan"
    if a == b:
        return "same_bytes"
    if len(a) < len(b) and b.startswith(a):
        return "student_piece_longer_needs_teacher_completion"
    if len(b) < len(a) and a.startswith(b):
        return "teacher_piece_longer_than_student_piece"
    if len(a) and len(b) and a[0] == b[0]:
        return "shared_first_byte_but_not_prefix"
    return "different_first_byte_or_context"


def validate_rows():
    manifest = json.loads((INDEX / "MANIFEST.json").read_text(encoding="utf-8"))
    if manifest.get("production_training_authorized") is not False:
        raise ValueError("C1 training-source role unexpectedly changed")
    if manifest.get("teacher_scoring_request_sha256") != PINS[INDEX/"requests.bin"]:
        raise ValueError("Pinned native scorer request drift")
    if manifest.get("row_index_sha256") != PINS[INDEX/"row_index.jsonl"]:
        raise ValueError("Pinned native row index drift")
    contexts = [json.loads(line) for line in (INDEX/"row_index.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    data = (INDEX/"requests.bin").read_bytes()
    if len(contexts) != 26 or data[:8] != b"T64RQ002":
        raise ValueError("C1 original request format/count mismatch")
    version, count = struct.unpack_from("<II", data, 8)
    if (version,count) != (2,len(contexts)):
        raise ValueError("Scorer request count/version mismatch")
    cursor, flat = 16, []
    for context in contexts:
        if context.get("accepted_for_student_training") is not False:
            raise ValueError("Not scoring-only source context")
        name_len, token_count, target_count = struct.unpack_from("<III",data,cursor)
        cursor += 12
        name=data[cursor:cursor+name_len].decode("ascii")
        cursor += name_len + token_count*4
        if name!=context["sample_id"] or target_count!=len(context["row_receipts"]):
            raise ValueError("C1 context identity/target count drift")
        for row in context["row_receipts"]:
            t_id,student_pos,source_gold,student_gold=struct.unpack_from("<IIiI",data,cursor)
            cursor+=16
            if (t_id,student_pos,source_gold,student_gold)!=(
                 row["teacher_logits_index"],row["student_position"],
                 row["source_native_gold_id"],row["student_native_gold_id"]):
                raise ValueError("Position ID mismatch in original binary request")
            flat.append((context,row))
    if cursor!=len(data) or len(flat)!=ROWS:
        raise ValueError("C1 scorer request row count/trailer mismatch")
    mask=np.fromfile(MASK,dtype=np.uint8)
    if mask.shape!=(ROWS,) or not np.isin(mask,[0,1]).all() or int(mask.sum())!=606:
        raise ValueError("Original mask no longer qualifies exactly 606 of 660")
    return flat,mask


def read_logits(path):
    with path.open("rb") as f:
        h=f.read(20)
    if len(h)!=20 or h[:8]!=b"T64LP001" or struct.unpack("<IQ",h[8:])!=(WIDTH,ROWS):
        raise ValueError("Not a 660x128K full native logprob file")
    if path.stat().st_size!=20+4*WIDTH*ROWS:
        raise ValueError("Truncated full logits")
    return np.memmap(path,offset=20,mode="r",shape=(ROWS,WIDTH),dtype="<f4")


def audit_source():
    for p,want in PINS.items():
        if not p.is_file() or sha(p)!=want:
            raise ValueError("source SHA changed "+str(p))
    flat,mask=validate_rows()
    src=json.loads(TOKENIZER.read_text(encoding="utf8"))
    stu=json.loads(STUDENT.read_text(encoding="utf8"))
    mapping_json=json.loads(BPM.read_text(encoding="utf8"))
    mapping=np.asarray(mapping_json["source_to_student_or_residual"],dtype=np.int64)
    if mapping.shape!=(WIDTH,) or int((mapping==ULTRA).sum())!=3106 or 1 in mapping:
        raise ValueError("Original BPM ID mapping invalid")
    if mapping[TEACHER_EOT]!=0:
        raise ValueError("Teacher EOS did not map to Ultra EOS0")
    decoder=glyph_to_byte()
    sbytes={int(i):bytes_of(t,decoder) for t,i in src["model"]["vocab"].items()}
    ubytes={int(i):bytes_of(t,decoder) for t,i in stu["model"]["vocab"].items() if int(i)>1}
    teacher_added={int(x["id"]) for x in src["added_tokens"]}
    inbound=np.bincount(mapping,minlength=ULTRA+1)
    unreachable=[int(i) for i in range(2,ULTRA) if inbound[i]==0]
    if len(unreachable)!=49:
        raise ValueError("Unreachable Ultra ID count changed")
    original_projection=json.loads(PROJ.read_text(encoding="utf8"))
    if len(original_projection["records"])!=ROWS*3*3:
        raise ValueError("V12 GPU projection receipt incomplete")
    gpu1={(r["model"],int(r["row"])):r for r in original_projection["records"]
          if abs(r["temperature"]-1.0)<1e-6}
    if len(gpu1)!=ROWS*3:
        raise ValueError("V12 GPU projection 1.0 rows incomplete")
    native_events=np.fromfile(INDEX/"lfm-post-byte-events.u16",dtype="<u2")
    if native_events.shape!=(WIDTH,) or native_events.max()!=257 or native_events[TEACHER_EOT]!=256:
        raise ValueError("Invalid original byte-event map")
    record_rows=[]
    by_class=Counter()
    by_group=defaultdict(list)
    total_error=0.0
    cuda_diff=0.0
    for model,path in FILES.items():
        matrix=read_logits(path)
        for j,(context,row) in enumerate(flat):
            teacher_gold=int(row["source_native_gold_id"])
            stu_gold=int(row["student_native_gold_id"])
            native=float(np.exp(float(matrix[j][teacher_gold]))) if 0<=teacher_gold<WIDTH else None
            source_bytes=sbytes.get(teacher_gold)
            student_bytes=ubytes.get(stu_gold)
            selected=bool(mask[j])
            if selected and (teacher_gold<0 or teacher_gold>=WIDTH or stu_gold<=1 or stu_gold>=ULTRA or
                             row.get("loss_family")!="first_byte" or row.get("scoring_eligible") is not True):
                raise ValueError("Qualified C1 source row is invalid")
            x=np.asarray(matrix[j],dtype=np.float64)
            if not np.isfinite(x).all() or x.max()>0.001:
                raise ValueError("Invalid full native log probability")
            p=np.exp(x)
            mass=float(p.sum())
            total_error=max(total_error,abs(mass-1))
            if abs(mass-1)>5e-5:
                raise ValueError("Full 128K normalized mass changed")
            projected=np.bincount(mapping,weights=p,minlength=ULTRA+1)
            if abs(float(projected.sum())-mass)>1e-8 or projected[1]!=0:
                raise ValueError("First-hop mass/PAD violation")
            residual=float(projected[-1]/mass)
            rest=mass-projected[-1]
            conditional=projected[:ULTRA]/rest
            gprob=float(conditional[stu_gold]) if 0<=stu_gold<ULTRA else None
            g_rank=int(1+int((conditional>conditional[stu_gold]).sum())) if gprob is not None else None
            direct_id=int(mapping[teacher_gold]) if 0<=teacher_gold<WIDTH else ULTRA
            equal=direct_id==stu_gold
            relation=prefix_class(source_bytes,student_bytes,direct_id)
            source_class=("teacher_native_EOT" if teacher_gold==TEACHER_EOT else
                          "other_teacher_special" if teacher_gold in teacher_added else
                          "source_ordinary" if source_bytes is not None else "source_unrepresented_hole")
            orig=gpu1[(model,j)]
            if abs(orig["residual"]-residual)>5e-6:
                raise ValueError("GPU V12 versus CPU full-mass residual mismatch")
            gpu_byte=np.asarray(orig["byte_event_probabilities"],dtype=np.float64)
            cpu_byte=np.bincount(native_events,weights=p,minlength=258)/mass
            d=float(np.max(np.abs(gpu_byte-cpu_byte)))
            cuda_diff=max(cuda_diff,d)
            if d>1e-5:
                raise ValueError("GPU V12 versus CPU 258-event projection mismatch")
            row_key=hashlib.sha256(
                (context["sample_id"]+":"+str(row["teacher_logits_index"])+":"+
                 str(row["student_position"])).encode("utf8")).hexdigest()
            out={
                "row_key_sha256":row_key, "row_index":j,
                "source_family":context["source_family"],
                "loss_family":row["loss_family"],
                "original_eligibility_mask":int(mask[j]),
                "assistant_byte_prefix_length":int(row["assistant_byte_prefix_length"]),
                "visible_prefix_verified":bool(row["source_visible_byte_prefix_verified"]),
                "teacher_native_gold_id":teacher_gold,"ultra_gold_id":stu_gold,
                "teacher_native_gold_class":source_class,
                "teacher_gold_decoded_byte_length":len(source_bytes) if source_bytes is not None else None,
                "ultra_gold_decoded_byte_length":len(student_bytes) if student_bytes is not None else None,
                "source_gold_bytes_class":byte_class(source_bytes),
                "ultra_gold_bytes_class":byte_class(student_bytes),
                "source_gold_piece_begins_ascii_whitespace":bool(source_bytes and source_bytes[0] in WHITESPACE),
                "source_gold_piece_ends_ascii_whitespace":bool(source_bytes and source_bytes[-1] in WHITESPACE),
                "ultra_gold_piece_begins_ascii_whitespace":bool(student_bytes and student_bytes[0] in WHITESPACE),
                "ultra_gold_piece_ends_ascii_whitespace":bool(student_bytes and student_bytes[-1] in WHITESPACE),
                "surrounding_context_whitespace_flags_available":False,
                "gold_byte_relation":relation,
                "firsthop_direct_mapping_gold_id":direct_id if direct_id!=ULTRA else None,
                "firsthop_gold_matches_ultra_gold":equal,
                "model":model,"temperature":1.0,
                "fully_normalized_native_mass":mass,
                "native_gold_probability":native,
                "projected_gold_probability_conditional":gprob,
                "projected_gold_rank":g_rank,
                "explicit_residual_mass":residual,
                "source_cuda_byte_mass_max_error":d,
                "student_pad_mass":float(conditional[1]),
                "scoring_only_not_training":True
            }
            record_rows.append(out)
            if selected:
                by_class[(model,"direct" if equal else "mismatch",relation)]+=1
                by_group[(model,context["source_family"],"direct" if equal else "mismatch")].append(out)
    if total_error>5e-5:
        raise ValueError("Mass sanity failed")
    for model in FILES:
        selected=[r for r in record_rows if r["model"]==model and r["original_eligibility_mask"]]
        matches=sum(r["firsthop_gold_matches_ultra_gold"] for r in selected)
        if len(selected)!=606 or matches!=582:
            raise ValueError("Frozen published gold match count not replicated: "+model+":"+str(matches))
    unreach_summary=Counter()
    for i in unreachable:
        data=ubytes.get(i)
        if data is None:
            raise ValueError("Unreachable normal student piece missing")
        unreach_summary[("ASCII" if data.isascii() else "high_byte", "leading_space" if data[0] in WHITESPACE else "nonspace")]+=1
    aggregates={}
    for model in FILES:
        selected=[r for r in record_rows if r["model"]==model and r["original_eligibility_mask"]]
        matches=[r for r in selected if r["firsthop_gold_matches_ultra_gold"]]
        mismatches=[r for r in selected if not r["firsthop_gold_matches_ultra_gold"]]
        group_summary={}
        for group in {r["source_family"] for r in selected}:
            g=[r for r in selected if r["source_family"]==group]
            group_summary[group]={"count":len(g),"direct_matches":sum(x["firsthop_gold_matches_ultra_gold"] for x in g),
               "mismatches":sum(not x["firsthop_gold_matches_ultra_gold"] for x in g)}
        aggregates[model]={
            "source_scoped_rows":ROWS, "qualified_first_byte":606,
            "direct_matches":len(matches), "mismatch_count":len(mismatches),
            "direct_match_fraction":len(matches)/606,
            "mismatch_relation_classes":dict(Counter(x["gold_byte_relation"] for x in mismatches)),
            "mismatch_source_piece_whitespace_flags":{
                "beginning":sum(x["source_gold_piece_begins_ascii_whitespace"] for x in mismatches),
                "ending":sum(x["source_gold_piece_ends_ascii_whitespace"] for x in mismatches)},
            "mismatch_ultra_gold_whitespace_flags":{
                "beginning":sum(x["ultra_gold_piece_begins_ascii_whitespace"] for x in mismatches),
                "ending":sum(x["ultra_gold_piece_ends_ascii_whitespace"] for x in mismatches)},
            "by_source_family":group_summary,
            "qualified_residual_gt_0_005":sum(x["explicit_residual_mass"]>0.005 for x in selected),
            "gold_bpm_probability_below_1e_6":sum(x["projected_gold_probability_conditional"]<1e-6 for x in selected),
            "gold_rank_le_32":sum(x["projected_gold_rank"]<=32 for x in selected),
            "conditional_gold_prob_median":float(np.median([x["projected_gold_probability_conditional"] for x in selected])),
        }
    return record_rows,{
        "schema":"tensor64-real-C1-660x128K-per-position-goldmap-strata-v1",
        "source_scoping":"C1 scoring ONLY, production student training false, not globally disjoint",
        "do_not_publish_per_position_rows":True,
        "teacher_EOT_native_id":TEACHER_EOT,
        "student_document_EOS_id":0,
        "student_PAD_id":1,
        "full_native_128K_normalized":True,
        "firsthop_method":"approximate source-token to Ultra longest-byte-prefix; NOT exact multi-teacher-token completion",
        "source_files_sha256":{str(k):v for k,v in PINS.items()},
        "frozen_mask_selected_rows":606,
        "original_source_rows":ROWS,
        "unreachable_Ultra_ordinary_ids":len(unreachable),
        "unreachable_classes":{"/".join(k):v for k,v in unreach_summary.items()},
        "gpu_V12_reference_sha256":PINS[PROJ],
        "max_source_full_mass_error":total_error,
        "max_CPU_v_GPU_firstbyte_event_abs_error":cuda_diff,
        "aggregate":aggregates,
        "remaining_blockers":[
             "No surrounding-context whitespace flags were available in binary/row receipts; only decoded teacher/student GOLD token bytes classified",
             "This audits static first-hop not exact multi-token completion",
             "These C1 rows remain scoring-only, have source and rights contamination residuals",
             "24 gold mismatches and 49 unreachable IDs do not establish student quality without a clean equal-budget training study",
        ],
        "student_checkpoint_modified":False,
        "new_GPU_used":False,
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    per=args.out/"UNCLEAN_C1_PRIVATE_GOLDMAP_ROWS_V1.jsonl"
    summary=args.out/"UNCLEAN_C1_AGGREGATE_STRATA_V1.json"
    if per.exists() or summary.exists():
        raise FileExistsError("Output is create-only, preserve earlier source evidence")
    rows,report=audit_source()
    with per.open("x",encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r,sort_keys=True,allow_nan=False)+"\n")
    report["private_row_file_sha256"]=sha(per)
    report["private_row_count"]=len(rows)
    with summary.open("x",encoding="utf8") as f:
        json.dump(report,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    if json.loads(summary.read_text(encoding="utf8"))!=report:
        raise IOError("Output readback drift")
    print("C1_GOLDMAP_STRATA_OK",json.dumps({
        "aggregate_sha256":sha(summary),
        "private_rows_sha256":sha(per),
        "rows":len(rows),
        "aggregate":report["aggregate"],
        "unreachable":report["unreachable_Ultra_ordinary_ids"],
        "max_source_mass_error":report["max_source_full_mass_error"],
        "max_gpu_cpu_byte_error":report["max_CPU_v_GPU_firstbyte_event_abs_error"],
    },sort_keys=True))


if __name__=="__main__":
    main()
