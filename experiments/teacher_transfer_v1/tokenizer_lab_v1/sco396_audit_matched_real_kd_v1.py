#!/usr/bin/env python3
"""Independent CPU audit of four REAL source TRAIN Mellum heads and paired GPU2 CE/KD.

No CUDA or source inference, original arrays/weights remain private; every
98,304 class for four scored TRAIN positions is checked against source native
ByteLevel BPE with independently recomputed next-byte/EOT mass and its shared
selected student BPE prompt decode. Confirm private immutable matched model
checkpoints, identical initial weights/source-byte budgets, 4 actual positive
teacher KD doses. No claim of semantic test-set decontamination or N64 quality.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct

WIDTH=98304
STUDENT=16384
TEACHER_SHA="58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a"
STUDENT_SHA="cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582"
MAP_SHA="ecf65ca251191d1f1278f79f0bdca5a7bff224f8017d69df6be311b1b7b4e0c4"

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):h.update(b)
    return h.hexdigest()

def byte_inverse():
    ordered=list(range(33,127))+list(range(161,173))+list(range(174,256))
    missing=[i for i in range(256) if i not in ordered]
    inverse={chr(i):i for i in ordered}
    inverse.update({chr(256+j):v for j,v in enumerate(missing)})
    if len(inverse)!=256 or set(inverse.values())!=set(range(256)):
        raise RuntimeError("Source independent ByteLevel inverse not bijective")
    return inverse

def derive_source_byte_ids(native):
    inv=byte_inverse()
    vocab=native["model"]["vocab"]
    if len(vocab)!=WIDTH or native["model"]["type"]!="BPE":
        raise RuntimeError("Teacher original source head/vocab width mismatch")
    row=[None]*WIDTH
    controls={int(t["id"]):t["content"] for t in native.get("added_tokens",[]) if t.get("special")}
    if controls.get(27)!="<|im_start|>" or controls.get(28)!="<|im_end|>" or controls.get(0)!="<|endoftext|>":
        raise RuntimeError("True source native chat controls 27/28/0 mismatch")
    for glyph,i in vocab.items():
        if not 0<=i<WIDTH or row[i] is not None:
            raise RuntimeError("Duplicate source native ID")
        if i==28: row[i]=256
        elif i in controls:row[i]=257
        else:
            try:source=bytes(inv[c] for c in glyph)
            except KeyError:raise RuntimeError("Source original token non-ByteLevel")
            if not source:raise RuntimeError("Empty source original token")
            row[i]=source[0]
    if any(v is None for v in row):
        raise RuntimeError("Missing source native token ID")
    return row

def check_native_raw_head(path,expected_sha,source_first):
    if sha(path)!=expected_sha:
        raise RuntimeError("Original real full teacher head SHA changed")
    doc=json.loads(path.read_text(encoding="utf-8"))
    elems=doc["completion_probabilities"][0]["top_logprobs"]
    if len(elems)!=WIDTH:
        raise RuntimeError("Native model head was truncated")
    seen=bytearray(WIDTH)
    mass=[0.0]*258
    for obj in elems:
        i=obj["id"]
        lp=float(obj["logprob"])
        if (type(i) is not int or not 0<=i<WIDTH or
            seen[i] or not math.isfinite(lp) or lp>1e-5):
            raise RuntimeError("Duplicate, missing, or malformed source token logprob")
        seen[i]=1
        mass[source_first[i]]+=math.exp(lp) if lp>-745 else 0.
    if not all(seen):
        raise RuntimeError("Original complete source head missing ID")
    total=math.fsum(mass)
    if abs(total-1)>2e-4:
        raise RuntimeError("Original teacher serialized full-head mass not approximately 1")
    q=[x/total for x in mass]
    if abs(math.fsum(q)-1)>2e-6:
        raise RuntimeError("Normalized full source head not conserved")
    return total,q

def audit(args):
    if args.out.exists():
        raise FileExistsError("Independent matched audit output must be create-only")
    if sha(args.teacher_tokenizer)!=TEACHER_SHA or sha(args.student_tokenizer)!=STUDENT_SHA or sha(args.map)!=MAP_SHA:
        raise RuntimeError("Source/student original tokenizer/map SHA drift")
    src_first=derive_source_byte_ids(json.loads(args.teacher_tokenizer.read_text(encoding="utf-8")))
    from tokenizers import Tokenizer
    student=Tokenizer.from_file(str(args.student_tokenizer))
    if student.get_vocab_size(with_added_tokens=True)!=STUDENT:
        raise RuntimeError("Student BPE not exact native 16K")
    full=json.loads(args.teacher_summary.read_text(encoding="utf-8"))
    score=json.loads(args.teacher_private.read_text(encoding="utf-8"))
    matched=json.loads(args.matched.read_text(encoding="utf-8"))
    if (full.get("private_train_teacher_events_SHA256")!=sha(args.teacher_private) or
        matched.get("teacher_source_training_events_SHA256")!=sha(args.teacher_private) or
        full.get("source_selected_train_count")!=4 or
        not full.get("gpu_all_layers_offloaded") or
        full.get("cpu_model_weight_buffer_mib",1)>0.1):
        raise RuntimeError("Source-pinned original GPU1 input/head/residency receipts mismatch")
    if len(score.get("train",[]))!=4 or len(score.get("inner_dev",[]))!=4:
        raise RuntimeError("Source TRAIN / INNER_DEV 4-and-4 width mismatch")
    if matched.get("schema")!="sco396-matched-CE-vs-source-aligned-real-Mellum-258-byte-KD-v1":
        raise RuntimeError("Matched GPU2 CE/KD original result schema incorrect")
    if matched["model_initial_weights_original_checkpoint_SHA256"]!=sha(
         args.matched.parent/"IDENTICAL_INITIAL_MODEL_PRIVATE.pt"):
        raise RuntimeError("Both arms source model initial checkpoint hash drift")
    arms=matched["arms"]
    if (set(arms)!={"ce_only","ce_plus_real_KD"} or
        arms["ce_only"]["positive_real_teacher_KD_updates"]!=0 or
        arms["ce_plus_real_KD"]["positive_real_teacher_KD_updates"]!=4 or
        arms["ce_only"]["same_initial_reference_SHA256"]!=arms["ce_plus_real_KD"]["same_initial_reference_SHA256"]):
        raise RuntimeError("Actual matched source real KD dose / initial-state contract failed")
    ckchecks={}
    for name in arms:
        ck=args.matched.parent/(name.upper()+"_PRIVATE_STUDENT.pt")
        value=sha(ck)
        if value!=arms[name]["private_model_checkpoint_SHA256"]:
            raise RuntimeError("Original CE or KD private trained checkpoint SHA drift")
        ckchecks[name]={"sha256":value,"bytes":ck.stat().st_size}
    if ckchecks["ce_only"]["sha256"]==ckchecks["ce_plus_real_KD"]["sha256"]:
        raise RuntimeError("Real KD gradients did not distinguish trained model checkpoints")
    scored=[]
    family_train=Counter()
    first_bytes_positive=0
    worst=0.
    for r in score["train"]:
        ident=r["sample_id"]
        target=next((s for s in full["scored"] if s["sample_id"]==ident),None)
        if target is None or target["source_raw_native_head_JSON_SHA256"]!=r["source_original_native_head_SHA256"]:
            raise RuntimeError("Source original scored fullhead SHA mismatch")
        prompt=r["teacher_official_prompt"]
        answer=r["answer"]
        if (not prompt.startswith("<|im_start|>user\n") or
            not prompt.endswith("<|im_start|>assistant\n") or
            answer in prompt or r["role"]!="TRAIN" or
            hashlib.sha256((r["user"]+"\0"+answer).encode()).hexdigest()!=r["digest"]):
            raise RuntimeError("Source role/input/answer leak validation failed")
        enc=student.encode(prompt,add_special_tokens=False).ids
        aids=student.encode(answer,add_special_tokens=False).ids
        if (any(not 2<=v<STUDENT for v in enc+aids) or
            student.decode(enc,skip_special_tokens=False)!=prompt or
            student.decode(enc+aids,skip_special_tokens=False)!=prompt+answer):
            raise RuntimeError("Exact visible assistant prefix / student byte-representation failed")
        al=r["alignment"]
        if (not al["exact_teacher_student_visible_prefix_bytes"] or
            al["student_dedicated_role_control_semantics_qualified"] or
            al["teacher_native_role_start27_count"]<2 or
            al["teacher_native_role_end28_count"]<1 or
            hashlib.sha256(prompt.encode()).hexdigest()!=al["teacher_prompt_raw_byte_sha256"]):
            raise RuntimeError("Original source native 27/28 role marks not validated")
        p=args.teacher_private.parent/(ident+"_COMPLETE_NATIVE_HEAD_PRIVATE.json")
        total,q=check_native_raw_head(p,r["source_original_native_head_SHA256"],src_first)
        expected=r["teacher_258_normalized"]
        if len(expected)!=258:
            raise RuntimeError("Original teacher stored 258 event wrong")
        delta=max(abs(x-y) for x,y in zip(q,expected))
        worst=max(worst,delta)
        if delta>1e-8:
            raise RuntimeError(f"Independent fullhead byte EOT projection differs: {delta}")
        first=answer.encode("utf-8")[0]
        if q[first]<=0 or q[256]+q[257]>=.05:
            raise RuntimeError("Invalid actual first answer byte KD eligibility")
        first_bytes_positive+=int(q[first]>0)
        family_train[r["source"]]+=1
        scored.append({
           "sample":ident,"source":r["source"],
           "original_raw_head_SHA256":sha(p),
           "original_real_mass":total,
           "independent_258_max_abs_error":delta,
           "real_first_answer_byte_probability":q[first],
           "teacher_native_EOT28_mass":q[256],
           "original_visible_prefix_equal":True,
           "original_source_special_role_ID27_and_EOT28_valid":True,
           "student_role_markers_still_ordinary_bytes":True,
        })
    if set(family_train)!={"smol-magpie-ultra-short","smol-contraints"}:
        raise RuntimeError("TRAIN is not original source-family separated")
    if {r["source"] for r in score["inner_dev"]}!={"openhermes-50k"}:
        raise RuntimeError("Original source family INNER_DEV changed")
    e=arms["ce_only"]
    kd=arms["ce_plus_real_KD"]
    if (e["source_raw_bytes_per_arm"]!=kd["source_raw_bytes_per_arm"] or
        e["source_raw_bytes_per_arm"]!=sum(len(x["answer"].encode("utf-8")) for x in score["train"]) or
        e["source_prompt_raw_bytes_per_arm"]!=kd["source_prompt_raw_bytes_per_arm"] or
        e["same_source_row_order_SHA256"]!=kd["same_source_row_order_SHA256"] or
        e["before_dev"]!=kd["before_dev"] or
        e["before_train_probe"]!=kd["before_train_probe"] or
        len(e["training_step_receipts"])!=4 or
        len(kd["training_step_receipts"])!=4):
        raise RuntimeError("Original matched CE/KD raw byte/compute/initial dev contract invalid")
    report={
        "schema":"sco396-independent-real-train-fullhead-and-matched-CE-KD-CPU-audit-v1",
        "source_teacher_summary_sha256":sha(args.teacher_summary),
        "source_teacher_private_sha256":sha(args.teacher_private),
        "source_teacher_original_tokenizer_SHA256":TEACHER_SHA,
        "source_student_original_tokenizer_SHA256":STUDENT_SHA,
        "source_student_ID_firstbyte_map_SHA256":MAP_SHA,
        "matched_GPU2_original_result_sha256":sha(args.matched),
        "matched_initial_model_SHA256":matched["model_initial_weights_original_checkpoint_SHA256"],
        "matched_arm_private_checkpoint_hashes":ckchecks,
        "teacher_original_train_fullhead_source_rows_verified":len(scored),
        "teacher_fullhead_source_classes_each":WIDTH,
        "teacher_258_byte_EOT_residual_mass_all_rows_independently_computed":True,
        "max_teacher_event258_abs_difference":worst,
        "actual_train_next_byte_positions_qualified":first_bytes_positive,
        "teacher_controls_source_native_start27_end28_verified":True,
        "student_visible_prefix_exact_UTF8_verified":True,
        "student_special_role_token_semantics_NOT_equivalent":True,
        "matched_same_initial_source_bytes_order_steps_and_intended_compute":True,
        "matched_positive_dose_KD_arm":4,
        "matched_positive_dose_CE_arm":0,
        "same_initial_inner_dev_nats":e["before_dev"]["nats_per_supervised_student_token"],
        "after_CE_inner_dev_nats":e["after_dev"]["nats_per_supervised_student_token"],
        "after_real_KD_inner_dev_nats":kd["after_dev"]["nats_per_supervised_student_token"],
        "KD_minus_CE_after_inner_dev_nats":kd["after_dev"]["nats_per_supervised_student_token"]-
            e["after_dev"]["nats_per_supervised_student_token"],
        "no_independent_semantic_test_lockbox_certified":True,
        "no_independent_BF16_vs_Q8_quant_fidelity":True,
        "no_exact_general_multi_native_token_student_KD":True,
        "no_GPU_in_this_cpu_audit":True,
        "original_fullhead_and_training_outputs_unchanged":True,
        "source_scored":scored,
    }
    args.out.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print("SCO396_INDEPENDENT_MATCHED_REAL_KD_OK",json.dumps({
        "actual_real_fullhead_source_rows":len(scored),
        "max_258_event_mass_diff":worst,
        "same_initial":True,
        "real_KD_dose":4,
        "original_answer_bytes":e["source_raw_bytes_per_arm"],
        "CE_final_nats":report["after_CE_inner_dev_nats"],
        "KD_final_nats":report["after_real_KD_inner_dev_nats"],
        "receipt_SHA256":sha(args.out),
    },sort_keys=True))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--teacher-tokenizer",type=Path,required=True)
    p.add_argument("--student-tokenizer",type=Path,required=True)
    p.add_argument("--map",type=Path,required=True)
    p.add_argument("--teacher-summary",type=Path,required=True)
    p.add_argument("--teacher-private",type=Path,required=True)
    p.add_argument("--matched",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    audit(p.parse_args())
if __name__=="__main__":main()
