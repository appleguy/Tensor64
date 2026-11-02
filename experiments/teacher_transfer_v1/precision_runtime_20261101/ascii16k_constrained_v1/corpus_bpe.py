"""Train one design-role-only ASCII BPE control on WRX CPU, evaluate once.

The 146 diagnostic records are unseen by tokenizer training but are still
TRAIN-role data, NOT source-family-disjoint or student quality evidence.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

import run as ref

OUT = ref.OUT
MODEL = OUT / "CORPUS_BPE_ASCII16K_UNTRAINED.tokenizer.json"
REPORT = OUT / "CORPUS_BPE_ASCII16K_COMPARISON_V1.json"
UNICODE_FIXTURES = ["e\u0301", "\u00e9", "\u6771\u4eac", "\U0001f680",
                    "ma\u00f1ana", "a\nb\r\nc", "A\x00B", "https://x.y/?a=%2B"]


def train_design_only(docs):
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=16384, min_frequency=1, show_progress=False,
        special_tokens=[ref.EOS, ref.PAD],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    design = [r["text"] for r in docs if r["diagnostic_split"]=="design"]
    if len(design)!=567 or any(not s.isascii() for s in design):
        raise ValueError("Design role or source changed")
    tok.train_from_iterator(iter(design), trainer=trainer, length=len(design))
    return tok


def structural_audit(tok):
    child = json.loads(tok.to_str())
    v = child["model"]["vocab"]
    retained = child["model"]["merges"]
    selected = set(v) - {ref.EOS, ref.PAD}
    ref.validate_child(child, retained, selected)
    if child.get("normalizer") is not None or child["model"].get("ignore_merges") is not False:
        raise ValueError("Corpus BPE normalizer and merge flags drift")
    for glyph in selected:
        b=ref.piece_bytes(glyph)
        if len(b)>1 and any(x>=128 for x in b):
            raise ValueError("Non-ASCII learned piece")
    for x in UNICODE_FIXTURES:
        ref.encode_exact(tok,child,x)
    if len(selected)!=16382 or len(retained)!=16126:
        raise ValueError("Exact 16K teacher-comparable budget not reached")
    return child


def eval_against_teachers(docs, tok, child):
    ordinary=ref.ordinary_vocab_bytes(child)
    student=[ref.encode_exact(tok,child,x["text"]) for x in docs]
    orig=Tokenizer.from_file(str(ref.ULTRA))
    ultra_doc=json.loads(ref.ULTRA.read_text(encoding="utf-8"))
    ultra_pieces=ref.ordinary_vocab_bytes(ultra_doc)
    controls=[ref.encode_exact(orig,ultra_doc,x["text"]) for x in docs]
    report={}
    for name in ("Nemotron","LFM25","QwenGroot","Ling"):
        path,digest=ref.EXPECTED[name]
        if ref.sha(path)!=digest:
            raise ValueError("Source teacher drift: "+name)
        parent=json.loads(path.read_text(encoding="utf-8"))
        teacher=Tokenizer.from_file(str(path))
        observed=[ref.encode_exact(teacher,parent,x["text"]) for x in docs]
        rows=[]
        refrows=[]
        for i,r in enumerate(docs):
            teacherp=observed[i]
            studentp=student[i]
            ultr=controls[i]
            rows.append({"split":r["diagnostic_split"],"bytes":len(r["text"]),
                         "s":len(studentp),"t":len(teacherp),
                         "a":len(ref.endpoints(studentp)&ref.endpoints(teacherp)),
                         "o":sum(p in ordinary for p in teacherp)})
            refrows.append({"split":r["diagnostic_split"],"bytes":len(r["text"]),
                            "s":len(ultr),"t":len(teacherp),
                            "a":len(ref.endpoints(ultr)&ref.endpoints(teacherp)),
                            "o":sum(p in ultra_pieces for p in teacherp)})
        report[name]={}
        for group in ("all","design","holdout"):
            v=ref.metric(rows,group)
            u=ref.metric(refrows,group)
            v["Ultra_control_C_s"]=u["student_boundary_coverage"]
            v["Ultra_control_bytes_per_token"]=u["bytes_per_student_token"]
            v["coverage_delta_vs_Ultra"]=v["student_boundary_coverage"]-u["student_boundary_coverage"]
            if group in ("all","holdout"):
                v["paired_boot95_coverage_delta_vs_Ultra"]=ref.paired_ci(rows,refrows,group)
            report[name][group]=v
        report[name]["ordinary_vocab_overlap"]=len(ordinary&ref.ordinary_vocab_bytes(parent))/len(ordinary)
    return report


def main():
    if MODEL.exists() or REPORT.exists():
        raise FileExistsError("Versioned write-once artifacts already exist")
    if ref.sha(ref.CORPUS)!=ref.CORPUS_HASH or ref.sha(ref.ULTRA)!=ref.EXPECTED["Ultra16K"][1]:
        raise ValueError("Data or Ultra control source hash changed")
    docs=[json.loads(line) for line in ref.CORPUS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(docs)!=713 or sum(x["diagnostic_split"]=="design" for x in docs)!=567 or sum(x["diagnostic_split"]=="holdout" for x in docs)!=146:
        raise ValueError("Frozen document counts changed")
    if any(x["source_role"]!="train" or not x["text"].isascii() for x in docs):
        raise ValueError("New/invalid role in ASCII source")
    tok=train_design_only(docs)
    child=structural_audit(tok)
    scores=eval_against_teachers(docs,tok,child)
    with MODEL.open("x",encoding="utf-8") as f:
        json.dump(child,f,ensure_ascii=False,sort_keys=True)
        f.write("\n")
    disk=Tokenizer.from_file(str(MODEL))
    if disk.get_vocab_size(with_added_tokens=True)!=16384:
        raise ValueError("Post-save vocab count mismatch")
    for x in UNICODE_FIXTURES:
        ref.encode_exact(disk,child,x)
    summary={
        "schema":"tensor64-design-trained-ASCII16k-BPE-control-v1",
        "host":"WRX80","GPU_used":False,"student_trained":False,
        "source_role":"train","train_design_docs":567,"diagnostic_docs":146,
        "diagnostic_is_source_disjoint":False,
        "design_source_sha256":ref.CORPUS_HASH,
        "original_ultra_sha256":ref.EXPECTED["Ultra16K"][1],
        "tokenizer_sha256":ref.sha(MODEL),
        "budget":{"total":16384,"EOS0_PAD1":2,"base_byte_symbols":256,"ASCII_learned":16126},
        "byte_roundtrips_passed":{"train_role_ASCII_docs":713,"unicode_fixtures":len(UNICODE_FIXTURES)},
        "training":"HF Tokenizers BPE, min_frequency=1, ByteLevel, 567 design docs only",
        "studied_aggregation_only":True,
        "teacher_scoring_theorem_ordered_prefix":False,
        "student_checkpoint_changed":False,
        "teacher_comparison":scores,
        "retention":"preserve source, generated candidate and aggregates through 2026-11-30",
    }
    with REPORT.open("x",encoding="utf-8") as f:
        json.dump(summary,f,ensure_ascii=False,sort_keys=True,indent=2)
        f.write("\n")
    if json.loads(REPORT.read_text(encoding="utf-8"))!=summary:
        raise ValueError("Output receipt readback drift")
    print("CORPUS_BPE_DONE",json.dumps({
        "candidate_SHA256":ref.sha(MODEL),"report_SHA256":ref.sha(REPORT),
        "comparisons":{name:{"all":{k:round(v,6) for k,v in vals["all"].items() if k in
             ("student_boundary_coverage","coverage_delta_vs_Ultra","bytes_per_student_token")},
          "diagnostic":{k:round(v,6) for k,v in vals["holdout"].items() if k in
             ("student_boundary_coverage","coverage_delta_vs_Ultra","bytes_per_student_token")}}
             for name,vals in scores.items()}},sort_keys=True))
if __name__=="__main__":
    main()
