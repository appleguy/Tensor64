"""Predeclared source-family ASCII 16K tokenizer experiment.

Private 22.9MB design + web-domain blocked and Wikipedia-family diagnostics.
Runs with the existing Mac private corpus venv (HF tokenizers/NumPy); only
private aggregates and candidate tokenizers written, no model training.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"ascii16k_constrained_v1"
sys.path.insert(0,str(PREVIOUS))
import run as existing

PRIVATE=Path("/Volumes/NVM/Tensor64-Private/working/training_panel")
PANEL=PRIVATE/"distillation_tokenizer_20261022/lineage_ascii_v2"
TEACHER=(PRIVATE/"distillation_tokenizer_20261022/teacher_landscape_20261023/downloads")
PATHS={
    "UltraControl": (PRIVATE/"ultra16k_native_20261030_v3/direct/tokenizer.json",
                     "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"),
    "Nemotron": (TEACHER/"nemotron-3.5-lightning-30B-A3B-Base/tokenizer.json",
                 "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"),
    "LFM25": (PRIVATE.parent/"teacher_instruction_transfer_20261101/lfm-post/tokenizer.json",
              "695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41"),
    "QwenGroot": (TEACHER/"qwen3.6-35B-A3B/tokenizer.json",
                  "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
}
LEGACY=PRIVATE/"distillation_tokenizer_20261022/ascii_only_diagnostics_20261101/ascii_only_train_role_713.jsonl"
LEGACY_SHA="d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00"
PANELS=("design","webdomain_diagnostic","wikipedia_diagnostic")
EVAL=("webdomain_diagnostic","wikipedia_diagnostic","legacy_713")
BOOTSTRAP_SEED=20261101
NBOOT=2000
UNICODE=("e\u0301","\u00e9","\u6771\u4eac","\U0001f680","ma\u00f1ana",
         "A\x00B","line1\nline2\r\nend","https://example.test/?x=%2B")
# Frozen BEFORE looking at the new results, is intentionally demanding.
RESEARCH_PRESELECTION_GATE={
    "all_independent_diagnostic_families_must_pass":True,
    "min_compression_ratio_vs_Ultra":1.00,
    "min_Cs_diff_each_teacher":-0.01,
    "contamination_and_rights_approval_required_for_GPU_training":True,
    "requires_new_embedding_or_verified_remap":True,
}


def read_panels():
    manpath=PANEL/"PANEL_MANIFEST_V2.json"
    actual=existing.sha(manpath)
    expected="b79f04891ceff6cb2f7ba589a06ae9705bde67eaa740b8d47f03dd16b75fd831"
    if actual!=expected:
        raise RuntimeError("Private frozen panel manifest SHA drift")
    man=json.loads(manpath.read_text(encoding="utf8"))
    if man["source_train_role_authorized"] is not False or man["semantic_disjoint_certified"] is not False:
        raise RuntimeError("Unexpected source role / semantic status")
    docs={}
    groups={}
    for role in PANELS:
        path=PANEL/(role+".jsonl")
        if existing.sha(path)!=man["panels"][role]["sha256"]:
            raise RuntimeError("Panel hash changed: "+role)
        rows=[json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]
        if len(rows)!=man["panels"][role]["documents"]:
            raise RuntimeError("Panel length changed: "+role)
        if any(x["source_role"]!="research_only_tokenizer" or x["diagnostic_split"]!=role
               or not x["text"].isascii() for x in rows):
            raise RuntimeError("Non-ASCII/invalid source role")
        groups[role]={x["source_group_hash"] for x in rows}
        docs[role]=[x["text"] for x in rows]
    for i,a in enumerate(PANELS):
        for b in PANELS[i+1:]:
            if groups[a]&groups[b]:
                raise RuntimeError("source group leakage across panels")
    if existing.sha(LEGACY)!=LEGACY_SHA:
        raise RuntimeError("Old 713 train-role source drift")
    old=[json.loads(s) for s in LEGACY.read_text(encoding="utf8").splitlines() if s.strip()]
    if len(old)!=713 or any(x["source_role"]!="train" or not x["text"].isascii() for x in old):
        raise RuntimeError("Historical role drift")
    docs["legacy_713"]=[x["text"] for x in old]
    return docs,man


def train_tokenizer(texts, name, teacher=None):
    tok=Tokenizer(models.BPE(unk_token=None))
    if teacher is None:
        tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=True)
    else:
        if teacher.normalizer is not None:
            raise ValueError("Teacher pretokenizer experiment requires zero normalizer")
        tok.pre_tokenizer=teacher.pre_tokenizer
    tok.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=16384,min_frequency=2,show_progress=False,
                               special_tokens=[existing.EOS,existing.PAD],
                               initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(iter(texts),trainer=trainer,length=len(texts))
    doc=json.loads(tok.to_str())
    selected=set(doc["model"]["vocab"])-{existing.EOS,existing.PAD}
    existing.validate_child(doc,doc["model"]["merges"],selected)
    if doc.get("normalizer") is not None:
        raise ValueError("New tokenizer must be byte-lossless under Unicode")
    for text in UNICODE:
        existing.encode_exact(tok,doc,text)
    for text in texts[:250]:
        existing.encode_exact(tok,doc,text)
    return tok,doc


def to_bytep(tok,doc,strings):
    return [existing.encode_exact(tok,doc,s) for s in strings]


def totals(pairs,source_pieces,ordinary,bytes_total):
    s=sum(len(x) for x in pairs)
    t=sum(len(y) for y in source_pieces)
    a=sum(len(existing.endpoints(x)&existing.endpoints(y))
          for x,y in zip(pairs,source_pieces))
    occ=sum(sum(p in ordinary for p in y) for y in source_pieces)
    return {
        "docs":len(pairs), "ASCII_bytes":bytes_total,
        "student_tokens":s, "teacher_tokens":t,
        "C_s":a/s, "C_t":a/t, "O_t":occ/t,
        "bytes_per_student":bytes_total/s,
        "teacher_tokens_per_student":t/s,
    }


def paired_bootstrap(lefts,rights,teachers):
    n=len(lefts)
    sa=np.array([len(x) for x in lefts],dtype=float)
    sb=np.array([len(y) for y in rights],dtype=float)
    al=np.array([len(existing.endpoints(a)&existing.endpoints(t))
                 for a,t in zip(lefts,teachers)],dtype=float)
    ar=np.array([len(existing.endpoints(b)&existing.endpoints(t))
                 for b,t in zip(rights,teachers)],dtype=float)
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    # batches limit allocation and avoid ever returning raw rows.
    vals=[]
    for _ in range(0,NBOOT,100):
        ii=rng.integers(0,n,size=(100,n))
        vals.extend((al[ii].sum(axis=1)/sa[ii].sum(axis=1)-
                     ar[ii].sum(axis=1)/sb[ii].sum(axis=1)).tolist())
    return [float(x) for x in np.percentile(vals,[2.5,97.5])]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    opts=ap.parse_args()
    if opts.out.exists():
        raise FileExistsError("Output directory already exists")
    started=time.monotonic()
    docs,manifest=read_panels()
    tok={}
    desc={}
    for name,(path,pin) in PATHS.items():
        if existing.sha(path)!=pin:
            raise RuntimeError("Original teacher/student tokenizer source drift: "+name)
        doc=json.loads(path.read_text(encoding="utf8"))
        t=Tokenizer.from_file(str(path))
        tok[name]=t
        desc[name]=doc
    # Candidates are frozen now, before any diagnostic tokenization.
    new={}
    specs={"BalancedBPE":None, "LFMPreTokBPE":"LFM25"}
    validation_error={}
    for name,reference in specs.items():
        try:
            teacher=tok[reference] if reference else None
            new[name]=train_tokenizer(docs["design"],name,teacher)
        except Exception as e:
            validation_error[name]={"error_type":type(e).__name__,
                                    "invalid":True}
    if not new:
        raise RuntimeError("No candidate tokenizer passed structural gates")
    all_tokens={**{name:(tok[name],desc[name]) for name in PATHS
                    if name=="UltraControl"}, **new}
    results={}
    candidate_sha={}
    for split in EVAL+("design",):
        strings=docs[split]
        bytes_total=sum(len(s) for s in strings)
        encoded={}
        for name,(tokenizer,doc) in all_tokens.items():
            encoded[name]=to_bytep(tokenizer,doc,strings)
        src_encoded={}
        for teacher in ("Nemotron","LFM25","QwenGroot"):
            src_encoded[teacher]=to_bytep(tok[teacher],desc[teacher],strings)
        per={}
        for name,(st,st_doc) in all_tokens.items():
            ordinary=existing.ordinary_vocab_bytes(st_doc)
            per[name]={}
            for teacher in src_encoded:
                observed=totals(encoded[name],src_encoded[teacher],ordinary,bytes_total)
                observed["ordinary_vocab_overlap"]=len(ordinary&existing.ordinary_vocab_bytes(desc[teacher]))/len(ordinary)
                if name!="UltraControl":
                    control=totals(encoded["UltraControl"],src_encoded[teacher],
                                   existing.ordinary_vocab_bytes(desc["UltraControl"]),bytes_total)
                    observed["C_s_delta_vs_Ultra"]=observed["C_s"]-control["C_s"]
                    observed["compression_ratio_vs_Ultra"]=(observed["bytes_per_student"]/control["bytes_per_student"])
                    if split!="design":
                        observed["paired_boot95_C_s_delta_vs_Ultra"]=paired_bootstrap(
                            encoded[name],encoded["UltraControl"],src_encoded[teacher])
                per[name][teacher]=observed
        results[split]={"docs":len(strings),"ASCII_bytes":bytes_total,
                        "per_candidate":per}
        # Keep runtime bounded; do not leak source text/ids in logs.
        print("EVAL_DONE",json.dumps({"split":split,"docs":len(strings),
              "bytes":bytes_total,
              "C_s":{k:{t:round(v["C_s"],5) for t,v in x.items()} for k,x in per.items()},
              "bpt":{k:round(v["Nemotron"]["bytes_per_student"],4) for k,v in per.items()}},sort_keys=True),flush=True)
    gate={}
    for name in new:
        failures=[]
        for split in ("webdomain_diagnostic","wikipedia_diagnostic"):
            for teacher,v in results[split]["per_candidate"][name].items():
                if v["compression_ratio_vs_Ultra"]<RESEARCH_PRESELECTION_GATE["min_compression_ratio_vs_Ultra"]:
                    failures.append(split+":compression")
                if v["C_s_delta_vs_Ultra"]<RESEARCH_PRESELECTION_GATE["min_Cs_diff_each_teacher"]:
                    failures.append(split+":"+teacher+":C_s")
        gate[name]={"structural_preselection":not failures,
                    "failed":sorted(set(failures)),
                    "GPU_training_permitted":False,
                    "reason":"research-only rights and contamination not certified"}
    # All data integrity and metrics checks passed before writing any artifact.
    old=os.umask(0o077)
    try:
        opts.out.mkdir(parents=True,mode=0o700)
    finally:
        os.umask(old)
    for name,(_,doc) in new.items():
        f=opts.out/(name+"_ASCII16K_UNTRAINED.tokenizer.json")
        with f.open("x",encoding="utf8") as stream:
            json.dump(doc,stream,ensure_ascii=False,sort_keys=True)
            stream.write("\n")
        if Tokenizer.from_file(str(f)).get_vocab_size(with_added_tokens=True)!=16384:
            raise RuntimeError("Post-serialization candidate ID drift")
        candidate_sha[name]=existing.sha(f)
    report={
        "schema":"tensor64-large-ascii16k-source-group-bounded-bpe-v2",
        "host":"Scotts-Mac-Pro.local",
        "reason_for_host":"Private source text could not be transferred to WRX; no GPU used",
        "private_panel_sha256":"b79f04891ceff6cb2f7ba589a06ae9705bde67eaa740b8d47f03dd16b75fd831",
        "source_diagnostics_are_model_quality_heldout":False,
        "source_rights_status":"private_research_only_release_unreviewed",
        "teacher_original_SHA256":{k:v[1] for k,v in PATHS.items()},
        "candidate_sha256":candidate_sha,
        "source_counts":{k:{"docs":len(v),"bytes":sum(map(len,v))} for k,v in docs.items()},
        "new_student_heads_are_untrained":True,
        "full_teacher_logits_used":False,
        "GPU_used":False,
        "candidate_specifications":{name:{"pretokenizer":("LFM2.5 original" if ref else "HF ByteLevel"),
                                  "source_train_role":"research-only design","source_vocabulary_size":16384,
                                  "EOS0_PAD1":True,"byte_bases":256,
                                  "ASCII_learned":16126,"min_frequency":2}
                                 for name,ref in specs.items()},
        "invalid_candidates":validation_error,
        "research_preselection_gate":RESEARCH_PRESELECTION_GATE,
        "gate_results":gate,
        "results":results,
        "paired_bootstrap_draws":NBOOT,
        "bootstrap_seed":BOOTSTRAP_SEED,
        "runtime_seconds":time.monotonic()-started,
        "no_raw_rows_or_token_ids_exported":True,
        "retention":"private artifacts through 2026-11-30; no automatic promotion",
    }
    target=opts.out/"LARGE_SOURCE_FAMILY_COMPARISON_V2.json"
    with target.open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2,sort_keys=True)
        f.write("\n")
    if json.loads(target.read_text(encoding="utf8"))!=report:
        raise ValueError("Report readback failed")
    print("LARGE_ASCII_RESULT",json.dumps({"receipt_SHA256":existing.sha(target),
          "candidate_SHA256":candidate_sha,"gate":gate,
          "invalid":validation_error,"seconds":round(time.monotonic()-started,2)},sort_keys=True),flush=True)
if __name__=="__main__":
    main()
