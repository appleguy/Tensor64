"""Compact read-only verification of the WRX source-pinned tokenizer receipts."""
import json
from pathlib import Path
import run as ref

p1=ref.OUT/"COMPARISON_ASCII16K_V1.json"
p2=ref.OUT/"CORPUS_BPE_ASCII16K_COMPARISON_V1.json"
r1=json.loads(p1.read_text(encoding="utf-8"))
r2=json.loads(p2.read_text(encoding="utf-8"))
assert r1["source_sha256"]==r2["design_source_sha256"]==ref.CORPUS_HASH
assert r1["source_doc_count"]==713 and r2["train_design_docs"]==567 and r2["diagnostic_docs"]==146
print("RECEIPTS", ref.sha(p1),ref.sha(p2),sep=" | ")
for name,digest in r1["candidate_tokenizer_sha256"].items():
    f=ref.OUT/(name+"_ASCII16K_UNTRAINED.tokenizer.json")
    assert ref.sha(f)==digest
    meta=r1["results"][name]["construction"]
    print("AUDIT",name,"SHA",digest[:16],"first_banned_merge",meta["first_forbidden_merge_rank"],
          "ignore_merges",meta["ignore_merges"],
          "normalizer_modified",not meta["normalizer_identical_to_teacher"])
f=ref.OUT/"CORPUS_BPE_ASCII16K_UNTRAINED.tokenizer.json"
assert ref.sha(f)==r2["tokenizer_sha256"]
print("AUDIT", "CorpusBPE", "SHA",ref.sha(f)[:16],"train_docs",567)
for teacher in ("Nemotron","LFM25","QwenGroot","Ling"):
    control=r1["results"]["UltraControl"]["teachers"][teacher]
    corpus=r2["teacher_comparison"][teacher]
    print("TEACHER",teacher)
    for split in ("design","holdout","all"):
        u=control[split]
        c=corpus[split]
        print(" ",split,"Ultra_Cs",round(u["student_boundary_coverage"],5),
              "BPE_Cs",round(c["student_boundary_coverage"],5),
              "Delta",round(c["coverage_delta_vs_Ultra"],5),
              "BPE_bpt",round(c["bytes_per_student_token"],4),
              "Ultra_bpt",round(u["bytes_per_student_token"],4),
              "Delta_CI", [round(x,5) for x in c.get("paired_boot95_coverage_delta_vs_Ultra",[])])
    source=r1["results"][teacher]["teachers"][teacher]
    print(" ", "teacher_prune_heldout_Cs",round(source["holdout"]["student_boundary_coverage"],5),
          "teacher_prune_heldout_bpt",round(source["holdout"]["bytes_per_student_token"],4))
print("READBACK_OK")
