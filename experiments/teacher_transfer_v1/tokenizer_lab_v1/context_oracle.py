#!/usr/bin/env python3
"""Xing native SentencePiece dummy-prefix contextual surface audit, CPU only.

No original text, per-ID details, student weights, or logits in output.
"""
from __future__ import annotations
import argparse,json
from collections import Counter
from pathlib import Path
import geometry as g

BASE=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022")
SOURCE=BASE/"teacher_expansion_20261102/Xing4.0-29B-A4B/tokenizer.model"
SOURCE_SHA="fdcbbfdf8655a2e8b8a9fe478de0e9347e857c9b043f9752d04ed660286c3ac5"
RESEARCH=BASE/"ascii_only_diagnostics_20261101/ascii_only_train_role_713.jsonl"
RESEARCH_SHA="d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00"
def main():
    import sentencepiece as spm
    if g.sha256_file(SOURCE)!=SOURCE_SHA or g.sha256_file(RESEARCH)!=RESEARCH_SHA:
        raise ValueError("Original source/tokenizer hash mismatch")
    spec=json.loads(Path(__file__).with_name("sources.json").read_text())["models"]["Xing4"]
    ordinary=dict(g.sentencepiece_native_ordinary(spec,SOURCE))
    sp=spm.SentencePieceProcessor(model_file=str(SOURCE))
    counts=Counter()
    for line in RESEARCH.read_text(encoding="utf-8").splitlines():
        if not line.strip():continue
        row=json.loads(line)
        if row.get("source_role")!="train" or not row["text"].isascii():
            raise ValueError("Source role or strict ASCII changed")
        text=row["text"]
        imp=sp.encode_as_immutable_proto(text)
        if sp.decode([p.id for p in imp.pieces])!=text:
            raise ValueError("Original complete native decoder failed")
        counts["docs"]+=1
        for i,piece in enumerate(imp.pieces):
            actual=text[piece.begin:piece.end].encode("ascii")
            candidate=ordinary.get(piece.id)
            if candidate==actual:
                counts["ordinary_surface_exact"]+=1
            elif i==0 and candidate is not None and candidate==b" "+actual:
                counts["dummy_prefix_one_space_at_doc_start"]+=1
            elif candidate is None:
                counts["native_control_or_nonrepresentable"]+=1
            else:
                counts["other_context_or_normalizer_mismatch"]+=1
            counts["total_source_emissions"]+=1
    if counts["docs"]!=713 or counts["other_context_or_normalizer_mismatch"]:
        raise ValueError("Original Xing source needs additional context policy")
    output={"schema":"t64-xing-sentencepiece-document-start-context-v1",
      "original_native_source_sha256":SOURCE_SHA,
      "source_scope":"REUSED_713_ASCII_RESEARCH_ONLY",
      "doc_start_correction_is_the_only_observed_surface_mismatch":True,
      "future_BOS_qualified_teacher_scoring":False,
      "source_special_EOS_qualified":False,
      "student_heads_trained":False,"GPU_used":False,
      "counts":dict(counts),
      "notice":"One-document-start dummy prefix does not establish fully contextual native model logit likelihood."}
    dest=Path(__file__).with_name("XING_CONTEXT_AUDIT.json")
    if dest.exists() and json.loads(dest.read_text())!=output:
        raise ValueError("Write-once context audit mismatch")
    if not dest.exists():dest.write_text(json.dumps(output,sort_keys=True,indent=2)+"\n")
    print("XING_DOCSTART_CONTEXT_OK",json.dumps({"counts":dict(counts),"aggregate_sha256":g.sha256_file(dest)},sort_keys=True))
if __name__=="__main__":main()
