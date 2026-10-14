#!/usr/bin/env python3
"""knowledge_v1 step 3: compile screened plain-text documents into the t64 v2 on-disk format.

Uses the repo's build_document_disjoint_corpus_v2.build() (uint16 tokens, uint8 assistant mask, doc_spans.jsonl,
build_manifest.json) with the frozen 8K tokenizer, families `simplewiki` and `facts`, a 3% source-group
split (group = article title / Wikidata QID), and manifest flag english_only_no_code_screen=true.
Usage: kv1_compile.py SIMPLEWIKI_SCREENED.jsonl FACTS_SCREENED.jsonl TOKENIZER_DIR OUT_ROOT [--workdir DIR]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from experiments.t64_quality.build_document_disjoint_corpus_v2 import build, sha_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("simplewiki"); ap.add_argument("facts"); ap.add_argument("tokenizer_dir"); ap.add_argument("out")
    ap.add_argument("--workdir", default=None); ap.add_argument("--val-ppm", type=int, default=30000)
    a = ap.parse_args()
    out = Path(a.out)
    wd = Path(a.workdir) if a.workdir else out.parent
    wd.mkdir(parents=True, exist_ok=True)
    sw_src = wd / "src_simplewiki.jsonl"
    with open(a.simplewiki, encoding="utf8") as fi, sw_src.open("w", encoding="utf8") as fo:
        for l in fi:
            j = json.loads(l)
            fo.write(json.dumps({"id": j["id"], "text": j["text"], "source_group": "sw:" + j["title"]}, ensure_ascii=False) + "\n")
    facts_src = wd / "src_facts.jsonl"
    with open(a.facts, encoding="utf8") as fi, facts_src.open("w", encoding="utf8") as fo:
        for l in fi:
            j = json.loads(l)
            fo.write(json.dumps({"id": f"{j['qid']}#{j['doc']}", "text": j["text"], "source_group": "wd:" + j["qid"]}, ensure_ascii=False) + "\n")
    tok = Path(a.tokenizer_dir)
    man = wd / "knowledge_v1_source_manifest.json"
    man.write_text(json.dumps({
        "schema": "t64-raw-document-source-list-v2", "tokenizer_sha256": sha_file(tok / "tokenizer.json"),
        "require_source_groups": True,
        "source_files": [{"path": str(sw_src), "family": "simplewiki", "sha256": sha_file(sw_src)},
                         {"path": str(facts_src), "family": "facts", "sha256": sha_file(facts_src)}]}, indent=1))
    rep = build(man, tok, out, val_ppm=a.val_ppm, salt="t64-knowledge-v1-1996",
                extra_manifest={"english_only_no_code_screen": True, "corpus": "knowledge_v1", "teacher_free": True,
                                "llm_inference_used": False})
    print(json.dumps({k: rep[k] for k in ("token_counts", "docs_by_family_split", "duplicate_exact_removed")}, indent=1))

if __name__ == "__main__":
    main()
