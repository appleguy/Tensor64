#!/usr/bin/env python3
"""knowledge_v1 receipt: pin sources, hashes, counts and screening results into one JSON.
Usage: kv1_receipt.py WORKDIR COMPILED_ROOT OUT.json [--git-commit SHA]
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rj(p: Path):
    return json.loads(p.read_text(encoding="utf8"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("work"); ap.add_argument("compiled"); ap.add_argument("out")
    ap.add_argument("--git-commit", default=None); ap.add_argument("--fetch-utc", default=None)
    a = ap.parse_args()
    w, c = Path(a.work), Path(a.compiled)
    raw = w.parent / "raw"
    dump = raw / "simplewiki-20261001-pages-articles.xml.bz2"
    man = rj(c / "build_manifest.json")
    rec = {
        "schema": "t64-knowledge-v1-receipt",
        "teacher_free": True, "llm_inference_used": False, "english_only": True, "code_free_by_construction_and_screen": True,
        "git_commit_of_scripts": a.git_commit,
        "sources": {
            "simplewiki": {"url": "https://dumps.wikimedia.org/simplewiki/20261001/simplewiki-20261001-pages-articles.xml.bz2",
                           "dump_date": "2026-10-01", "bytes": dump.stat().st_size, "sha1": "f55881650e447c39e8bdeba4b1bb8d5576342d4b (matches dumpstatus.json)",
                           "sha256": sha(dump),
                           "sha1sums_file_sha256": sha(raw / "simplewiki-20261001-sha1sums.txt"),
                           "license": "CC BY-SA 4.0 and GFDL (verified in dumps.wikimedia.org/legal.html, sha256 %s)" % sha(raw / "legal.html"),
                           "stats": rj(w / "simplewiki_stats.json")},
            "wikidata": {"url": "https://www.wikidata.org/w/api.php (wbgetentities, sites=simplewiki, serial, maxlag=5)",
                         "fetch_utc": a.fetch_utc, "license": "CC0 (structured data; verified in dumps.wikimedia.org/legal.html and Wikidata:Licensing, sha256 %s)" % sha(raw / "wikidata_licensing.html"),
                         "entities_jsonl_sha256": sha(w / "wd_entities.jsonl"), "labels_json_sha256": sha(w / "labels.json"),
                         "entity_selection": "top simplewiki articles by inbound wikilinks (redirect-resolved, kept docs only); 99,028 ranked (all with >=1 inbound link) = the ~100K most-linked",
                         "render_stats": rj(w / "facts_render_stats.json")},
        },
        "eval_files_sha256": {"eval_english_facts_128_v1.jsonl": sha(w / "eval" / "eval_english_facts_128_v1.jsonl"),
                              "items_v1.jsonl": sha(w / "eval" / "factual_likelihood_v1" / "items_v1.jsonl"),
                              "freeform_v1.jsonl": sha(w / "eval" / "factual_likelihood_v1" / "freeform_v1.jsonl")},
        "contamination_screen": {k: rj(w / v) for k, v in {
            "simplewiki": "simplewiki_dropped.jsonl.summary.json", "facts_train": "facts_dropped.jsonl.summary.json",
            "facts_heldout_entities": "facts_heldout_dropped.jsonl.summary.json"}.items()},
        "screen_rule": "normalized exact (>=4 words, questions/prompts) + 8-word-window overlap with question, question+answer, prompt+expected",
        "heldout": {"fraction": 0.10, "unit": "Wikidata entity (sha256('kv1-heldout:64:'+QID) mod 100 < 10)", "seed": 64,
                    "file": "facts_docs_heldout_entities.jsonl (not compiled, never trained)",
                    "file_sha256": sha(w / "facts_docs_heldout_entities.jsonl")},
        "compiled_root": str(c), "tokenizer_sha256": man["tokenizer_sha256"],
        "compiled_manifest_sha256": sha(c / "build_manifest.json"),
        "token_counts": man["token_counts"], "docs_by_family_split": man["docs_by_family_split"],
        "duplicate_exact_removed": man["duplicate_exact_removed"], "files": man["files"],
    }
    Path(a.out).write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf8")
    print("receipt", a.out, rec["token_counts"])

if __name__ == "__main__":
    main()
