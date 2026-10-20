#!/usr/bin/env python3
"""Build the frozen text sets for eval instrument v1 (BLiMP pairs, answer-span cloze items) + manifest.

Data lives outside the repo (private working dir). Sets are tokenizer-independent JSONL; tokenization happens in
nll_dump.py. `val_anchor` is not a file: it is the run's own v2 val sampler at seed 1996 / n1024 (see nll_dump.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

QDIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA = Path("/Volumes/NVM/Tensor64-Private/working/eval_instrument_v1")
BLIMP_LICENSE = "CC-BY 4.0 (stated in upstream README, github.com/alexwarstadt/blimp, Warstadt et al. 2020, TACL)"


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def build_blimp(raw_dir: Path) -> list[dict]:
    out = []
    for f in sorted(raw_dir.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out.append({"id": f"blimp/{r['UID']}/{r['pairID']}", "paradigm": r["UID"], "field": r["field"],
                        "good": r["sentence_good"], "bad": r["sentence_bad"]})
    return out


def build_answer_span() -> list[dict]:
    """Cloze 'question + gold answer' from existing sourced items; nothing generated."""
    items = []
    for line in (QDIR / "factual_likelihood_v1" / "items_v1.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        items.append({"id": "mc600/" + r["id"], "source": "mc600:" + r["source"], "category": r["category"],
                      "context": r["question"], "answer": r["choices"][r["answer_index"]]})
    for line in (QDIR / "eval_english_facts_128_v1.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        items.append({"id": "ef128/" + r["id"], "source": "english_facts_128_v1", "category": r["category"],
                      "context": r["prompt"], "answer": r["expected"]})
    return items


def write_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--tokenizer", type=Path, default=QDIR / "tokenizer.json", help="only used to count tokens")
    args = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.tokenizer))
    sets = args.data_dir / "sets"
    if (sets / "manifest.json").exists():
        raise FileExistsError("sets are frozen; refusing to overwrite " + str(sets / "manifest.json"))
    blimp = build_blimp(args.data_dir / "blimp_raw")
    span = build_answer_span()
    write_jsonl(sets / "blimp.jsonl", blimp)
    write_jsonl(sets / "answer_span.jsonl", span)
    ans_tokens = sum(len(tok.encode(" " + s["answer"], add_special_tokens=False).ids) for s in span)
    manifest = {
        "schema": "t64-eval-instrument-v1-manifest", "tokenizer_sha256_for_counts": file_sha256(args.tokenizer),
        "sets": {
            "val_anchor": {"kind": "runtime", "definition": "run's v2 val sampler, seed 1996, n1024 per family, "
                           "via val_rescore_v1.build_and_score; per-run set sha256 over token ids recorded in items header"},
            "stratified": {"kind": "derived", "definition": "val_anchor items grouped by sampler family (general, stories, ...)"
                           "; only family-level source labels exist, no finer"},
            "blimp": {"file": "blimp.jsonl", "sha256": file_sha256(sets / "blimp.jsonl"), "pairs": len(blimp),
                      "paradigms": len({b["paradigm"] for b in blimp}), "license": BLIMP_LICENSE,
                      "upstream_files_sha256": {p.name: file_sha256(p) for p in sorted((args.data_dir / "blimp_raw").glob("*.jsonl"))}},
            "answer_span": {"file": "answer_span.jsonl", "sha256": file_sha256(sets / "answer_span.jsonl"), "items": len(span),
                            "answer_tokens": ans_tokens, "target_items": 5000, "target_answer_tokens": 50000,
                            "meets_target": len(span) >= 5000 and ans_tokens >= 50000,
                            "by_source": {s: sum(1 for x in span if x["source"].split(":")[0] == s)
                                          for s in sorted({x["source"].split(":")[0] for x in span})}},
        },
    }
    (sets / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
