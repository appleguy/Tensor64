#!/usr/bin/env python3
"""SHA-pinned exact token-subsequence search for 48 locked English/facts prompts.

Searches the compiled uint16 arrays, not the original dialogue first-user text.
Detects prompt occurrences at ANY position, including later conversation turns.
Document spans are independently checked, so matches crossing document
boundaries cannot create false leakage findings. No decoded source text is
exported and no model/training job is touched.

This is exact token-sequence screening under the immutable tokenizer, NOT a
claim of semantic/paraphrase deduplication or evaluation validity.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import json
import mmap
from pathlib import Path
import sys
from array import array
import time

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.t64_quality.eval_english_facts_checkpoint_v1 import (
    EXPECTED_TOK_SHA, EXPECTED_EVAL_SHA, read_locked_fixture, sha256,
)

PINS = {
    "sft_v4": "a6f3c769fbbad19aa33ee77d3133d603df90b174f5f669a38a2c54a1dc407163",
    "sft_v5": "807cd323a739988ed76ee2438bdf66eea0207b0a84166723bb2bb37f0b92ab70",
    "conservative_v1": "3eba0e040a7dda108983bba79c18dd0fa8ddf84a9367d75be188c4d63001036b",
    "refined_v2": "8057f157bff7cba2a1c30b9ba3864b20abfc4baf31e1e172db8bf76e8caca7ce",
}


def frozen_tokenizer(path: Path):
    if not path.is_file() or path.is_symlink() or sha256(path) != EXPECTED_TOK_SHA:
        raise ValueError("Original 8K BPE tokenizer SHA mismatch")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    if tok.get_vocab_size() != 8192 or tok.token_to_id("<|endoftext|>") != 0:
        raise ValueError("Incorrect tokenizer geometry")
    return tok


def patterns_for_prompts(items: list[dict], tokenizer) -> dict[bytes, list[dict]]:
    """Deduplicate byte patterns; preserve provenance of every variant."""
    variants = defaultdict(list)
    seen = set()
    for item in items:
        question = item["prompt"]
        forms = {
            "bare_question": question,
            "space_question": " " + question,
            "user_turn": "User: " + question + "\nAssistant:",
            "newline_user_turn": "\nUser: " + question + "\nAssistant:",
            "user_prefix": "User: " + question,
            "newline_user_prefix": "\nUser: " + question,
        }
        for variant, text in forms.items():
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if len(ids) < 3 or len(ids) > 512 or any(t < 0 or t >= 8192 for t in ids):
                raise RuntimeError("Unusable frozen prompt token pattern")
            if sys.byteorder != "little":
                raise RuntimeError("Compiled uint16 corpus is little-endian")
            needle = array("H", ids).tobytes()
            # One exact needle may appear under more than one prompt variant.
            key = (item["id"], variant, needle)
            if key in seen:
                raise RuntimeError("Duplicate variant")
            seen.add(key)
            variants[needle].append({
                "eval_id": item["id"], "variant": variant,
                "pattern_tokens": len(ids),
            })
    return dict(variants)


def load_spans(path: Path, n_tokens: int):
    starts, ends, hashes = [], [], []
    last = 0
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing normal compiled span file")
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            s = json.loads(line)
            lo, hi = int(s["start"]), int(s["end"])
            if lo != last or not lo < hi <= n_tokens:
                raise ValueError("Noncontiguous or invalid compiled doc span")
            if len(s["sha256"]) != 64:
                raise ValueError("Missing compiled source-document SHA")
            starts.append(lo)
            ends.append(hi)
            hashes.append(s["sha256"])
            last = hi
    if last != n_tokens:
        raise ValueError("Compiled document index does not cover the binary")
    return starts, ends, hashes


def find_patterns(binary: Path, starts, ends, hashes, variants, *, cap: int = 100):
    if not binary.is_file() or binary.is_symlink():
        raise ValueError("Missing normal uint16 stream")
    hits, counters = [], Counter()
    scanned = 0
    with binary.open("rb") as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if len(data) % 2:
                raise ValueError("Compiled uint16 data has odd byte count")
            n_tokens = len(data) // 2
            if not starts or ends[-1] != n_tokens:
                raise ValueError("Compiled span coverage and binary differ")
            for needle, identities in variants.items():
                pos = 0
                while True:
                    byte_index = data.find(needle, pos)
                    if byte_index < 0:
                        break
                    pos = byte_index + 1
                    if byte_index % 2:
                        counters["odd_byte_unaligned"] += 1
                        continue
                    at = byte_index // 2
                    doc_index = bisect_right(starts, at) - 1
                    if doc_index < 0 or at + len(needle)//2 > ends[doc_index]:
                        counters["cross_document"] += 1
                        continue
                    counters["exact_pattern_occurrences"] += 1
                    for identity in identities:
                        if len(hits) >= cap:
                            raise RuntimeError("Too many prompt matches to audit safely; increase explicit cap")
                        hits.append({
                            **identity, "doc_sha256": hashes[doc_index],
                            "doc_index": doc_index, "start_token": at,
                            "doc_offset_tokens": at - starts[doc_index],
                        })
                scanned += 1
    return hits, dict(counters), scanned


def run(args):
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        raise FileExistsError("Create-only report required")
    if sha256(args.corpus / "build_manifest.json") != PINS[args.corpus_type]:
        raise ValueError("Pinned compiled corpus manifest changed")
    manifest = json.loads((args.corpus / "build_manifest.json").read_text(encoding="utf-8"))
    tok = frozen_tokenizer(args.tokenizer)
    eval_items = read_locked_fixture(REPO / "experiments/t64_quality/eval_english_facts_128_v1.jsonl")
    variants = patterns_for_prompts(eval_items, tok)
    splits = ["train", "val"] if args.split == "both" else [args.split]
    families = ["dialogue"] if args.corpus_type in ("sft_v4", "sft_v5") else ["general", "reasoning"]
    output = {
        "schema": "t64-compiled-english-facts-eval-exact-subsequence-audit-v1",
        "corpus_type": args.corpus_type,
        "corpus_manifest_sha256": PINS[args.corpus_type],
        "tokenizer_sha256": EXPECTED_TOK_SHA,
        "eval_fixture_sha256": EXPECTED_EVAL_SHA,
        "prompt_count": len(eval_items),
        "unique_encoded_variants": len(variants),
        "full_semantic_or_paraphrase_disjointness_proven": False,
        "scan_targets": [], "exact_hits": [], "warnings": [],
    }
    start = time.monotonic()
    for split in splits:
        for family in families:
            stem = split + "_" + family
            bins = [stem + ext for ext in (".bin", ".doc_spans.jsonl")]
            for name in bins:
                path = args.corpus / name
                evidence = manifest["files"].get(name)
                if evidence is None or path.stat().st_size != evidence["bytes"] or sha256(path) != evidence["sha256"]:
                    raise ValueError("Compiled binary/span SHA mismatch: " + name)
            token_file = args.corpus / bins[0]
            length = token_file.stat().st_size // 2
            starts, ends, hashes = load_spans(args.corpus / bins[1], length)
            hits, counts, scanned = find_patterns(
                token_file, starts, ends, hashes, variants, cap=args.cap
            )
            output["scan_targets"].append({
                "split": split, "family": family, "positions_checked": length,
                "document_count": len(starts), "patterns_checked": scanned,
                "exact_hit_count": len(hits), "counts": counts,
                "binary_sha256": manifest["files"][bins[0]]["sha256"],
            })
            for h in hits:
                output["exact_hits"].append({"split": split, "family": family, **h})
            print(json.dumps({"scan": stem, "tokens": length, "hits": len(hits),
                              "elapsed_s": round(time.monotonic() - start, 2)}), flush=True)
    output["total_exact_hits"] = len(output["exact_hits"])
    output["distinct_docs_with_hits"] = len({
        (h["split"], h["family"], h["doc_sha256"]) for h in output["exact_hits"]
    })
    output["distinct_eval_ids_with_hits"] = sorted(set(h["eval_id"] for h in output["exact_hits"]))
    output["scan_elapsed_s"] = round(time.monotonic() - start, 2)
    output["result"] = "EXACT_PROMPT_MATCHES_PRESENT" if output["exact_hits"] else "NO_EXACT_TOKEN_SUBSEQUENCE_MATCHES"
    output["warnings"].append(
        "Exact BPE-token substrings are not semantic-duplicate screening; variants are bounded and cannot certify absence of paraphrases or all textual re-tokenizations."
    )
    args.output.write_text(json.dumps(output, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--corpus-type", choices=PINS.keys(), required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--split", choices=["train", "val", "both"], default="both")
    p.add_argument("--cap", type=int, default=1000)
    p.add_argument("--output", type=Path, required=True)
    r = run(p.parse_args())
    print(json.dumps({k: v for k, v in r.items() if k not in ("exact_hits", "scan_targets")}, indent=2))


if __name__ == "__main__":
    main()
