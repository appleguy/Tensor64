#!/usr/bin/env python3
"""Local CPU-only tokenizer fertility experiment. Never writes tokenizer artifacts.

Supply training documents with --train-file (repeatable); the independent
evaluation fixture is frozen retro_eval_60_v1.jsonl, never included in training.
No downloads, no production mutation, no large RAM/GPU use. A low-volume
diagnostic is explicitly non-decisive; controlled datasets are a later step.
Requires the Python 'tokenizers' package (Mac Pro /opt/anaconda3/bin/python3).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

SIZES = (2048, 4096, 8192)
HERE = Path(__file__).resolve().parent
EVAL = HERE / "retro_eval_60_v1.jsonl"
MAX_BYTES_PER_FILE = 2_000_000


def collect(paths: list[Path]) -> tuple[list[str], list[dict]]:
    texts = []
    provenance = []
    for path in paths:
        if path.resolve() in {EVAL.resolve(), (HERE / "retro_eval_210_v2.jsonl").resolve(), (HERE / "retro_eval_300_v3.jsonl").resolve()}:
            raise ValueError("evaluation fixture cannot be used for tokenizer training")
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"invalid or symlinked input: {path}")
        blob = path.read_bytes()
        if not blob or len(blob) > MAX_BYTES_PER_FILE:
            raise ValueError(f"input empty or exceeds cap: {path}")
        text = blob.decode("utf-8")
        texts.append(text)
        provenance.append({"name": path.name, "sha256": hashlib.sha256(blob).hexdigest(),
                           "utf8_bytes": len(blob)})
    return texts, provenance


def run(texts: list[str], eval_strings: list[str], baseline: Path | None, extra_eval: list[str] | None = None) -> dict:
    try:
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    except ImportError as exc:
        raise ValueError("tokenizers unavailable; run with a configured Python environment") from exc
    total_train = sum(len(x.encode("utf-8")) for x in texts)
    results = []
    for size in SIZES:
        tokenizer = Tokenizer(models.BPE(unk_token=None))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=size, min_frequency=2,
                                     initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                     special_tokens=["<|endoftext|>", "<|pad|>"],
                                     show_progress=False)
        tokenizer.train_from_iterator(texts, trainer=trainer, length=len(texts))
        results.append(measure(tokenizer, eval_strings, f"fresh_{size}", size))
        if extra_eval is not None:
            results[-1]["heldout_literature"] = measure(tokenizer, extra_eval, f"fresh_{size}_heldout", size)
    if baseline:
        if baseline.is_symlink() or not baseline.is_file():
            raise ValueError("invalid baseline tokenizer path")
        existing = Tokenizer.from_file(str(baseline))
        results.append(measure(existing, eval_strings, "existing_8192", existing.get_vocab_size()))
        if extra_eval is not None:
            results[-1]["heldout_literature"] = measure(existing, extra_eval, "existing_8192_heldout", existing.get_vocab_size())
    return {
        "schema_version": "t64-tokenizer-diagnostic-v1",
        "training_documents": len(texts), "training_utf8_bytes": total_train,
        "eval_fixture_sha256": hashlib.sha256(EVAL.read_bytes()).hexdigest(),
        "eval_surface": "v1 60 heldout prompts and concise gold short answers",
        "results": results,
        "claims_allowed": "Fertility and embedding cost on this small diagnostic sample only. No perplexity or N64 decode speed claims.",
        "production_assets_mutated": False,
    }


def measure(tokenizer, eval_strings: list[str], label: str, requested: int) -> dict:
    byte_count = sum(len(s.encode("utf-8")) for s in eval_strings)
    words = sum(len(re.findall(r"\b[\w'-]+\b", s)) for s in eval_strings)
    encoded = [tokenizer.encode(s, add_special_tokens=False).ids for s in eval_strings]
    tokens = sum(map(len, encoded))
    actual = tokenizer.get_vocab_size()
    d, emb = 512, 128
    factorized_params = actual * emb + emb * d
    packed_per_weight = 0.5 + 4 / 512
    return {
        "name": label, "requested_vocab": requested, "actual_vocab": actual,
        "vocab_complete": actual >= requested, "eval_utf8_bytes": byte_count,
        "eval_words": words, "eval_tokens": tokens,
        "tokens_per_word": round(tokens / words, 4),
        "bytes_per_token": round(byte_count / tokens, 4),
        "factorized_head_parameters": factorized_params,
        "factorized_head_estimated_b1_q14_bytes": round(factorized_params * packed_per_weight),
        "tied_full_head_parameters": actual * d,
        "tied_full_head_estimated_b1_q14_bytes": round(actual * d * packed_per_weight),
        "estimated_head_bytes_are_not_total_memory": True,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-file", type=Path, action="append", required=True)
    ap.add_argument("--eval-file", type=Path, action="append", help="independent document holdout, never used in vocabulary training")
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--report", type=Path, help="optional new, metadata-only JSON report")
    args = ap.parse_args(argv)
    try:
        texts, provenance = collect(args.train_file)
        fixture = [json.loads(line) for line in EVAL.read_text().splitlines()]
        test_data = [row["question"] + "\n" + row["gold_answer"] for row in fixture]
        extra_eval = None
        if args.eval_file:
            holdout, holdout_provenance = collect(args.eval_file)
            training_shas = {p["sha256"] for p in provenance}
            if training_shas & {p["sha256"] for p in holdout_provenance}:
                raise ValueError("same source bytes in train and heldout")
            extra_eval = holdout
        result = run(texts, test_data, args.baseline, extra_eval)
        if args.eval_file:
            result["heldout_sources"] = holdout_provenance
            result["heldout_eval_bytes"] = sum(len(s.encode("utf-8")) for s in extra_eval)
        result["training_sources"] = provenance
        result["training_rights_certified"] = False
        result["diagnostic_warning"] = ("This run is for tokenizer engineering only, uses locally selected "
                                        "text not necessarily approved for model pretraining and is too "
                                        "small to support an architecture decision.")
        payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
        if args.report:
            with args.report.open("x", encoding="utf-8") as f:
                f.write(payload)
        print(payload)
        return 0
    except (OSError, UnicodeError, ValueError, KeyError) as exc:
        print(f"tokenizer diagnostic failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
