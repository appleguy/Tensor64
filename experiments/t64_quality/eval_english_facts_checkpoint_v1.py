#!/usr/bin/env python3
"""Read-only locked English/facts 128-token generation evaluation.

Runs only from an explicit checkpoint and tokenizer; produces auditable full
completions and a human-review worksheet. Does not train, synthesize, or grade
its own factual correctness.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

EVAL_REL = Path("experiments/t64_quality/eval_english_facts_128_v1.jsonl")
EXPECTED_EVAL_SHA = "d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5"
EXPECTED_TOK_SHA = "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_locked_fixture(path: Path) -> list[dict]:
    # Git may check out this text-only fixture as CRLF on native Windows.
    # Hash its canonical LF bytes without changing the frozen source file.
    if not path.is_file() or path.is_symlink() or hashlib.sha256(
        path.read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest() != EXPECTED_EVAL_SHA:
        raise ValueError("Locked English/facts fixture missing or mutated")
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if len(items) != 48 or len({i["id"] for i in items}) != 48:
        raise ValueError("Expected 48 distinct locked evaluation prompts")
    if any(i.get("training_admission") is not False or i.get("max_new_tokens") != 128 or
           i.get("frozen") is not True or i.get("source_split") != "locked_test" for i in items):
        raise ValueError("Unexpected evaluation fixture admission or length")
    return items


def repetition_ratio(ids: list[int]) -> float:
    groups = [tuple(ids[i:i + 3]) for i in range(len(ids) - 2)]
    if not groups:
        return 0.0
    return round(1 - len(set(groups)) / len(groups), 4)


def generation_record(item: dict, text: str, ids: list[int], seed: int) -> dict:
    return {
        "id": item["id"], "category": item["category"],
        "prompt": item["prompt"], "expected_reference": item["expected"],
        "continuation": text, "tokens_generated": len(ids),
        "hit_generation_cap": len(ids) == 128,
        "three_gram_repetition_fraction": repetition_ratio(ids),
        "seed": seed,
        "human_review": {
            "factually_correct": None,
            "follows_instruction": None,
            "coherent_full_answer": None,
            "appropriately_uncertain": None,
            "error_notes": None,
        },
    }


def run(checkpoint: Path, tokenizer_path: Path, outdir: Path, seed: int, device_name: str) -> dict:
    if os.name != "nt" or device_name != "cuda":
        raise RuntimeError("The model evaluation runs on native Windows CUDA only")
    if not checkpoint.is_file() or checkpoint.is_symlink():
        raise ValueError("Checkpoint missing or symlink")
    tok_file = tokenizer_path / "tokenizer.json" if tokenizer_path.is_dir() else tokenizer_path
    if not tok_file.is_file() or tok_file.is_symlink() or sha256(tok_file) != EXPECTED_TOK_SHA:
        raise ValueError("Expected frozen original 8192 tokenizer")
    if outdir.exists() or outdir.is_symlink():
        raise FileExistsError("Evaluation output is create-only; refusing replacement")
    items = read_locked_fixture(REPO / EVAL_REL)
    import torch
    from experiments.t64_quality.eval_persona_quality import (
        generate_response, load_model_from_checkpoint, load_tokenizer,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("No admitted CUDA device")
    device = torch.device("cuda")
    tokenizer = load_tokenizer(str(tokenizer_path))
    if len(tokenizer) != 8192:
        raise ValueError("Unexpected vocabulary size")
    checkpoint_sha_before = sha256(checkpoint)
    model, meta = load_model_from_checkpoint(checkpoint, device, 8192)
    if hasattr(model, "enable_qat"):
        model.enable_qat(bool(meta.get("qat_enabled", False)))
    outdir.mkdir(parents=True, exist_ok=False)
    records = []
    for index, item in enumerate(items):
        # Same prompt framing, decoding parameters and random seeds for A and B.
        prompt = "User: " + item["prompt"] + "\nAssistant:"
        gen_seed = seed + index * 1000
        text, ids = generate_response(
            model, tokenizer, prompt, device,
            max_new_tokens=128, temperature=0.7, top_k=40, seed=gen_seed,
        )
        rec = generation_record(item, text, ids, gen_seed)
        records.append(rec)
        print(f"{len(records)}/48 {item['id']}: {len(ids)} tokens", flush=True)
    jsonl = outdir / "full_128_token_generations.jsonl"
    jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    if sha256(checkpoint) != checkpoint_sha_before:
        raise RuntimeError("Checkpoint changed during evaluation")
    report = {
        "schema": "t64-english-facts-locked-generation-v1",
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "tokenizer_sha256": EXPECTED_TOK_SHA,
        "fixture_sha256": EXPECTED_EVAL_SHA,
        "device": "native-Windows-CUDA", "seed": seed,
        "decoding": {"temperature": 0.7, "top_k": 40, "max_new_tokens": 128},
        "human_review_completed": False, "automated_accuracy_claimed": False,
        "prompt_count": len(records),
        "total_tokens_generated": sum(r["tokens_generated"] for r in records),
        "zero_length_outputs": sum(r["tokens_generated"] == 0 for r in records),
        "cap_hit": sum(r["hit_generation_cap"] for r in records),
        "mean_three_gram_repetition": round(sum(r["three_gram_repetition_fraction"] for r in records) / len(records), 4),
        "model_checkpoint_meta": meta,
        "generations_sha256": sha256(jsonl),
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    (outdir / "evaluation_receipt.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1996)
    ap.add_argument("--device", choices=["cuda"], default="cuda")
    args = ap.parse_args()
    print(json.dumps(run(args.checkpoint, args.tokenizer, args.outdir, args.seed, args.device), indent=2))


if __name__ == "__main__":
    main()
