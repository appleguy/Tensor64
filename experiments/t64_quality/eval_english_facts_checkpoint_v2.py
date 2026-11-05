#!/usr/bin/env python3
"""Pinned original-8K-tokenizer, full 128-token English/facts checkpoint evaluation.

No Transformers dependency, no training, no model modifications. Native
WRX80 CUDA-only for 48-prompt evaluation; CPU permits a clearly labeled
two-prompt 128-token baseline probe of checkpoint loading and tokenization.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.t64_quality.eval_english_facts_checkpoint_v1 import (
    EVAL_REL, EXPECTED_EVAL_SHA, EXPECTED_TOK_SHA, generation_record,
    read_locked_fixture, sha256,
)
from experiments.t64_quality.preflight_english_facts_cuda_v1 import (
    competing_trainers, gpu_status,
)

G11_LEGACY_SHA = "972e0eee7fd2e9eac2cf3ddb4a713c622bb542fbfa9b70973400ab0163406322"
DECODING = {"temperature": 0.7, "top_k": 40, "seed": 1996}
CUDA_MIN_FREE_MIB = 16384


def locked_tokenizer(file: Path):
    """Original tokenizer.json byte-level BPE, never dynamically regenerated."""
    if not file.is_file() or file.is_symlink() or sha256(file) != EXPECTED_TOK_SHA:
        raise RuntimeError("Frozen tokenizer SHA mismatch")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(file))
    if (tokenizer.get_vocab_size() != 8192 or
            tokenizer.token_to_id("<|endoftext|>") != 0 or
            tokenizer.token_to_id("<|pad|>") != 1):
        raise RuntimeError("Frozen tokenizer special tokens changed")
    return tokenizer


def framing(prompt: str) -> str:
    return "User: " + prompt + "\nAssistant:"


def prompt_token_ids(tokenizer, question: str) -> list[int]:
    return tokenizer.encode(framing(question), add_special_tokens=False).ids


def validate_mode(args, checkpoint: Path) -> None:
    if sys.platform != "win32" or os.name != "nt":
        raise RuntimeError("WRX80 native Windows only")
    if (args.seed != 1996 or args.temperature != 0.7 or args.top_k != 40):
        raise RuntimeError("Decoding is frozen across matched arms")
    if not (args.outdir.parent.is_dir() and
            not args.outdir.exists() and not args.outdir.is_symlink()):
        raise FileExistsError("Output parent must exist and output must be create-only")
    if not checkpoint.is_file() or checkpoint.is_symlink():
        raise RuntimeError("Missing normal checkpoint file")
    if sha256(checkpoint) != args.checkpoint_sha256.lower():
        raise RuntimeError("Checkpoint SHA mismatch")
    if args.device == "cpu":
        if not args.smoke or not (1 <= args.limit <= 2) or not (1 <= args.max_new_tokens <= 128):
            raise RuntimeError("CPU is historical smoke-only (up to 2 prompts x 128 tokens)")
    elif args.device == "cuda":
        if args.smoke or args.limit != 48 or args.max_new_tokens != 128:
            raise RuntimeError("Full CUDA evaluation requires all 48 prompts x 128 tokens")
        free_mib, used_mib = gpu_status()
        shared = os.environ.get("T64_EVAL_ALLOW_SHARED_GPU") == "1"  # manual coordinator override: eval needs ~3 GB
        if free_mib < (4096 if shared else CUDA_MIN_FREE_MIB):
            raise RuntimeError(f"CUDA full evaluation blocked: {free_mib} MiB free, need {CUDA_MIN_FREE_MIB}")
        running = competing_trainers()
        # Multi-GPU WRX80 (2026-10-17): trainers on other GPUs are fine; gpu_status() reports only this eval's
        # pinned GPU, so refuse only when that GPU is itself occupied.
        if running and used_mib >= 1024 and not shared:
            raise RuntimeError("CUDA training in progress: " + repr(running))
        if shutil.disk_usage(args.outdir.parent).free < 5 * 1024**3:
            raise RuntimeError("Refusing output volume below 5 GiB reserve")
    else:
        raise RuntimeError("Device must be cpu or cuda")


def checkpoint_format(ck: dict) -> str:
    """Only explicit Tensor64 production or verified historical v8 SFT shape."""
    if ck.get("arch") == "t64cs_hybrid":
        return "t64cs_hybrid_pretraining"
    if (ck.get("arch") is None
            and ck.get("base_checkpoint_sha256") == G11_LEGACY_SHA
            and ck.get("steps") in (48, 2000)
            and ck.get("supervised_tokens_seen", 0) > 0):
        return ("historical_mixed_G11_initialized_SFT_canary48"
                if ck["steps"] == 48 else
                "historical_mixed_G11_initialized_v8_assistant_SFT")
    raise RuntimeError("Unknown checkpoint provenance; refuse to infer model family")


def strict_checkpoint_model(checkpoint: Path, device, *, engram_mute: bool = False,
                            head_fp16: bool = False):
    import torch
    from experiments.t64_quality.t64cs_hybrid import build_model
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    classification = checkpoint_format(ck)
    if "model_state_dict" not in ck or "arch_config" not in ck:
        raise RuntimeError("Missing Tensor64 CS Hybrid checkpoint weights or geometry")
    config = ck["arch_config"]
    if not isinstance(config, dict) or config.get("vocab_size") != 8192:
        raise RuntimeError("Unexpected checkpoint architecture")
    model = build_model(config)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.set_qat_scale(ck.get("qat_scale", "fp32"))
    qat_enabled = bool(ck.get("qat_enabled", False))
    qat_bits = int(ck.get("qat_bits", 4))
    model.enable_qat(qat_enabled)
    model = model.to(device).eval()
    if engram_mute:
        if model.engram is None:
            raise RuntimeError("--engram-mute requested for a checkpoint without an Engram branch")
        model.engram_muted = True
    if head_fp16:
        model.set_eval_head_fp16(True)
    return model, {
        "arch": "t64cs_hybrid", "checkpoint_class": classification,
        "step": ck.get("step"), "sft_steps": ck.get("steps"),
        "tokens_seen": ck.get("tokens_seen"),
        "supervised_tokens_seen": ck.get("supervised_tokens_seen"),
        "historical_base_checkpoint_sha256": ck.get("base_checkpoint_sha256"),
        "qat_enabled": qat_enabled,
        "qat_bits": qat_bits,
        "qat_scale": ck.get("qat_scale", "fp32"),
        "engram_muted": bool(engram_mute),
        "output_head_mode": "fp16" if head_fp16 else (f"fake_int{qat_bits}" if qat_enabled else "checkpoint_precision"),
        "architecture": config,
        "num_parameters": sum(p.numel() for p in model.parameters()),
    }


def seeded_generate(model, tokenizer, prompt: str, device, seed: int,
                    max_new_tokens: int, temperature: float, top_k: int):
    import torch
    import torch.nn.functional as F
    input_ids = prompt_token_ids(tokenizer, prompt)
    if not input_ids or len(input_ids) + max_new_tokens > 512:
        raise RuntimeError("Prompt + decode exceeds 512-token model limit")
    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    output_ids = []
    stopped = "length"
    model.eval()
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            result = model(x)
            logits = result[0] if isinstance(result, tuple) else result
            scores = logits[:, -1, :].float() / temperature
            values, _ = torch.topk(scores, min(top_k, scores.size(-1)))
            scores[scores < values[:, [-1]]] = -float("inf")
            p = F.softmax(scores, dim=-1)
            nxt = torch.multinomial(p, num_samples=1, generator=generator)
            token_id = int(nxt.item())
            if token_id == 0:
                stopped = "eos"
                break
            output_ids.append(token_id)
            if "\nUser:" in tokenizer.decode(output_ids[-12:], skip_special_tokens=False):
                stopped = "next_user"
                break
            x = torch.cat((x, nxt), dim=1)
    result = tokenizer.decode(output_ids, skip_special_tokens=True)
    if "\nUser:" in result:
        result = result.split("\nUser:", 1)[0]
    return result.strip(), output_ids, stopped


def run(args) -> dict:
    checkpoint = args.checkpoint
    validate_mode(args, checkpoint)
    tokenizer = locked_tokenizer(args.tokenizer)
    items = read_locked_fixture(REPO / EVAL_REL)
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable after admission")
    if args.device == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 8))
    device = torch.device(args.device)
    cp_hash_before = sha256(checkpoint)
    model, metadata = strict_checkpoint_model(
        checkpoint, device,
        engram_mute=bool(getattr(args, "engram_mute", False)),
        head_fp16=bool(getattr(args, "head_fp16", False)),
    )
    args.outdir.mkdir(parents=False, exist_ok=False)
    path = args.outdir / "full_generations.jsonl"
    tally = []
    start = time.monotonic()
    with path.open("x", encoding="utf-8") as file:
        for index, item in enumerate(items[:args.limit]):
            if args.device == "cuda":
                free_mib, _ = gpu_status()
                if free_mib < 2048:
                    raise RuntimeError("Concurrent GPU allocation unsafe; abort remaining eval")
            current_seed = args.seed + 1000 * index
            text, generated, stopped = seeded_generate(
                model, tokenizer, item["prompt"], device,
                seed=current_seed,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, top_k=args.top_k,
            )
            rec = generation_record(item, text, generated, current_seed)
            rec["stop_reason"] = stopped
            rec["hit_generation_cap"] = len(generated) == args.max_new_tokens
            rec["generation_cap"] = args.max_new_tokens
            tally.append(rec)
            file.write(json.dumps(rec, ensure_ascii=False) + "\n")
            file.flush()
            print(f"{len(tally)}/{args.limit} {item['id']}: {len(generated)} tokens ({stopped})", flush=True)
    if sha256(checkpoint) != cp_hash_before:
        raise RuntimeError("Checkpoint changed during evaluation")
    receipt = {
        "schema": "t64-english-facts-8k-bpe-generation-v2",
        "smoke_only": args.device == "cpu",
        "locked_full_48x128_complete": args.device == "cuda" and len(tally) == 48,
        "checkpoint_sha256": cp_hash_before, "checkpoint_path": str(checkpoint),
        "tokenizer_sha256": EXPECTED_TOK_SHA, "fixture_sha256": EXPECTED_EVAL_SHA,
        "tokenizers_dependency_version": __import__("tokenizers").__version__,
        "model_meta": metadata,
        "device": args.device,
        "seed": args.seed, "temperature": args.temperature, "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens, "n_prompts": len(tally),
        "nonempty_responses": sum(bool(x["continuation"]) for x in tally),
        "actual_output_token_count": sum(x["tokens_generated"] for x in tally),
        "evaluation_jsonl_sha256": sha256(path),
        "auto_factual_accuracy_claimed": False,
        "human_review_completed": False,
        "elapsed_seconds": round(time.monotonic() - start, 1),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    (args.outdir / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int, default=48)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1996)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--engram-mute", action="store_true",
                        help="bypass the checkpoint's Engram branch for this evaluation only")
    parser.add_argument("--head-fp16", action="store_true",
                        help="use an FP16 output-head copy while retaining fake-quant input embeddings")
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2), flush=True)


if __name__ == "__main__":
    main()
