#!/usr/bin/env python3
"""Score Q16 exact-once windows with a trainer-format T64-CS checkpoint.

This is a CPU-only adapter. Each scorer window is an independent context with
position zero, a fresh KV/attention state, and targets drawn only from text IDs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import torch

from experiments.t64_quality import q16_exact_once_scorer as scorer
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_model(checkpoint_path: Path) -> tuple[T64CSHybrid, str, dict]:
    """Load the live trainer checkpoint format on CPU and return model, SHA, ckpt."""
    checkpoint_path = Path(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if ckpt.get("arch") != T64CSHybrid.arch_name:
        raise ValueError("checkpoint architecture is not t64cs_hybrid")
    config = ckpt.get("arch_config")
    state = ckpt.get("model_state_dict")
    if not isinstance(config, dict) or not isinstance(state, dict):
        raise ValueError("checkpoint lacks trainer arch_config/model_state_dict")
    model = T64CSHybrid(T64CSConfig(**config))
    model.load_state_dict(state, strict=True)
    model.enable_qat(bool(ckpt.get("qat_enabled", False)))
    model.eval()
    model.collect_stats = False
    return model, sha_file(checkpoint_path), ckpt


def validate_frozen_compact_config(config: dict, *, expected_vocab: int = 16384) -> None:
    if expected_vocab not in (8192, 16384):
        raise ValueError("expected_vocab must be 8192 or 16384")
    expected = {"vocab_size": expected_vocab, "d_model": 512, "n_heads": 8,
                "n_kv_heads": 2, "head_dim": 64,
                "n_physical_layers": 5, "loops": 1,
                "shared_ffn_hidden": 1536, "use_moe": False,
                "use_engram": False}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"checkpoint is outside frozen Q16 compact trunk: {key}")
    # The trainer forces max_seq_len=max(512, seq_len) and --arch cannot set it; RoPE has no max_seq_len-shaped
    # state, so 256 and 512 give identical state keys and logits (checked 10-24, torch.equal on CPU).
    if config.get("max_seq_len") not in (256, 512):
        raise ValueError("checkpoint is outside frozen Q16 compact trunk: max_seq_len")
    if config.get("engram_v2") is not None:
        raise ValueError("checkpoint has Engram v2 enabled")


Q16_ARM_HEAD_ABI = {
    "A0'": {"vocab_size": 8192, "head_rank": None, "head_tied_input": False},
    "A2": {"vocab_size": 16384, "head_rank": None, "head_tied_input": False},
    "A3": {"vocab_size": 16384, "head_rank": 128, "head_tied_input": True},
    "A9": {"vocab_size": 16384, "head_rank": 128, "head_tied_input": False},
}


def validate_frozen_q16_arm_config(config: dict, arm: str) -> None:
    """Bind the frozen Q16 compact trunk, vocabulary, and head geometry to arm."""
    if arm not in Q16_ARM_HEAD_ABI:
        raise ValueError(f"unsupported arm for frozen Q16 evaluation: {arm}")
    abi = Q16_ARM_HEAD_ABI[arm]
    validate_frozen_compact_config(config, expected_vocab=abi["vocab_size"])
    if config.get("head_rank") != abi["head_rank"]:
        raise ValueError(f"{arm}: head_rank does not match frozen head: {config.get('head_rank')!r} != {abi['head_rank']!r}")
    if bool(config.get("head_tied_input", False)) != abi["head_tied_input"]:
        raise ValueError(f"{arm}: head_tied_input does not match frozen head: {config.get('head_tied_input')!r} != {abi['head_tied_input']!r}")


def validate_candidate_plan(candidate_path: Path, plan: dict, arm: str) -> dict:
    """Rebuild the arm-specific source plan and reject caller-edited windows."""
    if arm not in Q16_ARM_HEAD_ABI:
        raise ValueError(f"unsupported arm for frozen Q16 evaluation: {arm}")
    candidate_path = Path(candidate_path)
    candidate = json.loads(candidate_path.read_text(encoding="utf8"))
    candidate_sha = sha_file(candidate_path)
    if candidate_sha != plan.get("candidate_sha256"):
        raise ValueError("candidate SHA differs from plan")
    anchor = arm == "A0'"
    student = "8k" if anchor else "16k"
    tokenizer_field = "frozen8k_tokenizer_sha256" if anchor else "q16_tokenizer_sha256"
    tokenizer_sha = candidate.get(tokenizer_field)
    if tokenizer_sha != plan.get("tokenizer_sha256"):
        raise ValueError("candidate tokenizer SHA differs from arm-specific plan")
    expected_plan = scorer.build_plan(
        scorer.iter_source_docs(candidate_path, student=student),
        candidate_sha,
        tokenizer_sha,
    )
    if plan != expected_plan:
        raise ValueError("scorer window plan differs from source/tokenizer re-derivation")
    return candidate


def _score_batch(model: T64CSHybrid, items: Sequence[tuple[dict, list[int], list[int]]]) -> list[list[float]]:
    if not items:
        return []
    lengths = [len(y) for _, _, y in items]
    width = max(lengths)
    x = torch.full((len(items), width), 1, dtype=torch.long)
    targets = torch.ones((len(items), width), dtype=torch.long)
    valid = torch.zeros((len(items), width), dtype=torch.bool)
    for i, (_, xi, yi) in enumerate(items):
        if not 1 <= len(yi) <= 256 or len(xi) != len(yi):
            raise ValueError("window length/input mismatch")
        x[i, :len(xi)] = torch.tensor(xi, dtype=torch.long)
        targets[i, :len(yi)] = torch.tensor(yi, dtype=torch.long)
        valid[i, :len(yi)] = True
    # Right padding is future context for every valid query under causal attention.
    # The mask here additionally ensures padded target positions never enter NLL.
    with torch.inference_mode():
        logits, _ = model(x)
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        nll = nll.masked_fill(~valid, 0.0)
    return [nll[i, :n].tolist() for i, n in enumerate(lengths)]


def score_windows(model: T64CSHybrid,
                  windows: Iterable[tuple[dict, list[int], list[int]]],
                  *, mode: str, batch_windows: int = 16,
                  model_checkpoint_sha256: str, arm: str, seed: int,
                  tokenizer_sha256: str) -> Iterator[dict]:
    """Yield verifier rows in the same order as scorer.windows()."""
    if mode not in ("scalar", "batched"):
        raise ValueError("mode must be scalar or batched")
    if batch_windows < 1:
        raise ValueError("batch_windows must be >= 1")
    batch: list[tuple[dict, list[int], list[int]]] = []

    def emit(items):
        scores = _score_batch(model, items)
        for (meta, _, y), values in zip(items, scores):
            yield dict(meta, policy=scorer.POLICY,
                       model_checkpoint_sha256=model_checkpoint_sha256,
                       arm=arm, seed=seed, tokenizer_sha256=tokenizer_sha256,
                       target_nll_nats=values)

    limit = 1 if mode == "scalar" else batch_windows
    for item in windows:
        batch.append(item)
        if len(batch) == limit:
            yield from emit(batch)
            batch = []
    if batch:
        yield from emit(batch)


def iter_plan_windows(documents: Iterable[tuple[dict, list[int]]]):
    for info, ids in documents:
        yield from scorer.windows(info["doc_sha256"], ids)


def score_documents(model: T64CSHybrid,
                    documents: Iterable[tuple[dict, list[int]]], *,
                    mode: str, batch_windows: int,
                    model_checkpoint_sha256: str, arm: str, seed: int,
                    tokenizer_sha256: str) -> Iterator[dict]:
    return score_windows(model, iter_plan_windows(documents), mode=mode,
                         batch_windows=batch_windows,
                         model_checkpoint_sha256=model_checkpoint_sha256,
                         arm=arm, seed=seed, tokenizer_sha256=tokenizer_sha256)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", required=True, type=Path)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--mode", choices=("scalar", "batched"), required=True)
    p.add_argument("--batch-windows", type=int, default=16)
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    if a.threads < 1:
        p.error("--threads must be >= 1")
    torch.set_num_threads(a.threads)
    plan = json.loads(a.plan.read_text(encoding="utf8"))
    candidate = validate_candidate_plan(a.candidate, plan, a.arm)
    anchor = a.arm == "A0'"
    model, checkpoint_sha, ckpt = load_model(a.checkpoint)
    validate_frozen_q16_arm_config(ckpt["arch_config"], a.arm)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf8") as f:
        for row in score_documents(model, scorer.iter_source_docs(a.candidate, student="8k" if anchor else "16k"),
                                   mode=a.mode, batch_windows=a.batch_windows,
                                   model_checkpoint_sha256=checkpoint_sha,
                                   arm=a.arm, seed=a.seed,
                                   tokenizer_sha256=plan["tokenizer_sha256"]):
            json.dump(row, f, sort_keys=True, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
