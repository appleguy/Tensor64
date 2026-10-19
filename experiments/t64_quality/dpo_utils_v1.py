"""Shared DPO tokenization, integrity and objective helpers for Tensor64 CS Hybrid."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.t64_quality.eval_english_facts_checkpoint_v2 import prompt_token_ids


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def response_ids(tokenizer, text: str, max_tokens: int = 96) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not text.strip():
        raise ValueError("empty response")
    if len(ids) > max_tokens:
        raise ValueError(f"response_over_{max_tokens}_tokens")
    eos = tokenizer.token_to_id("<|endoftext|>")
    if eos != 0:
        raise ValueError("frozen EOS token id changed")
    return [*ids, eos]


def pair_ids(tokenizer, prompt: str, chosen: str, rejected: str, max_new: int = 96) -> dict:
    prefix = prompt_token_ids(tokenizer, prompt)
    if not prefix:
        raise ValueError("empty prompt")
    chosen_ids = response_ids(tokenizer, chosen, max_new)
    rejected_ids = response_ids(tokenizer, rejected, max_new)
    return {"prompt_ids": prefix, "chosen_ids": chosen_ids, "rejected_ids": rejected_ids}


def sequence_logps(logits: torch.Tensor, token_ids: torch.Tensor,
                   lengths: list[int], prompt_lengths: list[int]) -> torch.Tensor:
    """Sum log p(response tokens | prompt) for right-padded rows; prompt targets are masked."""
    if (logits.ndim != 3 or token_ids.ndim != 2 or len(lengths) != len(prompt_lengths)
            or len(lengths) != logits.shape[0] or token_ids.shape[0] != logits.shape[0]):
        raise ValueError("invalid log-probability batch shapes")
    values = []
    for row, (length, prompt_length) in enumerate(zip(lengths, prompt_lengths)):
        if prompt_length < 1 or prompt_length >= length or length > token_ids.shape[1]:
            raise ValueError("invalid prompt/response boundary")
        # Logits at t-1 predict input token t; only response tokens, including EOS, contribute.
        targets = token_ids[row, prompt_length:length]
        pred_logits = logits[row, prompt_length - 1:length - 1].float()
        values.append(F.log_softmax(pred_logits, dim=-1).gather(-1, targets[:, None]).sum())
    return torch.stack(values)


def dpo_loss(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor,
             reference_chosen: torch.Tensor, reference_rejected: torch.Tensor,
             beta: float) -> dict[str, torch.Tensor]:
    if beta <= 0:
        raise ValueError("beta must be positive")
    chosen_reward = beta * (policy_chosen - reference_chosen)
    rejected_reward = beta * (policy_rejected - reference_rejected)
    logits = chosen_reward - rejected_reward
    return {
        "loss": -F.logsigmoid(logits).mean(),
        "reward_margin": (chosen_reward - rejected_reward).mean(),
        "reward_accuracy": (chosen_reward > rejected_reward).float().mean(),
        "chosen_log_probability": policy_chosen.mean(),
        "rejected_log_probability": policy_rejected.mean(),
        "chosen_reward": chosen_reward.mean(),
        "rejected_reward": rejected_reward.mean(),
        # Offline mean chosen-response log ratio; report as an estimate, not a held-out KL measurement.
        "policy_vs_reference_kl_estimate_chosen": (policy_chosen - reference_chosen).mean(),
    }
