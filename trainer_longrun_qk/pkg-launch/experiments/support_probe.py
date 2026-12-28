"""Probe answerability from the last prompt state of a frozen S1 model.

Training rows carry a reply. Only the prompts and IDs of held rows are used.
Compare to first-token confidence on the same passes and saved free replies.
"""
import json

import torch

from experiments.evidence_practice import digest
from experiments.span_readout import frozen

TRAIN = 1024
PANELS = (("support256", 256), ("units128", 128), ("prose64", 64))


def ridge(states, labels):
    """Fit on the leading training rows only, with unit penalty on standardized features."""
    x = states.double()
    n = len(labels)
    y = torch.as_tensor(labels, device=x.device, dtype=x.dtype) * 2 - 1
    if n < 2 or n >= len(x) or y.sum() != 0:
        raise ValueError("Expected balanced binary training labels followed by held prompts")
    train = x[:n]
    mean = train.mean(0)
    scale = (train - mean).square().mean(0).sqrt().clamp_min(1e-8)
    features = (x - mean) / scale
    train = features[:n]
    # Minimize mean squared error to {-1, 1} plus the squared weight norm.
    regularizer = torch.eye(train.shape[1], dtype=x.dtype, device=x.device) * n
    weights = torch.linalg.solve(train.T @ train + regularizer, train.T @ y)
    scores = features @ weights
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite support scores")
    return scores, (scores[:n].sign() == y).double().mean().item()


@torch.no_grad()
def prompt_features(lm, prompts):
    """Use the last live position, even when other questions in the batch are longer."""
    inputs = [lm.tok_encode(p) for p in prompts]
    lengths = [len(ids) for ids in inputs]
    if min(lengths) < 1 or max(lengths) >= 128:
        raise ValueError("Expected a prompt with room for at least one reply token")
    states, confidence = [], []
    for offset in range(0, len(inputs), lm.batch_size):
        batch = inputs[offset:offset + lm.batch_size]
        hidden, logits = frozen(lm, batch)
        ix = torch.arange(len(batch), device=hidden.device)
        last = torch.tensor([len(ids) - 1 for ids in batch], device=hidden.device)
        states.append(hidden[ix, last].cpu())
        confidence.append(logits[ix, last].float().softmax(-1).amax(-1).cpu())
        del hidden, logits
    return torch.cat(states), torch.cat(confidence), lengths


def compare(lm, payload, expected):
    if digest(payload) != expected or lm.vocab.size != 4100:
        raise ValueError("Expected the selected support stream and KLM 4K")
    lines = payload.splitlines(keepends=True)
    rows = [json.loads(line) for line in lines]
    if len(rows) != TRAIN + sum(n for _, n in PANELS):
        raise ValueError("Wrong support panel sizes")
    train, held = rows[:TRAIN], rows[TRAIN:]
    if (any(set(row) != {"prompt", "reply"} or not row["reply"].strip() for row in train)
            or any("reply" in row for row in held) or len({r["id"] for r in held}) != len(held)):
        raise ValueError("Expected practice replies followed by distinct held IDs")
    prompts = [row["prompt"] for row in rows]
    if len(set(prompts)) != len(prompts):
        raise ValueError("Repeated support prompt")
    labels = [row["reply"].strip().casefold() != "unknown" for row in train]
    states, confidence, lengths = prompt_features(lm, prompts)
    scores, accuracy = ridge(states, labels)
    records, hashes = [], {"practice": digest(b"".join(lines[:TRAIN]))}
    start = TRAIN
    for panel, count in PANELS:
        end = start + count
        hashes[panel] = digest(b"".join(lines[start:end]))
        for i in range(start, end):
            records.append(dict(panel=panel, id=rows[i]["id"], prompt_tokens=lengths[i],
                                support_score=scores[i].item(), confidence=confidence[i].item()))
        start = end
    return dict(records=records, fit_accuracy=accuracy, train_rows=TRAIN, input_sha256=expected,
                streams_sha256=hashes, features=states.shape[1], penalty=1.0,
                confidence="max first-token probability", readout="last prompt state, standardized ridge")


# tensor64-training-lead · Codex GPT-6 · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
