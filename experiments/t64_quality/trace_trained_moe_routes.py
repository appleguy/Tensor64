#!/usr/bin/env python3
"""Read-only, provenance-gated T64-CS trained MoE router tracer.

Records *real router decisions* for the last token of each growing
teacher-forced, causally masked prefix. No checkpoint mutation, no training,
and no fabricated routes. A checkpoint lacking trained MoE experts is
rejected. Compare as paired samples to frozen held-out quality baselines;
router IDs alone do NOT establish inference quality or generative speed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid


def routes_for_prefix(model: T64CSHybrid, prefix: torch.Tensor) -> dict:
    """One genuine (last-token) router decision per effective layer step.

    All previous prefix positions are recomputed and ignored; do not call
    this a cached native decode. For per_layer routing, repeated passes are
    labeled REUSED, never invented as a new independent router call.
    """
    cfg = model.cfg
    if cfg.use_moe is not True or model.routers is None:
        raise ValueError("model has no MoE router")
    if model.training or prefix.ndim != 2 or prefix.shape[0] != 1 or prefix.shape[1] < 1:
        raise ValueError("requires model.eval() and one nonempty prefix batch")
    if prefix.shape[1] > cfg.max_seq_len:
        raise ValueError("prefix exceeds trained position capacity")
    observed = []
    original = model._route

    def spy(router_id: int, h: torch.Tensor):
        idx, w, balance, z = original(router_id, h)
        # The final row belongs to the final prefix position (batch=1).
        last_ids = [int(v) for v in idx[-1].detach().cpu().tolist()]
        last_weights = [float(v) for v in w[-1].detach().cpu().tolist()]
        observed.append((router_id, last_ids, last_weights))
        return idx, w, balance, z

    # Assign for only the lifetime of this single forward. Restore on any
    # failure and do not change any parameters or training state.
    model._route = spy
    try:
        with torch.inference_mode():
            model(prefix)
    finally:
        model._route = original

    P = cfg.n_physical_layers
    G = cfg.n_groups
    R = model.active_loops
    expected_calls = G * P * (R if cfg.route_mode == "per_step" else 1)
    if len(observed) != expected_calls:
        raise ValueError(f"router invocation count drift: {len(observed)} != {expected_calls}")
    calls = iter(observed)
    tied = {}
    steps = []
    for g in range(G):
        for rep in range(R):
            for physical in range(P):
                step = (g * cfg.loops + rep) * P + physical
                router_id = step if cfg.route_mode == "per_step" else g * P + physical
                layer_key = g * P + physical
                actually_called = cfg.route_mode == "per_step" or rep == 0
                if actually_called:
                    seen_router, experts, weights = next(calls)
                    if seen_router != router_id:
                        raise ValueError(f"router invocation order drift {seen_router} != {router_id}")
                    if len(experts) != cfg.top_k or len(set(experts)) != cfg.top_k:
                        raise ValueError("invalid topk selections")
                    tied[layer_key] = (experts, weights)
                else:
                    experts, weights = tied[layer_key]
                steps.append({
                    "effective_step": step,
                    "physical_layer": layer_key,
                    "recurrent_pass": rep,
                    "router_id": router_id,
                    "router_invoked": actually_called,
                    "expert_ids": list(experts),
                    "expert_weights": [round(v, 8) for v in weights],
                })
    return {"prefix_length": int(prefix.shape[1]), "events": steps}


def measured_routes(model: T64CSHybrid, ids: list[int], *,
                    min_prefix: int, max_tokens: int) -> list[dict]:
    if min_prefix < 1 or max_tokens < 1:
        raise ValueError("positive trace interval required")
    if len(ids) < min_prefix:
        raise ValueError("not enough validation tokens")
    was_training = model.training
    old_loops = model.active_loops
    model.eval()
    model.active_loops = model.cfg.loops
    try:
        results = []
        for end in range(min_prefix, min(model.cfg.max_seq_len, len(ids),
                                         min_prefix + max_tokens - 1) + 1):
            prefix = torch.tensor([ids[:end]], dtype=torch.long,
                                  device=next(model.parameters()).device)
            results.append(routes_for_prefix(model, prefix))
        return results
    finally:
        model.active_loops = old_loops
        model.train(was_training)


def trace_report(checkpoint: Path, data_dir: Path, *, domains: tuple[str, ...],
                 min_prefix: int, max_tokens: int, min_steps: int) -> dict:
    if checkpoint.name == "latest.pt":
        raise ValueError("refuse optimizer/full resume checkpoint; use a model-only ckpt_step_*.pt or final.pt")
    try:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError("checkpoint not safe/model-only-loadable") from exc
    if ckpt.get("arch") != T64CSHybrid.arch_name:
        raise ValueError("not a T64-CS model checkpoint")
    cfg = T64CSConfig(**ckpt["arch_config"])
    if not cfg.use_moe or cfg.top_k not in (1, 2):
        raise ValueError("checkpoint has no trained MoE routing")
    if ckpt.get("step", 0) < min_steps:
        raise ValueError("not enough MoE training steps for this experiment")
    model = T64CSHybrid(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.enable_qat(bool(ckpt.get("qat_enabled", False)))
    model.eval()
    tok_path = data_dir / "tokenizer" / "tokenizer.json"
    token_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    if token_sha != "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66":
        raise ValueError("tokenizer drift; refusing dataset mismatch")
    samples = {}
    for domain in domains:
        if domain not in ("fineweb", "tinystories", "instruct"):
            raise ValueError("unrecognized held-out domain")
        source = data_dir / f"val_{domain}.bin"
        mm = np.memmap(source, dtype=np.uint16, mode="r")
        ids = [int(x) for x in mm[:min(cfg.max_seq_len, min_prefix+max_tokens-1)]]
        samples[domain] = measured_routes(model, ids, min_prefix=min_prefix, max_tokens=max_tokens)
    events = [e for dom in samples.values() for tok in dom for e in tok["events"]]
    counts = {}
    for event in events:
        key = str(event["physical_layer"])
        counts.setdefault(key, {})
        for expert in event["expert_ids"]:
            counts[key][str(expert)] = counts[key].get(str(expert), 0) + 1
    return {
        "classification": "GENUINE_TRAINED_MOE_ROUTER_CHOICES_TEACHER_FORCED_PREFIXES_NOT_NATIVE_DECODE",
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "training_step": int(ckpt["step"]),
        "tokenizer_sha256": token_sha,
        "config": ckpt["arch_config"],
        "trace_token_steps": sum(len(x) for x in samples.values()),
        "physical_expert_histograms": counts,
        "domain_router_events": samples,
        "limits": [
            "This runs the actual learned routers on growing held-out teacher-forced prefixes, not free generated text",
            "Forward recomputes full prefix each step and is not a native KV-cached token decoder",
            "Traces include routing IDs/probabilities but never original private token IDs or strings",
            "Quality, safety and persona must be evaluated separately on matched held-out prompts",
            "No changes to checkpoint, training job, hardware state or SD card",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--min-prefix", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--min-trained-steps", type=int, default=1000)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    result = trace_report(a.checkpoint, a.data_dir,
                          domains=("fineweb","tinystories","instruct"),
                          min_prefix=a.min_prefix,
                          max_tokens=a.max_tokens,
                          min_steps=a.min_trained_steps)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k:result[k] for k in ("classification","training_step",
                                           "trace_token_steps")}, indent=2))


if __name__ == "__main__":
    main()
