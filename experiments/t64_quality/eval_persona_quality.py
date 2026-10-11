#!/usr/bin/env python3
"""Automated Persona & Retro Lore Quality Evaluation Harness for Tensor64.

Evaluates trained model checkpoints against the 15-prompt canonical
retro assistant benchmark set (`persona/retro_persona_eval_set.json`).

Metrics:
- Era Grounding Score: Detection of authentic 1990s concepts/keywords.
- Anachronism Guard: Penalizes modern post-2005 references (HDMI, cloud, Wi-Fi, etc.).
- Diversity / Repetition: Trigram uniqueness ratio to detect degenerate looping.
- Qualitative Output Samples: Exports formatted Markdown report for human review.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.t64_quality.model import T64Q1LMHeadModel, T64Q1Config
from experiments.t64_quality.pretraining_quality_eval import (
    DenseCandidateModel,
    MoECandidateModel,
    EngramCandidateModel,
    RecurrentCandidateModel,
)


def load_eval_set(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation set not found at {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def calculate_trigram_diversity(tokens: List[int]) -> float:
    """Calculate ratio of unique trigrams to total trigrams (1.0 = zero repetition)."""
    if len(tokens) < 4:
        return 1.0
    trigrams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
    return len(set(trigrams)) / len(trigrams)


@torch.no_grad()
def generate_response(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 48,
    temperature: float = 0.7,
    top_k: int = 40,
) -> Tuple[str, List[int]]:
    """Autoregressively generate next tokens for prompt."""
    model.eval()
    encoded = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    curr = encoded.clone()
    new_tokens = []

    for _ in range(max_new_tokens):
        out = model(curr)
        logits = out[0] if isinstance(out, tuple) else out
        next_logits = logits[:, -1, :] / max(1e-5, temperature)
        if top_k > 0:
            v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            next_logits[next_logits < v[:, [-1]]] = -float("Inf")
        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        curr = torch.cat([curr, next_token], dim=1)
        tok_id = next_token.item()
        new_tokens.append(tok_id)
        if hasattr(tokenizer, "eos_token_id") and tok_id == tokenizer.eos_token_id:
            break

    generated_text = tokenizer.decode(curr[0].tolist(), skip_special_tokens=True)
    # Extract only assistant continuation
    continuation = generated_text[len(prompt) :].strip() if generated_text.startswith(prompt) else generated_text
    return continuation, new_tokens


def evaluate_prompt(
    item: Dict[str, Any],
    continuation: str,
    gen_tokens: List[int],
) -> Dict[str, Any]:
    text_lower = continuation.lower()
    targets = item.get("target_keywords", [])
    negatives = item.get("negative_keywords", [])

    matched_targets = [k for k in targets if k.lower() in text_lower]
    matched_negatives = [k for k in negatives if k.lower() in text_lower]

    target_ratio = len(matched_targets) / max(1, len(targets))
    diversity = calculate_trigram_diversity(gen_tokens)

    # Composite score (0 to 100)
    score = (target_ratio * 70.0) + (diversity * 30.0) - (len(matched_negatives) * 25.0)
    score = max(0.0, min(100.0, score))

    return {
        "id": item["id"],
        "domain": item["domain"],
        "prompt": item["prompt"],
        "continuation": continuation,
        "matched_targets": matched_targets,
        "matched_negatives": matched_negatives,
        "target_hit_ratio": round(target_ratio, 3),
        "diversity_ratio": round(diversity, 3),
        "score": round(score, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Retro Persona and Trivia Quality")
    parser.add_argument(
        "--eval-set",
        type=str,
        default="persona/retro_persona_eval_set.json",
        help="Path to retro evaluation JSON set",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pt model checkpoint")
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer", help="Tokenizer directory or json")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--output-json", type=str, default="results/persona_eval_results.json")
    parser.add_argument("--output-md", type=str, default="results/PERSONA_EVAL_REPORT.md")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"[*] Loading evaluation set from {args.eval_set}...")
    eval_items = load_eval_set(Path(args.eval_set))
    print(f"    Loaded {len(eval_items)} evaluation prompts.")

    # Load tokenizer
    from transformers import PreTrainedTokenizerFast
    tok_path = Path(args.tokenizer)
    if tok_path.is_dir():
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tok_path))
    elif tok_path.is_file():
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tok_path))
    else:
        # Fallback to repo tokenizer
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(REPO_ROOT / "experiments/t64_quality/tokenizer.json"))
    print(f"[*] Loaded tokenizer with vocab size {len(tokenizer)}")

    # Load model
    if args.checkpoint and Path(args.checkpoint).is_file():
        ckpt_path = Path(args.checkpoint)
        print(f"[*] Loading checkpoint from {ckpt_path}...")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "config" in ckpt:
            raw_cfg = ckpt["config"]
            cfg = raw_cfg if hasattr(raw_cfg, "vocab_size") else (T64Q1Config(**raw_cfg) if isinstance(raw_cfg, dict) else raw_cfg)
        else:
            cfg = T64Q1Config(vocab_size=len(tokenizer), max_seq_len=256)

        # Detect model architecture type
        state_dict = ckpt.get("model_state_dict", ckpt)
        if any("experts" in k for k in state_dict.keys()):
            model = MoECandidateModel(cfg, num_experts=16, expert_ffn=512, top_k=2)
        elif any("step_embed" in k for k in state_dict.keys()):
            model = RecurrentCandidateModel(cfg, n_physical_layers=4, iterations=3)
        elif any("engram" in k for k in state_dict.keys()):
            model = EngramCandidateModel(cfg)
        else:
            model = T64Q1LMHeadModel(cfg)

        model.load_state_dict(state_dict, strict=False)
    else:
        print("[!] No checkpoint provided. Initializing baseline T64Q1LMHeadModel...")
        cfg = T64Q1Config(vocab_size=len(tokenizer), max_seq_len=256)
        model = T64Q1LMHeadModel(cfg)

    model.to(device)
    model.eval()

    print(f"[*] Executing evaluation sweep across {len(eval_items)} prompts...")
    results = []
    domain_scores: Dict[str, List[float]] = {}

    for i, item in enumerate(eval_items, 1):
        prompt = item["prompt"]
        continuation, gen_tokens = generate_response(
            model,
            tokenizer,
            prompt,
            device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        res = evaluate_prompt(item, continuation, gen_tokens)
        results.append(res)
        domain = item["domain"]
        domain_scores.setdefault(domain, []).append(res["score"])
        print(f"  [{i:2d}/{len(eval_items)}] ({res['score']:5.1f} pts) {item['id']}: {continuation[:60]}...")

    avg_score = sum(r["score"] for r in results) / max(1, len(results))

    # Build Markdown report
    md_lines = [
        "# Tensor64 Retro Persona & Lore Evaluation Report",
        "",
        f"- **Date**: {dt.datetime.now().astimezone().isoformat()}",
        f"- **Checkpoint**: `{args.checkpoint or 'Uninitialized Baseline'}`",
        f"- **Overall Persona Quality Score**: **{avg_score:.1f} / 100**",
        "",
        "## Domain Performance Summary",
        "",
        "| Knowledge Domain | Evaluated Prompts | Mean Score (0–100) | Status |",
        "| :--- | :---: | :---: | :--- |",
    ]

    for dom, scs in domain_scores.items():
        m_sc = sum(scs) / len(scs)
        status = "🟢 Strong" if m_sc >= 60.0 else ("🟡 Developing" if m_sc >= 30.0 else "🔴 Untrained")
        md_lines.append(f"| {dom} | {len(scs)} | {m_sc:.1f} | {status} |")

    md_lines.extend([
        "",
        "---",
        "",
        "## Qualitative Generation Samples",
        "",
    ])

    for r in results:
        md_lines.append(f"### `{r['id']}` ({r['domain']}) — Score: {r['score']}/100")
        md_lines.append(f"**Prompt:**")
        md_lines.append(f"> {r['prompt'].replace(chr(10), ' ')}")
        md_lines.append("")
        md_lines.append(f"**Generated Continuation:**")
        md_lines.append(f"```text\n{r['continuation']}\n```")
        md_lines.append(f"- *Target Concepts Matched*: `{', '.join(r['matched_targets']) or 'None'}`")
        if r["matched_negatives"]:
            md_lines.append(f"- ⚠️ *Anachronisms Detected*: `{', '.join(r['matched_negatives'])}`")
        md_lines.append(f"- *Trigram Diversity*: `{r['diversity_ratio'] * 100:.1f}%`")
        md_lines.append("")

    # Save Markdown and JSON outputs
    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({
            "timestamp": dt.datetime.now().astimezone().isoformat(),
            "checkpoint": args.checkpoint,
            "overall_score": round(avg_score, 1),
            "domain_scores": {k: round(sum(v) / len(v), 1) for k, v in domain_scores.items()},
            "evaluations": results,
        }, f, indent=2)

    print(f"\n[+] Persona evaluation completed! Overall score: {avg_score:.1f}/100")
    print(f"    Markdown report: {out_md.resolve()}")
    print(f"    JSON results:    {out_json.resolve()}")


if __name__ == "__main__":
    main()
