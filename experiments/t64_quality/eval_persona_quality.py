#!/usr/bin/env python3
"""Automated Persona & Retro Lore Quality Evaluation Harness for Tensor64.

Evaluates trained model checkpoints against the 15-prompt canonical
retro assistant benchmark set (`persona/retro_persona_eval_set.json`).

Metrics:
- Era Grounding Score: Detection of authentic 1990s concepts/keywords.
- Anachronism Guard: Penalizes modern post-2005 references (HDMI, cloud, Wi-Fi, etc.).
- Diversity / Repetition: Trigram uniqueness ratio to detect degenerate looping.
- Qualitative Output Samples: Exports formatted Markdown report for human review.

Protocol v2 (2026-10-11):
- Checkpoint weights must load strictly.  v1 silently evaluated a randomly
  initialized model because `strict=False` hid a `model` vs
  `model_state_dict` key mismatch (the published 1.5/100 baseline is void).
- Each prompt is scored over `--samples` seeded generations (mean).
- Generation stops at EOS or at the start of a new `User:` turn.
- Items whose topic/keywords are covered by the synthetic persona training
  pool are reported as `seen`; the remaining items are `held_out`.  The
  held-out mean is the generalization score.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import re
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.t64_quality.model import T64Q1LMHeadModel, T64Q1Config
from experiments.t64_quality.pretraining_quality_eval import (
    MoECandidateModel,
    EngramCandidateModel,
    RecurrentCandidateModel,
)

SYNTH_PATH = REPO_ROOT / "training_material/synthesize_retro_persona.py"
_STOPWORDS = {
    "the", "a", "to", "of", "and", "in", "is", "what", "how", "do", "i", "my", "does", "why", "you", "it",
    "for", "on", "me", "can", "are", "was", "were", "did", "with", "an", "or", "that", "this", "one", "need", "about",
}


def load_eval_set(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation set not found at {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_synth_pool() -> List[Tuple[str, str]]:
    spec = importlib.util.spec_from_file_location("synthesize_retro_persona", SYNTH_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return [(q, a) for _, pairs in mod.ALL_CATEGORIES for q, a in pairs]


def seen_item_ids(items: List[Dict[str, Any]], pool: List[Tuple[str, str]]) -> Set[str]:
    """Items whose question overlaps a training question (>=30% content words)
    or whose target keywords are >=50% present in one training answer."""
    words = lambda t: set(re.findall(r"[a-z0-9]+", t.lower())) - _STOPWORDS
    seen = set()
    for item in items:
        q = item["prompt"].split("User:", 1)[-1].split("\nAssistant", 1)[0]
        qw = words(q)
        q_overlap = max(len(qw & words(pq)) / max(1, len(qw)) for pq, _ in pool)
        kws = item.get("target_keywords", [])
        kw_cover = max(sum(k.lower() in pa.lower() for k in kws) / max(1, len(kws)) for _, pa in pool)
        if q_overlap >= 0.30 or kw_cover >= 0.50:
            seen.add(item["id"])
    return seen


def calculate_trigram_diversity(tokens: List[int]) -> float:
    """Calculate ratio of unique trigrams to total trigrams (1.0 = zero repetition)."""
    if len(tokens) < 4:
        return 1.0
    trigrams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
    return len(set(trigrams)) / len(trigrams)


def load_model_from_checkpoint(path: Path, device: torch.device, vocab_size: int) -> Tuple[nn.Module, Dict[str, Any]]:
    """Rebuild the architecture recorded in a checkpoint and load weights strictly."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        raise KeyError(f"{path}: no 'model_state_dict' or 'model' entry (keys: {list(ckpt)[:8]})")

    arch = ckpt.get("arch")
    if arch == "t64cs_hybrid":
        from experiments.t64_quality.t64cs_hybrid import build_model

        model = build_model(ckpt["arch_config"])
    else:
        raw_cfg = ckpt.get("config")
        if isinstance(raw_cfg, dict):
            cfg = T64Q1Config(**raw_cfg)
        elif raw_cfg is not None:
            cfg = raw_cfg
        else:
            cfg = T64Q1Config(vocab_size=vocab_size, max_seq_len=256)
        if any("experts" in k for k in state_dict):
            model = MoECandidateModel(cfg, num_experts=16, expert_ffn=512, top_k=2)
        elif any("step_embed" in k for k in state_dict):
            model = RecurrentCandidateModel(cfg, n_physical_layers=4, iterations=3)
        elif any("engram" in k for k in state_dict):
            model = EngramCandidateModel(cfg)
        else:
            model = T64Q1LMHeadModel(cfg)

    model.load_state_dict(state_dict, strict=True)
    if hasattr(model, "set_qat_scale"):
        model.set_qat_scale(ckpt.get("qat_scale", "fp32"))
    meta = {k: ckpt[k] for k in ("step", "tokens_seen", "arch", "qat_enabled", "qat_scale") if k in ckpt}
    return model.to(device).eval(), meta


@torch.no_grad()
def generate_response(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 96,
    temperature: float = 0.7,
    top_k: int = 40,
    seed: Optional[int] = None,
) -> Tuple[str, List[int]]:
    """Autoregressively sample; stop at EOS or when the model opens a new User turn."""
    model.eval()
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)
    curr = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    new_tokens: List[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)

    for _ in range(max_new_tokens):
        out = model(curr)
        logits = out[0] if isinstance(out, tuple) else out
        next_logits = logits[:, -1, :].float() / max(1e-5, temperature)
        if top_k > 0:
            v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            next_logits[next_logits < v[:, [-1]]] = -float("Inf")
        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1, generator=gen)
        tok_id = next_token.item()
        if eos_id is not None and tok_id == eos_id:
            break
        curr = torch.cat([curr, next_token], dim=1)
        new_tokens.append(tok_id)
        if "\nUser:" in tokenizer.decode(new_tokens[-6:]):
            break

    continuation = tokenizer.decode(new_tokens, skip_special_tokens=True)
    cut = continuation.find("\nUser:")
    if cut >= 0:
        continuation = continuation[:cut]
    return continuation.strip(), new_tokens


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


def run_persona_eval(
    model: nn.Module,
    tokenizer: Any,
    items: List[Dict[str, Any]],
    device: torch.device,
    max_new_tokens: int = 96,
    temperature: float = 0.7,
    samples: int = 3,
    seed: int = 1996,
    seen_ids: Optional[Set[str]] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    seen_ids = seen_ids if seen_ids is not None else seen_item_ids(items, load_synth_pool())
    results = []
    for i, item in enumerate(items):
        runs = []
        for k in range(samples):
            cont, toks = generate_response(
                model, tokenizer, item["prompt"], device,
                max_new_tokens=max_new_tokens, temperature=temperature, seed=seed + 1000 * i + k,
            )
            runs.append(evaluate_prompt(item, cont, toks))
        best = runs[0]
        res = dict(best)
        res["score"] = round(sum(r["score"] for r in runs) / len(runs), 1)
        res["sample_scores"] = [r["score"] for r in runs]
        res["split"] = "seen" if item["id"] in seen_ids else "held_out"
        results.append(res)
        if verbose:
            print(f"  [{i + 1:2d}/{len(items)}] ({res['score']:5.1f} pts, {res['split']}) {item['id']}: {best['continuation'][:70]!r}")

    mean = lambda xs: round(sum(xs) / len(xs), 1) if xs else None
    domain_scores: Dict[str, List[float]] = {}
    for r in results:
        domain_scores.setdefault(r["domain"], []).append(r["score"])
    return {
        "protocol": "v2",
        "overall_score": mean([r["score"] for r in results]),
        "held_out_score": mean([r["score"] for r in results if r["split"] == "held_out"]),
        "seen_score": mean([r["score"] for r in results if r["split"] == "seen"]),
        "domain_scores": {k: mean(v) for k, v in domain_scores.items()},
        "settings": {"max_new_tokens": max_new_tokens, "temperature": temperature, "samples": samples, "seed": seed},
        "evaluations": results,
    }


def write_markdown(summary: Dict[str, Any], label: str, out_md: Path) -> None:
    md_lines = [
        "# Tensor64 Retro Persona & Lore Evaluation Report",
        "",
        f"- **Date**: {summary['timestamp']}",
        f"- **Checkpoint**: `{label}`",
        f"- **Protocol**: {summary['protocol']} ({summary['settings']})",
        f"- **Overall Persona Quality Score**: **{summary['overall_score']:.1f} / 100**",
        f"- **Held-out items**: **{summary['held_out_score']} / 100**; seen-topic items: {summary['seen_score']} / 100",
        "",
        "## Domain Performance Summary",
        "",
        "| Knowledge Domain | Evaluated Prompts | Mean Score (0–100) | Status |",
        "| :--- | :---: | :---: | :--- |",
    ]
    counts: Dict[str, int] = {}
    for r in summary["evaluations"]:
        counts[r["domain"]] = counts.get(r["domain"], 0) + 1
    for dom, m_sc in summary["domain_scores"].items():
        status = "🟢 Strong" if m_sc >= 60.0 else ("🟡 Developing" if m_sc >= 30.0 else "🔴 Untrained")
        md_lines.append(f"| {dom} | {counts[dom]} | {m_sc:.1f} | {status} |")

    md_lines.extend(["", "---", "", "## Qualitative Generation Samples (first sample per prompt)", ""])
    for r in summary["evaluations"]:
        md_lines.append(f"### `{r['id']}` ({r['domain']}, {r['split']}) — Score: {r['score']}/100 (samples {r['sample_scores']})")
        md_lines.append("**Prompt:**")
        md_lines.append(f"> {r['prompt'].replace(chr(10), ' ')}")
        md_lines.append("")
        md_lines.append("**Generated Continuation:**")
        md_lines.append(f"```text\n{r['continuation']}\n```")
        md_lines.append(f"- *Target Concepts Matched*: `{', '.join(r['matched_targets']) or 'None'}`")
        if r["matched_negatives"]:
            md_lines.append(f"- ⚠️ *Anachronisms Detected*: `{', '.join(r['matched_negatives'])}`")
        md_lines.append(f"- *Trigram Diversity*: `{r['diversity_ratio'] * 100:.1f}%`")
        md_lines.append("")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")


def load_tokenizer(path: str) -> Any:
    from transformers import PreTrainedTokenizerFast

    tok_path = Path(path)
    if tok_path.is_dir():
        return PreTrainedTokenizerFast.from_pretrained(str(tok_path))
    if tok_path.is_file():
        return PreTrainedTokenizerFast(tokenizer_file=str(tok_path))
    return PreTrainedTokenizerFast(tokenizer_file=str(REPO_ROOT / "experiments/t64_quality/tokenizer.json"))


def main():
    parser = argparse.ArgumentParser(description="Evaluate Retro Persona and Trivia Quality")
    parser.add_argument("--eval-set", type=str, default=str(REPO_ROOT / "persona/retro_persona_eval_set.json"))
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt model checkpoint")
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer", help="Tokenizer directory or json")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--qat", choices=["auto", "on", "off"], default="auto",
                        help="Evaluate with INT4 fake-quant weights (auto: as recorded in checkpoint)")
    parser.add_argument("--output-json", type=str, default="results/persona_eval_results.json")
    parser.add_argument("--output-md", type=str, default="results/PERSONA_EVAL_REPORT.md")
    args = parser.parse_args()

    device = torch.device(args.device)
    items = load_eval_set(Path(args.eval_set))
    tokenizer = load_tokenizer(args.tokenizer)
    print(f"[*] {len(items)} prompts, tokenizer vocab {len(tokenizer)}")

    model, meta = load_model_from_checkpoint(Path(args.checkpoint), device, len(tokenizer))
    qat = args.qat == "on" or (args.qat == "auto" and bool(meta.get("qat_enabled")))
    if hasattr(model, "enable_qat"):
        model.enable_qat(qat)
    print(f"[*] Loaded {args.checkpoint} strictly ({meta}); qat={qat}")

    summary = run_persona_eval(
        model, tokenizer, items, device,
        max_new_tokens=args.max_new_tokens, temperature=args.temperature, samples=args.samples, verbose=True,
    )
    summary.update({
        "timestamp": dt.datetime.now().astimezone().isoformat(),
        "checkpoint": args.checkpoint,
        "checkpoint_meta": {k: v for k, v in meta.items() if isinstance(v, (int, float, str, bool))},
        "qat": qat,
    })
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown(summary, args.checkpoint, Path(args.output_md))
    print(f"\n[+] Overall {summary['overall_score']}/100 | held-out {summary['held_out_score']} | seen {summary['seen_score']}")
    print(f"    {out_json.resolve()}\n    {Path(args.output_md).resolve()}")


if __name__ == "__main__":
    main()
