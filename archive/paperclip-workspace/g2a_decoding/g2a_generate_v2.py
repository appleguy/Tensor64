#!/usr/bin/env python3
"""UNCLEAN G2-A decoding-lever generation.

Extended copy of sco339/student_generate_v1.py (SHA-256 163e62d9aa090dbc26c86597a1e81bd157288db83ddd27d3a01e2d5cfa01c5c5).
Changes vs the original:
  - 8 decoding arms x {raw, chat} prompt formats (original: 2 conditions, raw only)
  - per-sample frozen seed derived from sha256(checkpoint|arm|format|prompt_id)
  - self-contained (inlines digest; residuals read from the pinned prompt file)
  - CPU-first; device selectable
No model, training-data or prompt changes. All outputs UNCLEAN (exploratory panel, not held-out).
"""
import argparse, hashlib, json
from pathlib import Path

ARMS = [
    {"name": "greedy",        "do_sample": False, "temperature": None, "top_p": None, "rep": None, "norep": None},
    {"name": "rep1.1",        "do_sample": False, "temperature": None, "top_p": None, "rep": 1.1,  "norep": None},
    {"name": "rep1.3",        "do_sample": False, "temperature": None, "top_p": None, "rep": 1.3,  "norep": None},
    {"name": "norep3",        "do_sample": False, "temperature": None, "top_p": None, "rep": None, "norep": 3},
    {"name": "norep4",        "do_sample": False, "temperature": None, "top_p": None, "rep": None, "norep": 4},
    {"name": "t0.7_p0.9",     "do_sample": True,  "temperature": 0.7,  "top_p": 0.9,  "rep": None, "norep": None},
    {"name": "t0.9_p0.9",     "do_sample": True,  "temperature": 0.9,  "top_p": 0.9,  "rep": None, "norep": None},
    {"name": "rep1.1_norep3", "do_sample": False, "temperature": None, "top_p": None, "rep": 1.1,  "norep": 3},
]
FORMATS = ["raw", "chat"]
CHAT_TEMPLATE = "User: {text}\nAssistant: "
MAX_NEW = 128

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def sample_seed(ckpt_tag: str, arm: str, fmt: str, prompt_id: str) -> int:
    h = hashlib.sha256(f"g2a|{ckpt_tag}|{arm}|{fmt}|{prompt_id}".encode("utf8")).hexdigest()
    return int(h[:8], 16)

def nucleus_mask(logits, top_p):
    import torch
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    keep_sorted = (cum - probs) <= top_p
    keep_sorted[0] = True
    keep = torch.zeros_like(logits, dtype=torch.bool)
    keep[sorted_idx] = keep_sorted
    return keep

def main():
    import torch
    from tokenizers import Tokenizer
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    from experiments.t64_quality.t64cs_hybrid import build_model, bf16_autocast

    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--checkpoint-sha', required=True)
    p.add_argument('--ckpt-tag', required=True, choices=['CE', 'KD', 'A2'])
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--tokenizer-sha', required=True)
    p.add_argument('--prompts', type=Path, required=True)
    p.add_argument('--prompts-sha', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)

    pins = ((a.checkpoint, a.checkpoint_sha), (a.tokenizer, a.tokenizer_sha), (a.prompts, a.prompts_sha))
    if any(digest(path) != sha for path, sha in pins):
        raise ValueError('pin mismatch')
    pdata = json.loads(a.prompts.read_text(encoding='utf8'))
    prompts = pdata['prompts']
    residuals = pdata.get('residuals', [])
    if len(prompts) != 20 or len({r['id'] for r in prompts}) != 20:
        raise ValueError('prompt count/identity')

    tok = Tokenizer.from_file(str(a.tokenizer))
    vocab = tok.get_vocab_size(with_added_tokens=True)
    if tok.token_to_id('\\n') != 0:
        raise ValueError('EOS mismatch')