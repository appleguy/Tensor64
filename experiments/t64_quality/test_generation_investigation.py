"""Investigate generation logits vs full forward logits and token predictions."""

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from pathlib import Path
import torch
from transformers import PreTrainedTokenizerFast
from model import T64Q1Config, T64Q1LMHeadModel

def investigate(data_dir: Path, checkpoint_path: Path):
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(data_dir / "tokenizer"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = T64Q1LMHeadModel(ckpt.get("config", T64Q1Config(vocab_size=len(tokenizer))))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    sentence = "Once upon a time, there was a little girl named Lily. She loved to play with her toys"
    enc = tokenizer(sentence, return_tensors="pt")["input_ids"].to(device)
    tokens = enc[0].tolist()

    print(f"Tokens in sentence ({len(tokens)}):")
    for idx, t in enumerate(tokens):
        print(f"  Pos {idx:2d}: token {t:4d} -> {repr(tokenizer.decode([t]))}")

    # (a) Teacher-forced full-sequence forward
    with torch.no_grad():
        logits_full, _ = model(enc)
    
    top1_full = torch.argmax(logits_full[0], dim=-1).tolist()
    print("\n(a) Teacher-forced top-1 predictions at each position:")
    for idx in range(len(tokens) - 1):
        cur_tok = tokens[idx]
        actual_next = tokens[idx + 1]
        pred_tok = top1_full[idx]
        cur_str = repr(tokenizer.decode([cur_tok]))
        actual_str = repr(tokenizer.decode([actual_next]))
        pred_str = repr(tokenizer.decode([pred_tok]))
        match = "MATCH" if pred_tok == actual_next else "DIFF"
        print(f"  Pos {idx:2d} ({cur_str:12s}) -> Target: {actual_str:12s} | Pred: {pred_str:12s} ({match})")

    # (c) Compare generate()'s first-step logits to full-forward logits at same position
    # Prompt prefix: "Once upon a time, there was a little girl named Lily."
    prefix = "Once upon a time, there was a little girl named Lily."
    enc_pre = tokenizer(prefix, return_tensors="pt")["input_ids"].to(device)
    pre_len = enc_pre.shape[1]

    with torch.no_grad():
        logits_pre, _ = model(enc_pre)
    first_step_logits = logits_pre[0, -1, :]

    # In full forward, prefix end is at position pre_len - 1
    full_pos_logits = logits_full[0, pre_len - 1, :]
    diff = (first_step_logits - full_pos_logits).abs().max().item()
    print(f"\n(c) Max abs diff between prefix logits and full forward at pos {pre_len-1}: {diff:.8f}")

    # (b) generate() greedy from prefix
    gen_greedy = model.generate(enc_pre, max_new_tokens=25, sample=False)
    dec_greedy = tokenizer.decode(gen_greedy[0].tolist(), skip_special_tokens=True)
    print(f"\n(b) generate() greedy from prefix:")
    print(f"    {repr(dec_greedy)}")

if __name__ == "__main__":
    data_dir = Path("T:/z-scratch/t64q1/data")
    ckpt_path = Path("T:/z-scratch/t64q1/checkpoints/checkpoint_latest.pt")
    investigate(data_dir, ckpt_path)
