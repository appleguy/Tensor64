"""Diagnostic script for T64-Q1 tokenizer, memmap encoding, and simulation delta.

Checks:
(a) Roundtrip decode(encode(x)) == x on raw validation documents per source.
(b) Decode 300-token slice straight from each memmap and inspect for dropped/missing words.
(c) Max token ID < 8192, dtype uint16, space prefix preservation.
(d) Generation decoding verification and simulation non-zero delta assertion.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure UTF-8 output
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import torch
from datasets import load_dataset
from transformers import PreTrainedTokenizerFast

from model import T64Q1Config, T64Q1LMHeadModel


def check_diagnostics(data_dir: Path, checkpoint_path: Path):
    tok_dir = data_dir / "tokenizer"
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))
    print(f"Loaded tokenizer. Vocab size: {len(tokenizer)}")

    # ---------------------------------------------------------
    # (a) Roundtrip decode(encode(x)) == x on 20 raw val docs per source
    # ---------------------------------------------------------
    print("\n--- (a) Roundtrip Checks (20 docs per source) ---")
    sources = {}

    # 1. TinyStories
    ts_val = load_dataset("roneneldan/TinyStories", split="validation[:20]")
    sources["TinyStories"] = [ex["text"] for ex in ts_val]

    # 2. FineWeb-Edu (streamed 20 docs after skip 50k)
    fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    fw_docs = []
    for i, ex in enumerate(fw_ds):
        if i < 50000:
            continue
        fw_docs.append(ex.get("text", ""))
        if len(fw_docs) >= 20:
            break
    sources["FineWeb-Edu"] = fw_docs

    # 3. Instruct (alpaca)
    ins_ds = load_dataset("yahma/alpaca-cleaned", split="train[45000:45020]")
    sources["Instruct"] = [
        f"User: {ex['instruction']}\nAssistant: {ex['output']}\n" for ex in ins_ds
    ]

    for sname, docs in sources.items():
        mismatches = 0
        total_chars = 0
        for doc in docs:
            total_chars += len(doc)
            enc = tokenizer.encode(doc, add_special_tokens=False)
            dec = tokenizer.decode(enc)
            if dec != doc:
                mismatches += 1
                if mismatches == 1:
                    print(f"  [{sname}] First mismatch snippet:")
                    print("    ORIG:", repr(doc[:80]))
                    print("    DEC :", repr(dec[:80]))
        print(f"  {sname:15s}: {len(docs) - mismatches}/{len(docs)} exact roundtrip matches ({mismatches} mismatches)")

    # ---------------------------------------------------------
    # (b) & (c) Check memmap slices straight from disk
    # ---------------------------------------------------------
    print("\n--- (b) & (c) Memmap Inspection ---")
    memmap_files = [
        "val_fineweb.bin",
        "val_tinystories.bin",
        "val_instruct.bin",
        "train_fineweb.bin",
        "train_tinystories.bin",
        "train_instruct.bin",
    ]

    for fname in memmap_files:
        fpath = data_dir / fname
        if not fpath.exists():
            print(f"  {fname}: NOT FOUND")
            continue
        data = np.memmap(fpath, dtype=np.uint16, mode="r")
        max_id = int(np.max(data[:500000])) if len(data) > 0 else 0
        min_id = int(np.min(data[:500000])) if len(data) > 0 else 0
        slice_300 = [int(t) for t in data[:300]]
        decoded_300 = tokenizer.decode(slice_300)
        
        print(f"  File: {fname}")
        print(f"    Size: {len(data):,} tokens | dtype: {data.dtype} | ID range: [{min_id}, {max_id}] (< 8192: {max_id < 8192})")
        print(f"    First 16 tokens: {slice_300[:16]}")
        print(f"    Decoded 300-token slice: {repr(decoded_300[:150])}")
        print()

    # ---------------------------------------------------------
    # (d) Generation Decode Path & Non-zero SimN64 Delta
    # ---------------------------------------------------------
    print("\n--- (d) Model Generation & SimN64 Non-zero Delta ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model = T64Q1LMHeadModel(ckpt.get("config", T64Q1Config(vocab_size=len(tokenizer))))
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        step = ckpt.get("step", 0)
        print(f"Loaded checkpoint from {checkpoint_path} (step {step:,})")

        # Test SimN64 non-zero delta
        x_dummy = torch.randint(0, len(tokenizer), (2, 64), device=device)
        model.enable_simulate_n64(False)
        with torch.no_grad():
            logits_float, loss_float = model(x_dummy, labels=x_dummy)

        model.enable_simulate_n64(True)
        with torch.no_grad():
            logits_sim, loss_sim = model(x_dummy, labels=x_dummy)

        logit_diff = (logits_float - logits_sim).abs().max().item()
        loss_diff = abs(loss_float.item() - loss_sim.item())
        print(f"  SimN64 Delta Check:")
        print(f"    Max |logit_float - logit_sim| : {logit_diff:.6f} (non-zero: {logit_diff > 0})")
        print(f"    Float Loss: {loss_float.item():.6f} | Sim Loss: {loss_sim.item():.6f} | Diff: {loss_diff:.8f}")

        # Check generation with greedy and sampled
        prompt = "Once upon a time, there was a little girl named Lily."
        enc = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
        gen = model.generate(enc, max_new_tokens=40, sample=False)
        dec_gen = tokenizer.decode(gen[0].tolist(), skip_special_tokens=True)
        print(f"\n  Generation test from prompt: {repr(prompt)}")
        print(f"    Greedy Output: {repr(dec_gen)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/t64q1"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/t64q1/checkpoint_pilot.pt"))
    args = parser.parse_args()
    check_diagnostics(args.data_dir, args.checkpoint)
