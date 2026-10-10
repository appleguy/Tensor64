"""Data processing, Tokenizer training, and Memmap Dataset for T64-Q1.

Handles:
1. 8192-vocab Byte-level BPE tokenizer training on a mixed corpus:
   ~55% FineWeb-Edu, ~35% TinyStories, ~10% simple instruction turns.
2. Tokenization and building uint16 token memory-mapped files.
3. Fixed held-out validation splits per source (FineWeb-Edu, TinyStories, Instruct).
4. Zero-copy PyTorch Dataset reading from uint16 binary files with exact mixture weighting.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerFast

VOCAB_SIZE = 8192
EOS_TOKEN = "<|endoftext|>"
PAD_TOKEN = "<|pad|>"


def create_bpe_tokenizer() -> Tokenizer:
    """Create a Byte-level BPE tokenizer configuration."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def get_instruction_text(item: dict) -> str:
    """Format instruction item into clean User/Assistant turns."""
    if "instruction" in item and "output" in item:
        inst = item["instruction"].strip()
        inp = item.get("input", "").strip()
        out = item["output"].strip()
        if inp:
            return f"User: {inst}\n{inp}\nAssistant: {out}\n"
        return f"User: {inst}\nAssistant: {out}\n"
    elif "text" in item:
        return item["text"].strip() + "\n"
    return ""


def sample_tokenizer_corpus(
    n_fineweb: int = 25000,
    n_tinystories: int = 25000,
    n_instruct: int = 20000,
) -> Iterator[str]:
    """Yield raw texts from the three sources to train BPE vocabulary."""
    print(f"Sampling corpus for BPE tokenizer: {n_fineweb} FineWeb, {n_tinystories} TinyStories, {n_instruct} Instruct...")

    # 1. FineWeb-Edu (streamed)
    fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    fw_count = 0
    for ex in fw_ds:
        text = ex.get("text", "").strip()
        if text:
            yield text
            fw_count += 1
            if fw_count >= n_fineweb:
                break
    print(f"  Sampled {fw_count} FineWeb-Edu documents.")

    # 2. TinyStories
    ts_ds = load_dataset("roneneldan/TinyStories", split="train")
    ts_count = 0
    for ex in ts_ds:
        text = ex.get("text", "").strip()
        if text:
            yield text
            ts_count += 1
            if ts_count >= n_tinystories:
                break
    print(f"  Sampled {ts_count} TinyStories documents.")

    # 3. Simple instruction data (yahma/alpaca-cleaned)
    ins_ds = load_dataset("yahma/alpaca-cleaned", split="train")
    ins_count = 0
    for ex in ins_ds:
        text = get_instruction_text(ex)
        if text:
            yield text
            ins_count += 1
            if ins_count >= n_instruct:
                break
    print(f"  Sampled {ins_count} Instruction dialogues.")


def train_and_save_tokenizer(output_dir: Path) -> PreTrainedTokenizerFast:
    """Train new 8192-vocab BPE tokenizer and save to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tok_json_path = output_dir / "tokenizer.json"

    tokenizer = create_bpe_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=[EOS_TOKEN, PAD_TOKEN],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    corpus_iter = sample_tokenizer_corpus()
    print("Training Byte-level BPE tokenizer...")
    t0 = time.time()
    tokenizer.train_from_iterator(corpus_iter, trainer=trainer)
    print(f"BPE training complete in {time.time() - t0:.2f}s! Vocab size: {tokenizer.get_vocab_size()}")

    tokenizer.save(str(tok_json_path))

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token=EOS_TOKEN,
        eos_token=EOS_TOKEN,
        unk_token=EOS_TOKEN,
        pad_token=PAD_TOKEN,
    )
    fast_tok.save_pretrained(str(output_dir))
    print(f"Tokenizer saved to {output_dir}")
    return fast_tok


def encode_texts_to_file(
    texts: Iterator[str],
    tokenizer: PreTrainedTokenizerFast,
    out_file: Path,
    target_tokens: Optional[int] = None,
    batch_size: int = 1000,
) -> int:
    """Tokenize a stream of texts and append to a uint16 binary file."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    t0 = time.time()
    eos_id = tokenizer.eos_token_id

    buffer: List[str] = []
    with open(out_file, "wb") as f:
        for text in texts:
            if not text.strip():
                continue
            buffer.append(text)
            if len(buffer) >= batch_size:
                encodings = tokenizer(buffer, add_special_tokens=False)["input_ids"]
                # Append EOS token to each document
                flat = []
                for enc in encodings:
                    flat.extend(enc)
                    flat.append(eos_id)
                arr = np.array(flat, dtype=np.uint16)
                f.write(arr.tobytes())
                total_tokens += len(arr)
                buffer.clear()

                if target_tokens and total_tokens >= target_tokens:
                    break
                if total_tokens % 5000000 < len(arr):
                    rate = total_tokens / max(time.time() - t0, 1e-5)
                    print(f"  {out_file.name}: {total_tokens:,} tokens ({rate:.0f} tok/s)")

        if buffer and (not target_tokens or total_tokens < target_tokens):
            encodings = tokenizer(buffer, add_special_tokens=False)["input_ids"]
            flat = []
            for enc in encodings:
                flat.extend(enc)
                flat.append(eos_id)
            arr = np.array(flat, dtype=np.uint16)
            f.write(arr.tobytes())
            total_tokens += len(arr)

    print(f"Wrote {total_tokens:,} tokens to {out_file} in {time.time() - t0:.1f}s")
    return total_tokens


def build_validation_splits(data_dir: Path, tokenizer: PreTrainedTokenizerFast, target_val_tokens: int = 120000):
    """Build fixed held-out validation uint16 files for each source."""
    val_fw_path = data_dir / "val_fineweb.bin"
    val_ts_path = data_dir / "val_tinystories.bin"
    val_ins_path = data_dir / "val_instruct.bin"

    print(f"Building held-out validation splits ({target_val_tokens:,} tokens each)...")

    # 1. FineWeb-Edu validation
    if not val_fw_path.exists():
        fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        # Skip the first 50k used for tokenizer training to ensure clean holdout
        def fw_val_gen():
            count = 0
            for ex in fw_ds:
                count += 1
                if count <= 50000:
                    continue
                yield ex.get("text", "")
        encode_texts_to_file(fw_val_gen(), tokenizer, val_fw_path, target_tokens=target_val_tokens)

    # 2. TinyStories validation (using official validation split)
    if not val_ts_path.exists():
        ts_val = load_dataset("roneneldan/TinyStories", split="validation")
        def ts_val_gen():
            for ex in ts_val:
                yield ex.get("text", "")
        encode_texts_to_file(ts_val_gen(), tokenizer, val_ts_path, target_tokens=target_val_tokens)

    # 3. Instruction validation (last 5,000 examples of alpaca-cleaned)
    if not val_ins_path.exists():
        ins_val = load_dataset("yahma/alpaca-cleaned", split="train[45000:]")
        def ins_val_gen():
            for ex in ins_val:
                yield get_instruction_text(ex)
        encode_texts_to_file(ins_val_gen(), tokenizer, val_ins_path, target_tokens=target_val_tokens)


def build_training_splits(
    data_dir: Path,
    tokenizer: PreTrainedTokenizerFast,
    total_tokens: int = 250000000,  # 250M tokens (~500 MB) for initial pack
):
    """Build training uint16 memmaps for the 3 sources according to 55/35/10 target."""
    n_fw = int(total_tokens * 0.55)
    n_ts = int(total_tokens * 0.35)
    n_ins = int(total_tokens * 0.10)

    train_fw_path = data_dir / "train_fineweb.bin"
    train_ts_path = data_dir / "train_tinystories.bin"
    train_ins_path = data_dir / "train_instruct.bin"

    print(f"Building training token memmaps: FW={n_fw:,}, TS={n_ts:,}, INS={n_ins:,}...")

    # FineWeb-Edu (streamed, skip first 60k to avoid overlap with tok/val)
    if not train_fw_path.exists() or train_fw_path.stat().st_size < n_fw * 2:
        fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        def fw_train_gen():
            count = 0
            for ex in fw_ds:
                count += 1
                if count <= 60000:
                    continue
                yield ex.get("text", "")
        encode_texts_to_file(fw_train_gen(), tokenizer, train_fw_path, target_tokens=n_fw)

    # TinyStories (train split, skip first 30k)
    if not train_ts_path.exists() or train_ts_path.stat().st_size < n_ts * 2:
        ts_train = load_dataset("roneneldan/TinyStories", split="train")
        def ts_train_gen():
            count = 0
            for ex in ts_train:
                count += 1
                if count <= 30000:
                    continue
                yield ex.get("text", "")
        encode_texts_to_file(ts_train_gen(), tokenizer, train_ts_path, target_tokens=n_ts)

    # Instruction (train split, first 45,000 examples)
    if not train_ins_path.exists() or train_ins_path.stat().st_size < n_ins * 2:
        ins_train = load_dataset("yahma/alpaca-cleaned", split="train[:45000]")
        def ins_train_gen():
            # Cycle through if needed to reach n_ins tokens
            while True:
                for ex in ins_train:
                    yield get_instruction_text(ex)
        encode_texts_to_file(ins_train_gen(), tokenizer, train_ins_path, target_tokens=n_ins)


class MixedMemmapDataset(Dataset):
    """Memory-mapped dataset sampling exactly ~55% FineWeb, ~35% TinyStories, ~10% Instruct."""

    def __init__(self, data_dir: Path, seq_len: int = 512, epoch_length: int = 100000):
        self.seq_len = seq_len
        self.chunk_size = seq_len + 1  # 512 input + 1 next-token label
        self.epoch_length = epoch_length

        self.fw_path = data_dir / "train_fineweb.bin"
        self.ts_path = data_dir / "train_tinystories.bin"
        self.ins_path = data_dir / "train_instruct.bin"

        self.fw_data = np.memmap(self.fw_path, dtype=np.uint16, mode="r")
        self.ts_data = np.memmap(self.ts_path, dtype=np.uint16, mode="r")
        self.ins_data = np.memmap(self.ins_path, dtype=np.uint16, mode="r")

        self.fw_max_idx = len(self.fw_data) - self.chunk_size
        self.ts_max_idx = len(self.ts_data) - self.chunk_size
        self.ins_max_idx = len(self.ins_data) - self.chunk_size

        assert self.fw_max_idx > 0, "FineWeb memmap too small"
        assert self.ts_max_idx > 0, "TinyStories memmap too small"
        assert self.ins_max_idx > 0, "Instruction memmap too small"

        print(
            f"MixedMemmapDataset initialized: "
            f"FW={len(self.fw_data):,} tokens, TS={len(self.ts_data):,} tokens, INS={len(self.ins_data):,} tokens"
        )

    def __len__(self) -> int:
        return self.epoch_length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Draw source with probability 0.55, 0.35, 0.10
        r = np.random.random()
        if r < 0.55:
            start = np.random.randint(0, self.fw_max_idx)
            chunk = self.fw_data[start : start + self.chunk_size]
        elif r < 0.90:
            start = np.random.randint(0, self.ts_max_idx)
            chunk = self.ts_data[start : start + self.chunk_size]
        else:
            start = np.random.randint(0, self.ins_max_idx)
            chunk = self.ins_data[start : start + self.chunk_size]

        tokens = torch.from_numpy(chunk.astype(np.int64))
        x = tokens[:-1]
        y = tokens[1:]
        return x, y


class SingleMemmapValDataset(Dataset):
    """Validation dataset reading sequentially from a single source memmap."""

    def __init__(self, bin_path: Path, seq_len: int = 512, max_chunks: int = 200):
        self.seq_len = seq_len
        self.chunk_size = seq_len + 1
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        n_chunks = len(self.data) // self.chunk_size
        self.n_chunks = min(n_chunks, max_chunks)

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.chunk_size
        chunk = self.data[start : start + self.chunk_size]
        tokens = torch.from_numpy(chunk.astype(np.int64))
        x = tokens[:-1]
        y = tokens[1:]
        return x, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/t64q1"))
    parser.add_argument("--tokenizer-only", action="store_true")
    parser.add_argument("--val-only", action="store_true")
    parser.add_argument("--train-tokens", type=int, default=250000000)
    args = parser.parse_args()

    tok_dir = args.data_dir / "tokenizer"
    if not (tok_dir / "tokenizer.json").exists():
        tok = train_and_save_tokenizer(tok_dir)
    else:
        tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))
        print("Loaded existing tokenizer from", tok_dir)

    if args.tokenizer_only:
        exit(0)

    build_validation_splits(args.data_dir, tok)
    if not args.val_only:
        build_training_splits(args.data_dir, tok, total_tokens=args.train_tokens)
