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

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:
    torch = None

    class Dataset:  # type: ignore[no-redef]
        pass

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

try:
    from .retro_corpus import (
        sample_retro_dialogue_corpus,
        sample_retro_hardware_corpus,
        sample_retro_lore_corpus,
    )
except ImportError:
    from retro_corpus import (  # type: ignore[no-redef]
        sample_retro_dialogue_corpus,
        sample_retro_hardware_corpus,
        sample_retro_lore_corpus,
    )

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


class RetroMemmapDataset(Dataset):
    """Memory-mapped dataset sampling exactly according to T64-RetroV1 target mixture:
    - 15% Retro Hardware & Systems (train_retro_hw.bin)
    - 15% Retro Gaming Lore & Speedrun History (train_retro_lore.bin)
    - 35% Science & Factual QA (train_science.bin)
    - 25% Narrative & Grammatical Anchor (train_narrative.bin)
    - 10% Retro Assistant Dialogue (train_retro_dialogue.bin)
    """

    def __init__(self, data_dir: Path, seq_len: int = 512, epoch_length: int = 100000):
        self.seq_len = seq_len
        self.chunk_size = seq_len + 1
        self.epoch_length = epoch_length

        self.names = [
            "retro_hw",
            "retro_lore",
            "science",
            "narrative",
            "retro_dialogue",
        ]
        self.paths = [
            data_dir / "train_retro_hw.bin",
            data_dir / "train_retro_lore.bin",
            data_dir / "train_science.bin",
            data_dir / "train_narrative.bin",
            data_dir / "train_retro_dialogue.bin",
        ]
        self.memmaps = [np.memmap(p, dtype=np.uint16, mode="r") for p in self.paths]
        self.max_indices = [len(m) - self.chunk_size for m in self.memmaps]
        for idx, m_len in enumerate(self.max_indices):
            assert m_len > 0, f"Memmap {self.paths[idx].name} too small ({len(self.memmaps[idx])} tokens)"

        print(
            "RetroMemmapDataset initialized (T64-RetroV1 mixture):\n"
            + "\n".join(
                f"  - {name}: {len(m):,} tokens"
                for name, m in zip(self.names, self.memmaps)
            )
        )

    def __len__(self) -> int:
        return self.epoch_length

    def __getitem__(self, idx: int) -> Tuple[Any, Any]:
        # Exact cumulative probability distribution: 15 / 15 / 35 / 25 / 10
        r = np.random.random()
        if r < 0.15:
            stream_idx = 0
        elif r < 0.30:
            stream_idx = 1
        elif r < 0.65:
            stream_idx = 2
        elif r < 0.90:
            stream_idx = 3
        else:
            stream_idx = 4

        start = np.random.randint(0, self.max_indices[stream_idx])
        chunk = self.memmaps[stream_idx][start : start + self.chunk_size]
        if torch is not None:
            tokens = torch.from_numpy(chunk.astype(np.int64))
            x = tokens[:-1]
            y = tokens[1:]
            return x, y
        tokens_np = chunk.astype(np.int64)
        return tokens_np[:-1], tokens_np[1:]


def build_retro_splits(
    data_dir: Path,
    tokenizer: PreTrainedTokenizerFast,
    total_tokens: int = 100000000,
    val_tokens_per_source: int = 50000,
):
    """Build train and validation memmaps for the T64-RetroV1 corpus mixture."""
    print(f"\nBuilding T64-RetroV1 corpus splits (Total: {total_tokens:,} tokens)...")
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Retro Hardware & Systems (15%)
    n_hw = int(total_tokens * 0.15)
    train_hw_path = data_dir / "train_retro_hw.bin"
    val_hw_path = data_dir / "val_retro_hw.bin"
    if not val_hw_path.exists():
        print("  Generating val_retro_hw.bin...")
        encode_texts_to_file(
            sample_retro_hardware_corpus(1000),
            tokenizer,
            val_hw_path,
            target_tokens=val_tokens_per_source,
        )
    if not train_hw_path.exists() or train_hw_path.stat().st_size < n_hw * 2:
        print(f"  Generating train_retro_hw.bin ({n_hw:,} tokens)...")
        encode_texts_to_file(
            sample_retro_hardware_corpus(50000),
            tokenizer,
            train_hw_path,
            target_tokens=n_hw,
        )

    # 2. Retro Gaming Lore & Speedrun History (15%)
    n_lore = int(total_tokens * 0.15)
    train_lore_path = data_dir / "train_retro_lore.bin"
    val_lore_path = data_dir / "val_retro_lore.bin"
    if not val_lore_path.exists():
        print("  Generating val_retro_lore.bin...")
        encode_texts_to_file(
            sample_retro_lore_corpus(1000),
            tokenizer,
            val_lore_path,
            target_tokens=val_tokens_per_source,
        )
    if not train_lore_path.exists() or train_lore_path.stat().st_size < n_lore * 2:
        print(f"  Generating train_retro_lore.bin ({n_lore:,} tokens)...")
        encode_texts_to_file(
            sample_retro_lore_corpus(50000),
            tokenizer,
            train_lore_path,
            target_tokens=n_lore,
        )

    # 3. Science & Factual QA (35%)
    n_sci = int(total_tokens * 0.35)
    train_sci_path = data_dir / "train_science.bin"
    val_sci_path = data_dir / "val_science.bin"
    if load_dataset is not None:
        if not val_sci_path.exists():
            print("  Generating val_science.bin...")
            fw_stream = load_dataset(
                "HuggingFaceFW/fineweb-edu",
                name="sample-10BT",
                split="train",
                streaming=True,
            )

            def sci_val_gen():
                for ex in fw_stream:
                    text = ex.get("text", "")
                    if any(
                        kw in text.lower()
                        for kw in ["science", "physics", "biology", "chemistry", "mathematics", "computer"]
                    ):
                        yield text

            encode_texts_to_file(
                sci_val_gen(),
                tokenizer,
                val_sci_path,
                target_tokens=val_tokens_per_source,
            )
        if not train_sci_path.exists() or train_sci_path.stat().st_size < n_sci * 2:
            print(f"  Generating train_science.bin ({n_sci:,} tokens)...")
            fw_stream = load_dataset(
                "HuggingFaceFW/fineweb-edu",
                name="sample-10BT",
                split="train",
                streaming=True,
            )

            def sci_train_gen():
                for ex in fw_stream:
                    yield ex.get("text", "")

            encode_texts_to_file(
                sci_train_gen(),
                tokenizer,
                train_sci_path,
                target_tokens=n_sci,
            )

    # 4. Narrative & Grammatical Anchor (25%)
    n_nar = int(total_tokens * 0.25)
    train_nar_path = data_dir / "train_narrative.bin"
    val_nar_path = data_dir / "val_narrative.bin"
    if load_dataset is not None:
        if not val_nar_path.exists():
            print("  Generating val_narrative.bin...")
            ts_val = load_dataset("roneneldan/TinyStories", split="validation")

            def nar_val_gen():
                for ex in ts_val:
                    yield ex.get("text", "")

            encode_texts_to_file(
                nar_val_gen(),
                tokenizer,
                val_nar_path,
                target_tokens=val_tokens_per_source,
            )
        if not train_nar_path.exists() or train_nar_path.stat().st_size < n_nar * 2:
            print(f"  Generating train_narrative.bin ({n_nar:,} tokens)...")
            ts_train = load_dataset("roneneldan/TinyStories", split="train")

            def nar_train_gen():
                for ex in ts_train:
                    yield ex.get("text", "")

            encode_texts_to_file(
                nar_train_gen(),
                tokenizer,
                train_nar_path,
                target_tokens=n_nar,
            )

    # 5. Retro Assistant Dialogue (10%)
    n_dial = int(total_tokens * 0.10)
    train_dial_path = data_dir / "train_retro_dialogue.bin"
    val_dial_path = data_dir / "val_retro_dialogue.bin"
    if not val_dial_path.exists():
        print("  Generating val_retro_dialogue.bin...")
        encode_texts_to_file(
            sample_retro_dialogue_corpus(1000),
            tokenizer,
            val_dial_path,
            target_tokens=val_tokens_per_source,
        )
    if not train_dial_path.exists() or train_dial_path.stat().st_size < n_dial * 2:
        print(f"  Generating train_retro_dialogue.bin ({n_dial:,} tokens)...")
        encode_texts_to_file(
            sample_retro_dialogue_corpus(50000),
            tokenizer,
            train_dial_path,
            target_tokens=n_dial,
        )

    print("T64-RetroV1 splits completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/t64q1"))
    parser.add_argument("--mixture", choices=["q1_v1", "retro_v1"], default="q1_v1")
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

    if args.mixture == "retro_v1":
        build_retro_splits(args.data_dir, tok, total_tokens=args.train_tokens)
    else:
        build_validation_splits(args.data_dir, tok)
        if not args.val_only:
            build_training_splits(args.data_dir, tok, total_tokens=args.train_tokens)

