"""Shared NumPy-only sampler-index access for the read-path tools.

The trainer sampler module imports PyTorch, but the index construction and
sampling order used here need only NumPy. A short-lived import shim lets these
tools use the sampler's read-only index implementation in the NumPy-only G2
environment without installing or importing PyTorch.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path
import sys
import types
from typing import Iterator

import numpy as np


DEFAULT_SEED = 1996
DEFAULT_SEQ_LEN = 256


@dataclass(frozen=True)
class DocRead:
    """One sampler-selected token window, expressed in root-file byte offsets."""

    sample_index: int
    family: str
    doc_ordinal: int
    token_start: int
    token_stop: int
    byte_start: int
    byte_length: int

    @property
    def token_count(self) -> int:
        return max(0, self.token_stop - self.token_start - 1)


def sampler_source_path() -> Path:
    return Path(__file__).resolve().parents[1] / "document_masked_sampler_v2.py"


def load_sampler_module():
    """Load the repository sampler with a temporary torch import shim."""
    source = sampler_source_path()
    if not source.is_file():
        raise FileNotFoundError(f"sampler source not found: {source}")
    name = "_t64_document_masked_sampler_v2_readonly"
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load sampler source: {source}")
    module = importlib.util.module_from_spec(spec)
    missing = object()
    previous = sys.modules.get("torch", missing)
    sys.modules["torch"] = types.ModuleType("torch")
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is missing:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = previous
    return module


def sampler_source_sha256() -> str:
    digest = hashlib.sha256()
    with sampler_source_path().open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_sampler(root: str | Path, view: str | Path, *, seed: int = DEFAULT_SEED,
                  seq_len: int = DEFAULT_SEQ_LEN):
    """Build the general-family view sampler without reading token payloads."""
    module = load_sampler_module()
    sampler = module.DocumentMaskedSamplerV2(
        Path(root),
        split="train",
        seq_len=seq_len,
        mix={"general": 1.0},
        seed=seed,
        view_indices={"general": Path(view)},
    )
    if sampler.mask["general"] is not None:
        raise ValueError("read-path replay expects the mask-free pretrain-only G2 root")
    return sampler


def iter_doc_reads(sampler, count: int, *, seed: int = DEFAULT_SEED,
                   seq_len: int = DEFAULT_SEQ_LEN, start: int = 0,
                   batch_size: int = 1) -> Iterator[DocRead]:
    """Yield sampler-equivalent windows from a fixed continuous RNG stream.

    The draw order mirrors DocumentMaskedSamplerV2.batch for a single family,
    single rank, and mask-free view. ``start`` is a zero-based sample index;
    skipped samples still consume the same RNG values so a range is stable.
    """
    if count < 0 or start < 0 or seq_len < 1 or batch_size < 1:
        raise ValueError("count, start, seq_len, and chunk_size must be valid")
    if count == 0:
        return

    names = sampler.names
    probs = sampler.probs
    rng = np.random.default_rng(seed)
    wanted_end = start + count
    sample_index = 0
    while sample_index < wanted_end:
        draws_in_batch = min(batch_size, wanted_end - sample_index)
        source = rng.choice(len(names), size=draws_in_batch, p=probs)
        for choice in source:
            family = names[int(choice)]
            docs = sampler.docs[family]
            cumulative = sampler.cumulative_starts[family]
            found = None
            for _attempt in range(64):
                draw = int(rng.integers(0, sampler.total_starts[family]))
                if sampler.binary_index[family]:
                    allowed_before, removed_prefix = sampler.excluded_start_offsets[family]
                    skipped = int(np.searchsorted(allowed_before, draw, side="right"))
                    if skipped:
                        draw += int(removed_prefix[skipped - 1])
                index = int(np.searchsorted(cumulative, draw, side="right"))
                lo, hi = docs[index]
                previous = int(cumulative[index - 1]) if index else 0
                token_start = lo + (draw - previous)
                token_stop = min(hi, token_start + seq_len + 1)
                if token_stop - token_start >= 2:
                    root_ordinal = (int(docs.ordinals[index])
                                    if hasattr(docs, "ordinals") else index)
                    found = DocRead(
                        sample_index=sample_index,
                        family=family,
                        doc_ordinal=root_ordinal,
                        token_start=token_start,
                        token_stop=token_stop,
                        byte_start=token_start * 2,
                        byte_length=(token_stop - token_start) * 2,
                    )
                    break
            if found is None:
                raise RuntimeError("sampler could not find a usable document window")
            if sample_index >= start:
                yield found
            sample_index += 1


def touch_window(token_map, read: DocRead) -> int:
    """Copy a selected uint16 token window as the trainer sampler does."""
    values = np.asarray(
        token_map[read.token_start:read.token_stop], dtype=np.int64
    )
    if len(values) != read.token_stop - read.token_start:
        raise IOError("short token window while reading sampler range")
    if not len(values):
        return 0
    return int(values[0]) ^ (int(values[-1]) << 16)
