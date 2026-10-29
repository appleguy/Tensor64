#!/usr/bin/env python3
"""Build and verify the CPU-only LFM2.5 Base 16K tokenizer transplant package.

This creates one common 16,384-entry tokenizer from the train-ranked LFM
Global-mass candidate, reserves all 124 native added tokens, and writes two
configuration/manifest variants for the tied 8B and 24B Base checkpoints.
It does not open model weights or claim that either checkpoint is trained.

Tokenizer semantics follow the pinned Hugging Face tokenizer.json files. The
LFM artifact uses ByteLevel BPE with ``ignore_merges=true``: a complete
pre-tokenized vocabulary match wins first, then the ordered merge list handles
unmatched pieces. See the upstream BPE implementation cited in the report.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import platform
import struct
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Callable, Iterable, Sequence


SOURCE_ROOT = Path(
    "/Volumes/NVM/Tensor64-Private/working/training_panel/"
    "lfm25_tokenizer_alignment_20261029"
)
PIN_ROOT = Path(
    "/Volumes/NVM/Tensor64-Private/working/training_panel/"
    "lfm25_distillation_sco139_v1/public_pins"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/Volumes/NVM/Tensor64-Private/working/training_panel/"
    "lfm25_vocab16k_20261029"
)

SOURCE_TOKENIZER_REL = Path("lfm25_8b_base_tokenizer.json")
CANDIDATE_REL = Path("results/lfm_global_mass16k.tokenizer.json")
MERGE_CLOSED_CANDIDATE_REL = Path("results/lfm_merge_closed16k.tokenizer.json")
COUNTS_REL = Path("results/train_lfm_counts.npy")
RANK_RECEIPT_REL = Path("results/rank_receipt.json")
HOST_RESULT_REL = Path("results/host_result.json")

SOURCE_TOKENIZER_SHA256 = "c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689"
CANDIDATE_SHA256 = "30939f88de1a7560f66a41e444d3fbe1c39f335eedb85854a90c9aeb7bb5e8eb"
MERGE_CLOSED_CANDIDATE_SHA256 = "4b23b78e0212212f729dfc88237c3e3acdc74c686ce7867b1707b363a8ba0a7d"
COUNTS_SHA256 = "1fffa879067d7d94d642c5d33e39361dbf43615df7d20f29973097e0ea046dfb"
RANK_RECEIPT_SHA256 = "2f5f12a0a54491722a06491a57ba616e9c56785e493fbe5fd1e74392506dbc2f"
HOST_RESULT_SHA256 = "adc0271d053d4ef7dd5ed9bb048fadca15eb33be7f7e8c9749c6200741f92451"
TRAIN_MEMBERSHIP_RECEIPT_SHA256 = "a0927c91cc72c7d3a636edcf10b8a6ee381cfd591d98db8e25ea42f2a80ddd8a"

TARGET_VOCAB_SIZE = 16_384
HIDDEN_SIZE = 2_048
SOURCE_MODEL_VOCAB_SIZE = 128_000
EXPECTED_SOURCE_EFFECTIVE_SIZE = 125_017
EXPECTED_ADDED_TOKENS = 124
EXPECTED_TARGET_ADDED_TOKENS = 124

MODEL_SPECS = {
    "8b": {
        "model_id": "LiquidAI/LFM2.5-8B-A1B-Base",
        "repo_revision": "52cbf00bba21d7b934ac033e34befb44ad558d89",
        "config_name": "LFM2.5-8B-A1B-Base.config.json",
        "config_sha256": "95073c73f8c3e2ff746a562cf5953059859db53620ebfe6f575430f6567e5aa3",
        "tokenizer_config_name": "LFM2.5-8B-A1B-Base.tokenizer_config.json",
        "tokenizer_config_sha256": "20e733ea2a34610118e22a41867b33595df15c26e8318c1c51f08beb79878c26",
    },
    "24b": {
        "model_id": "LiquidAI/LFM2.5-24B-A2B-Base",
        "repo_revision": "9156f24f4a227a259b09011f4e0295aa8f57db01",
        "config_name": "LFM2.5-24B-A2B-Base.config.json",
        "config_sha256": "01a93bd87e980b004824ac89aaf0af60768299ce382a3cf25de81dd9cc8289d5",
        "tokenizer_config_name": "LFM2.5-24B-A2B-Base.tokenizer_config.json",
        "tokenizer_config_sha256": "fe0dad1e6992b02c64988c9834e0cd1b7c0ccb70a5a002e10e27e0f285c96a3e",
    },
}

LFM_PRETOKENIZER_PATTERN = (
    "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|"
    "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|"
    "\\s*[\\r\\n]|\\s+(?!\\S)|\\s"
)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_json_bytes(value: Any, *, preserve_order: bool = False) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=not preserve_order,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def write_json(path: Path, value: Any, *, preserve_order: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = stable_json_bytes(value, preserve_order=preserve_order)
    path.write_bytes(raw)
    return sha256_bytes(raw)


def read_pinned_json(path: Path, expected_sha256: str) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    actual = sha256_bytes(raw)
    if actual != expected_sha256:
        raise ValueError(f"hash mismatch for {path}: expected {expected_sha256}, got {actual}")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value, actual


def effective_vocab(tokenizer: dict[str, Any]) -> tuple[dict[str, int], dict[int, str]]:
    """Union model.vocab and AddedTokens while rejecting conflicting aliases."""
    model = tokenizer.get("model")
    if not isinstance(model, dict) or not isinstance(model.get("vocab"), dict):
        raise ValueError("tokenizer must contain model.vocab")
    by_text: dict[str, int] = {}
    by_id: dict[int, str] = {}

    def add(text: Any, token_id: Any, origin: str) -> None:
        if not isinstance(text, str) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError(f"invalid {origin} token entry: {text!r} -> {token_id!r}")
        previous_id = by_text.get(text)
        previous_text = by_id.get(token_id)
        if previous_id is not None and previous_id != token_id:
            raise ValueError(
                f"token-ID collision: {text!r} maps to both {previous_id} and {token_id} ({origin})"
            )
        if previous_text is not None and previous_text != text:
            raise ValueError(
                f"ID {token_id} collision: {previous_text!r} and {text!r} ({origin})"
            )
        by_text[text] = token_id
        by_id[token_id] = text

    for text, token_id in model["vocab"].items():
        add(text, token_id, "model.vocab")
    for item in tokenizer.get("added_tokens", []):
        if not isinstance(item, dict):
            raise ValueError("added_tokens entries must be objects")
        add(item.get("content"), item.get("id"), "added_tokens")
    return by_text, by_id


def validate_contiguous_ids(by_id: dict[int, str], expected_size: int, name: str) -> None:
    expected = set(range(expected_size))
    actual = set(by_id)
    if actual != expected:
        missing = sorted(expected - actual)[:8]
        extra = sorted(actual - expected)[:8]
        raise ValueError(f"{name}: expected IDs 0..{expected_size - 1}; missing={missing}, extra={extra}")


def validate_bytelevel_pipeline(tokenizer: dict[str, Any], source: dict[str, Any]) -> None:
    if tokenizer.get("normalizer") != source.get("normalizer"):
        raise ValueError("target normalizer differs from the pinned LFM Base tokenizer")
    if tokenizer.get("pre_tokenizer") != source.get("pre_tokenizer"):
        raise ValueError("target pre-tokenizer differs from the pinned LFM Base tokenizer")
    if tokenizer.get("decoder") != source.get("decoder"):
        raise ValueError("target decoder differs from the pinned LFM Base tokenizer")
    if tokenizer.get("post_processor") != source.get("post_processor"):
        raise ValueError("target post-processor differs from the pinned LFM Base tokenizer")
    pre = tokenizer.get("pre_tokenizer", {})
    sequence = pre.get("pretokenizers", []) if isinstance(pre, dict) else []
    if not sequence or sequence[0].get("type") != "Split":
        raise ValueError("expected the LFM Base regex Split pre-tokenizer")
    regex = sequence[0].get("pattern", {}).get("Regex")
    if regex != LFM_PRETOKENIZER_PATTERN:
        raise ValueError(f"unexpected LFM Base pre-tokenizer regex: {regex!r}")
    if len(sequence) < 2 or sequence[1].get("type") != "ByteLevel":
        raise ValueError("expected the LFM Base ByteLevel pre-tokenizer stage")


def read_npy_u64(path: Path, expected_sha256: str) -> tuple[int, ...]:
    raw = path.read_bytes()
    actual_sha = sha256_bytes(raw)
    if actual_sha != expected_sha256:
        raise ValueError(f"counts hash mismatch: expected {expected_sha256}, got {actual_sha}")
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("train counts input is not a NumPy .npy file")
    major, minor = raw[6], raw[7]
    if (major, minor) == (1, 0):
        header_len = struct.unpack_from("<H", raw, 8)[0]
        header_start = 10
    elif major in (2, 3):
        header_len = struct.unpack_from("<I", raw, 8)[0]
        header_start = 12
    else:
        raise ValueError(f"unsupported .npy version {(major, minor)}")
    header = ast.literal_eval(raw[header_start : header_start + header_len].decode("latin1").strip())
    if header.get("descr") != "<u8" or header.get("fortran_order") is not False:
        raise ValueError(f"unexpected train count array schema: {header!r}")
    shape = header.get("shape")
    if not isinstance(shape, tuple) or len(shape) != 1:
        raise ValueError(f"expected a rank-one count array, got {shape!r}")
    count = shape[0]
    data_start = header_start + header_len
    if len(raw) != data_start + count * 8:
        raise ValueError(".npy byte length does not match its declared shape")
    return struct.unpack_from(f"<{count}Q", raw, data_start)


def byte_to_unicode() -> dict[int, str]:
    """GPT-2/Hugging Face ByteLevel byte alphabet, in original byte order."""
    visible = list(range(ord("!"), ord("~") + 1))
    visible += list(range(161, 173))
    visible += list(range(174, 256))
    codepoints = visible.copy()
    extra = 0
    for value in range(256):
        if value not in visible:
            visible.append(value)
            codepoints.append(256 + extra)
            extra += 1
    return {value: chr(codepoint) for value, codepoint in zip(visible, codepoints)}


BYTE_TO_UNICODE = byte_to_unicode()
UNICODE_TO_BYTE = {glyph: value for value, glyph in BYTE_TO_UNICODE.items()}


def _is_letter_or_number(char: str) -> bool:
    category = unicodedata.category(char)
    return category[0] in ("L", "N")


def split_lfm_pretokenizer(text: str) -> list[str]:
    """Deterministic port of the pinned LFM ByteLevel Split regex.

    The tokenizer's regex is the familiar byte-level pattern with Unicode
    letter/number classes and digit groups of one to three. Python's stdlib
    does not implement ``\\p{L}``, so these alternatives are scanned using
    Unicode general categories and the same left-to-right branch priority.
    """
    pieces: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        start = i

        # '(?i:[sdmt]|ll|ve|re)
        if text[i] == "'":
            suffix = text[i + 1 : i + 3].lower()
            if suffix[:1] in {"s", "d", "m", "t"}:
                i += 2
                pieces.append(text[start:i])
                continue
            if suffix in {"ll", "ve", "re"}:
                i += 3
                pieces.append(text[start:i])
                continue

        # [^\r\n\p{L}\p{N}]?\p{L}+
        j = i
        if text[j] not in "\r\n" and not _is_letter_or_number(text[j]):
            j += 1
        if j < n and unicodedata.category(text[j]).startswith("L"):
            j += 1
            while j < n and unicodedata.category(text[j]).startswith("L"):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue

        # \p{N}{1,3}
        if unicodedata.category(text[i]).startswith("N"):
            j = i
            while j < n and j - i < 3 and unicodedata.category(text[j]).startswith("N"):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue

        #  ?[^\s\p{L}\p{N}]+[\r\n]*
        j = i
        if text[j] == " " and j + 1 < n:
            j += 1
        if j < n and not text[j].isspace() and not _is_letter_or_number(text[j]):
            j += 1
            while j < n and not text[j].isspace() and not _is_letter_or_number(text[j]):
                j += 1
            while j < n and text[j] in "\r\n":
                j += 1
            pieces.append(text[i:j])
            i = j
            continue

        # \s*[\r\n] -- greedy whitespace through the last newline in its run.
        if text[i].isspace():
            j = i
            last_newline = -1
            while j < n and text[j].isspace():
                if text[j] in "\r\n":
                    last_newline = j
                j += 1
            if last_newline >= 0:
                j = last_newline + 1
                pieces.append(text[i:j])
                i = j
                continue
            # \s+(?!\S) only matches if the remaining suffix is whitespace.
            if all(ch.isspace() for ch in text[i:]):
                pieces.append(text[i:])
                break
            pieces.append(text[i : i + 1])
            i += 1
            continue

        # The preceding alternatives cover all Unicode letters/numbers and
        # whitespace. Anything left is a non-whitespace punctuation/symbol.
        # The punctuation alternative above should have consumed it; fail
        # loudly if the pattern port and artifact ever stop agreeing.
        raise ValueError(f"pre-tokenizer could not classify U+{ord(text[i]):04X} at offset {i}")
    if "".join(pieces) != text:
        raise AssertionError("pre-tokenizer did not preserve all input characters")
    return pieces


def _special_token_metadata(tokenizer: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[int, dict[str, Any]]]:
    by_text: dict[str, dict[str, Any]] = {}
    by_id: dict[int, dict[str, Any]] = {}
    for item in tokenizer.get("added_tokens", []):
        content = item["content"]
        token_id = item["id"]
        previous_text = by_text.get(content)
        previous_id = by_id.get(token_id)
        if previous_text is not None and previous_text["id"] != token_id:
            raise ValueError(f"added-token string has colliding IDs: {content!r}")
        if previous_id is not None and previous_id["content"] != content:
            raise ValueError(f"added-token ID collision at {token_id}")
        by_text[content] = item
        by_id[token_id] = item
    return by_text, by_id


class ByteLevelBPE:
    """Small deterministic reference encoder for the pinned tokenizer.json."""

    def __init__(self, tokenizer: dict[str, Any]):
        self.tokenizer = tokenizer
        self.vocab, self.id_to_text = effective_vocab(tokenizer)
        self.model = tokenizer["model"]
        if self.model.get("type") != "BPE":
            raise ValueError("only BPE tokenizer.json artifacts are supported")
        if self.model.get("unk_token") is not None:
            raise ValueError("unexpected unknown token; this path requires zero unknowns")
        if self.model.get("dropout") not in (None, 0, 0.0):
            raise ValueError("stochastic BPE dropout is not supported")
        if self.model.get("continuing_subword_prefix") is not None or self.model.get("end_of_word_suffix") is not None:
            raise ValueError("unexpected BPE prefix/suffix behavior is not supported")
        if self.model.get("fuse_unk", False) or self.model.get("byte_fallback", False):
            raise ValueError("unexpected BPE unknown/byte fallback mode is not supported")
        self.ignore_merges = bool(self.model.get("ignore_merges", False))
        self.added_by_text, self.added_by_id = _special_token_metadata(tokenizer)
        for item in self.added_by_text.values():
            if item.get("single_word", False) or item.get("lstrip", False) or item.get("rstrip", False):
                raise ValueError(f"unsupported AddedToken matching flags for {item['content']!r}")
            if item.get("normalized", False):
                raise ValueError(f"unexpected normalized AddedToken matching for {item['content']!r}")
        self._merge_ranks: dict[tuple[str, str], int] = {}
        for rank, pair in enumerate(self.model.get("merges", [])):
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(f"invalid merge entry at rank {rank}: {pair!r}")
            left, right = pair
            product = left + right
            if left not in self.vocab or right not in self.vocab or product not in self.vocab:
                raise ValueError(f"merge {rank} is not closed over vocabulary: {left!r} + {right!r}")
            self._merge_ranks.setdefault((left, right), rank)
        self._special_trie: dict[str, Any] = {}
        for token, token_id in self.vocab.items():
            if token not in self.added_by_text:
                continue
            node = self._special_trie
            for char in token:
                node = node.setdefault(char, {})
            node[None] = token_id

    def _split_added_tokens(self, text: str) -> list[tuple[str, int | None]]:
        """Yield plain spans and all AddedTokens, preferring longest at a start."""
        if not self._special_trie:
            return [(text, None)] if text else []
        out: list[tuple[str, int | None]] = []
        plain_start = 0
        i = 0
        while i < len(text):
            node = self._special_trie
            j = i
            best: tuple[int, int] | None = None
            while j < len(text) and text[j] in node:
                node = node[text[j]]
                j += 1
                token_id = node.get(None)
                if token_id is not None:
                    best = (j, token_id)
            if best is None:
                i += 1
                continue
            end, token_id = best
            if plain_start < i:
                out.append((text[plain_start:i], None))
            out.append((text[i:end], token_id))
            i = end
            plain_start = end
        if plain_start < len(text):
            out.append((text[plain_start:], None))
        return out

    def _merge_symbols(self, bytelevel_piece: str) -> list[str]:
        symbols = list(bytelevel_piece)
        if not symbols:
            return []
        for symbol in symbols:
            if symbol not in self.vocab:
                raise ValueError(f"unknown byte-level symbol {symbol!r}; byte fallback is disabled")
        while len(symbols) > 1:
            best_rank = None
            best_index = None
            for index in range(len(symbols) - 1):
                rank = self._merge_ranks.get((symbols[index], symbols[index + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_index = index
            if best_index is None:
                break
            index = best_index
            symbols[index : index + 2] = [symbols[index] + symbols[index + 1]]
        return symbols

    def merge_mapped_piece_ids(self, bytelevel_piece: str, *, allow_direct_match: bool = True) -> list[int]:
        """Tokenize one already-ByteLevel-mapped piece using BPE semantics."""
        if allow_direct_match and self.ignore_merges and bytelevel_piece in self.vocab:
            return [self.vocab[bytelevel_piece]]
        return [self.vocab[piece] for piece in self._merge_symbols(bytelevel_piece)]

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        for pretoken in split_lfm_pretokenizer(text):
            bytelevel = "".join(BYTE_TO_UNICODE[b] for b in pretoken.encode("utf-8"))
            ids.extend(self.merge_mapped_piece_ids(bytelevel))
        return ids

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("encode expects Unicode text")
        ids: list[int] = []
        for span, added_id in self._split_added_tokens(text):
            if added_id is None:
                ids.extend(self._encode_plain(span))
            else:
                ids.append(added_id)
        if any(token_id not in self.id_to_text for token_id in ids):
            raise AssertionError("encoder produced a token ID outside the effective vocabulary")
        return ids

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = False) -> str:
        output: list[str] = []
        pending_bytes = bytearray()

        def flush_bytes() -> None:
            if pending_bytes:
                output.append(bytes(pending_bytes).decode("utf-8", errors="strict"))
                pending_bytes.clear()

        for token_id in ids:
            if not isinstance(token_id, int) or token_id not in self.id_to_text:
                raise ValueError(f"unknown token ID {token_id!r}")
            added = self.added_by_id.get(token_id)
            if added is not None:
                flush_bytes()
                if skip_special_tokens and added.get("special", False):
                    continue
                output.append(added["content"])
                continue
            token = self.id_to_text[token_id]
            for glyph in token:
                try:
                    pending_bytes.append(UNICODE_TO_BYTE[glyph])
                except KeyError as error:
                    raise ValueError(f"token {token_id} contains non-ByteLevel glyph {glyph!r}") from error
        flush_bytes()
        return "".join(output)

    def decompose_piece_ids(self, bytelevel_piece: str) -> list[int]:
        """Fallback for a new target piece: split it with the source merge table."""
        if any(char not in UNICODE_TO_BYTE for char in bytelevel_piece):
            raise ValueError(f"new piece is not a valid ByteLevel string: {bytelevel_piece!r}")
        if bytelevel_piece in self.added_by_text:
            raise ValueError(f"special AddedToken lacks an exact source row: {bytelevel_piece!r}")
        ids = self.merge_mapped_piece_ids(bytelevel_piece, allow_direct_match=False)
        if not ids:
            raise ValueError(f"new piece decomposed to no source tokens: {bytelevel_piece!r}")
        return ids


def build_special_preserving_candidate(
    source_tokenizer: dict[str, Any],
    candidate: dict[str, Any],
    train_counts: Sequence[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reserve every source AddedToken while keeping exactly 16,384 IDs.

    Removed BPE pieces are selected by low train-only occurrence counts. All
    all 256 single-byte ByteLevel alphabet entries and all current candidate special tokens
    are protected. Remaining merge rules are preserved in original rank order
    when their operands and product remain present in the resulting vocab.
    """
    source_by_text, source_by_id = effective_vocab(source_tokenizer)
    candidate_by_text, candidate_by_id = effective_vocab(candidate)
    validate_contiguous_ids(source_by_id, EXPECTED_SOURCE_EFFECTIVE_SIZE, "source tokenizer")
    validate_contiguous_ids(candidate_by_id, TARGET_VOCAB_SIZE, "raw 16K candidate")
    if len(train_counts) != len(source_by_id):
        raise ValueError(f"train count length {len(train_counts)} != source tokenizer size {len(source_by_id)}")

    source_added, _ = _special_token_metadata(source_tokenizer)
    target_added, _ = _special_token_metadata(candidate)
    if len(source_added) != EXPECTED_ADDED_TOKENS:
        raise ValueError(f"expected {EXPECTED_ADDED_TOKENS} native AddedTokens, got {len(source_added)}")
    missing_added = [
        item for item in source_tokenizer["added_tokens"]
        if item["content"] not in candidate_by_text
    ]
    for item in source_tokenizer["added_tokens"]:
        content = item["content"]
        if content in candidate_by_text and content in target_added:
            if candidate_by_text[content] != target_added[content]["id"]:
                raise ValueError(f"candidate AddedToken ID differs from its vocabulary row: {content!r}")

    target_model = candidate["model"]
    candidate_vocab: dict[str, int] = dict(target_model["vocab"])
    missing = sorted(missing_added, key=lambda item: (item["id"], item["content"].encode("utf-8")))
    if not missing:
        raise ValueError("the candidate unexpectedly already contains every native AddedToken")

    protected_contents = {item["content"] for item in candidate.get("added_tokens", [])}
    removable: list[tuple[int, int, bytes, str]] = []
    for token, token_id in candidate_vocab.items():
        if token in protected_contents or len(token) == 1:
            continue
        source_id = source_by_text.get(token)
        if source_id is None:
            occurrence_count = 0
        else:
            occurrence_count = int(train_counts[source_id])
        removable.append((occurrence_count, token_id, token.encode("utf-8"), token))
    removable.sort()
    if len(removable) < len(missing):
        raise ValueError("not enough non-byte rows to reserve every native AddedToken")

    reserved = removable[: len(missing)]
    reserved_rows = []
    for item, slot in zip(missing, reserved):
        count, target_id, _token_bytes, old_piece = slot
        del candidate_vocab[old_piece]
        candidate_vocab[item["content"]] = target_id
        reserved_rows.append(
            {
                "target_id": target_id,
                "evicted_piece": old_piece,
                "train_count": count,
                "source_added_token_id": item["id"],
                "content": item["content"],
                "special": bool(item.get("special", False)),
            }
        )

    prepared = copy.deepcopy(candidate)
    prepared_model = prepared["model"]
    prepared_model["vocab"] = candidate_vocab
    prepared_model["merges"] = [
        pair
        for pair in prepared_model["merges"]
        if pair[0] in candidate_vocab and pair[1] in candidate_vocab and pair[0] + pair[1] in candidate_vocab
    ]
    target_id_by_text = {text: token_id for text, token_id in candidate_vocab.items()}
    prepared["added_tokens"] = []
    for item in source_tokenizer["added_tokens"]:
        content = item["content"]
        token_id = target_id_by_text.get(content)
        if token_id is None:
            raise ValueError(f"native AddedToken did not receive a target row: {content!r}")
        rewritten = dict(item)
        rewritten["id"] = token_id
        prepared["added_tokens"].append(rewritten)

    output_by_text, output_by_id = effective_vocab(prepared)
    validate_contiguous_ids(output_by_id, TARGET_VOCAB_SIZE, "special-preserving 16K tokenizer")
    if len(output_by_text) != TARGET_VOCAB_SIZE:
        raise ValueError("effective target vocabulary is not exactly 16,384 unique token strings")
    validate_bytelevel_pipeline(prepared, source_tokenizer)
    if len(prepared["added_tokens"]) != EXPECTED_TARGET_ADDED_TOKENS:
        raise ValueError("target did not preserve every native AddedToken")
    if len({item["content"] for item in prepared["added_tokens"]}) != EXPECTED_ADDED_TOKENS:
        raise ValueError("target AddedTokens contain duplicate text strings")
    if len({item["id"] for item in prepared["added_tokens"]}) != EXPECTED_ADDED_TOKENS:
        raise ValueError("target AddedTokens contain duplicate IDs")

    raw_bpe = ByteLevelBPE(prepared)
    if raw_bpe.model.get("unk_token") is not None:
        raise ValueError("unknown tokens are not permitted")
    details = {
        "raw_candidate_vocab_entries": len(candidate["model"]["vocab"]),
        "raw_candidate_added_tokens": len(candidate.get("added_tokens", [])),
        "raw_candidate_effective_entries": len(candidate_by_id),
        "native_added_tokens": len(source_tokenizer["added_tokens"]),
        "candidate_native_added_tokens_already_present": len(target_added),
        "reserved_added_token_rows": reserved_rows,
        "reserved_added_token_row_count": len(reserved_rows),
        "evicted_candidate_piece_count": len(reserved_rows),
        "merge_count_before": len(candidate["model"]["merges"]),
        "merge_count_after": len(prepared_model["merges"]),
        "merge_count_removed_for_vocabulary_closure": len(candidate["model"]["merges"]) - len(prepared_model["merges"]),
        "single_byte_bytelevel_rows_protected": sum(1 for token in candidate["model"]["vocab"] if len(token) == 1),
        "target_effective_entries": len(output_by_id),
        "all_ids_contiguous": True,
        "unknown_token": None,
        "merge_semantics": "ignore_merges=true; direct vocabulary match, otherwise ordered BPE merges",
    }
    return prepared, details


@dataclass(frozen=True)
class RowRef:
    target_id: int
    token: str
    kind: str
    source_row_ids: tuple[int, ...]
    weights: tuple[float, ...]


def build_row_map(
    source_vocab: dict[str, int],
    target_vocab: dict[str, int],
    decompose: Callable[[str], list[int]],
    *,
    target_added_tokens: set[str] | None = None,
) -> list[RowRef]:
    """Create a deterministic exact-row or mean-of-source-pieces mapping."""
    target_added_tokens = target_added_tokens or set()
    result: list[RowRef] = []
    by_id: dict[int, RowRef] = {}
    for token, target_id in sorted(target_vocab.items(), key=lambda pair: pair[1]):
        if token in source_vocab:
            refs = (source_vocab[token],)
            weights = (1.0,)
            kind = "exact"
        else:
            if token in target_added_tokens:
                raise ValueError(f"special AddedToken has no exact source row: {token!r}")
            refs = tuple(decompose(token))
            if not refs:
                raise ValueError(f"unmapped target token decomposed to no source rows: {token!r}")
            weights = tuple(1.0 / len(refs) for _ in refs)
            kind = "mean_of_source_pieces"
        row = RowRef(target_id, token, kind, refs, weights)
        if target_id in by_id:
            raise ValueError(f"unexpected target row ID collision at {target_id}")
        by_id[target_id] = row
        result.append(row)
    if sorted(by_id) != list(range(len(target_vocab))):
        raise ValueError("target row map does not cover contiguous target IDs")
    return result


def apply_row_map(source_rows: Sequence[Sequence[float]], row_map: Sequence[RowRef]) -> list[tuple[float, ...]]:
    """Apply a row map to a small fixture or CPU tensor-like row sequence."""
    output: list[tuple[float, ...]] = []
    hidden_size = len(source_rows[0]) if source_rows else 0
    for item in row_map:
        if len(item.source_row_ids) != len(item.weights):
            raise ValueError("row map source IDs and weights have different lengths")
        if any(source_id < 0 or source_id >= len(source_rows) for source_id in item.source_row_ids):
            raise ValueError(f"row map references a missing source row for {item.token!r}")
        if any(len(source_rows[source_id]) != hidden_size for source_id in item.source_row_ids):
            raise ValueError("source embedding rows do not share a hidden size")
        row = tuple(
            sum(float(source_rows[source_id][column]) * weight for source_id, weight in zip(item.source_row_ids, item.weights))
            for column in range(hidden_size)
        )
        output.append(row)
    return output


class SyntheticTiedModel:
    """Tiny fixture whose embedding and output head share one row object."""

    def __init__(self, config: dict[str, Any], tied_rows: list[tuple[float, ...]]):
        self.config = config
        self.embedding_weight = tied_rows
        self.lm_head_weight = tied_rows

    def logits(self, hidden: Sequence[float]) -> list[float]:
        return [sum(float(a) * float(b) for a, b in zip(hidden, row)) for row in self.lm_head_weight]


def run_synthetic_fixture() -> dict[str, Any]:
    source_vocab = {"a": 0, "b": 1, "ab": 2, "<|pad|>": 3}
    target_vocab = {"ab": 0, "ba": 1, "a": 2, "<|pad|>": 3}

    def decompose(token: str) -> list[int]:
        if token == "ba":
            return [source_vocab["b"], source_vocab["a"]]
        raise ValueError(f"synthetic fixture cannot decompose {token!r}")

    plan = build_row_map(
        source_vocab,
        target_vocab,
        decompose,
        target_added_tokens={"<|pad|>"},
    )
    source_rows = [
        (1.0, 2.0),
        (5.0, 8.0),
        (9.0, 11.0),
        (0.0, 0.0),
    ]
    target_rows = apply_row_map(source_rows, plan)
    small_config = {
        "vocab_size": len(target_vocab),
        "hidden_size": 2,
        "tie_word_embeddings": True,
        "bos_token_id": 2,
        "eos_token_id": 1,
        "pad_token_id": 3,
    }
    model = SyntheticTiedModel(small_config, target_rows)
    sample_logits = model.logits((1.0, -1.0))
    if target_rows[0] != source_rows[source_vocab["ab"]]:
        raise AssertionError("exact source row was not copied")
    if target_rows[1] != (3.0, 5.0):
        raise AssertionError("missing piece was not initialized by the source-row mean")
    if model.embedding_weight is not model.lm_head_weight:
        raise AssertionError("embedding and output head are not tied")
    if len(sample_logits) != small_config["vocab_size"]:
        raise AssertionError("logit width does not match vocab_size")
    return {
        "status": "PASS",
        "exact_copy_row": list(target_rows[0]),
        "decomposed_new_piece_row": list(target_rows[1]),
        "weight_tied_by_identity": model.embedding_weight is model.lm_head_weight,
        "config_vocab_size": small_config["vocab_size"],
        "logit_width": len(sample_logits),
        "logits": sample_logits,
    }


def model_special_ids(
    target_vocab: dict[str, int], added_token_contents: Iterable[str] | None = None
) -> dict[str, Any]:
    required = {
        "pad": "<|pad|>",
        "bos": "<|startoftext|>",
        "end_of_text": "<|endoftext|>",
        "turn_start": "<|im_start|>",
        "turn_end": "<|im_end|>",
        "eos": "<|im_end|>",
    }
    absent = [text for text in set(required.values()) if text not in target_vocab]
    if absent:
        raise ValueError(f"target tokenizer lacks required LFM special tokens: {absent}")
    result = {key: target_vocab[text] for key, text in required.items()}
    result["eot"] = result["turn_end"]
    result["eot_alias_of"] = "<|im_end|> (the upstream configured EOS and chat-turn end)"
    contents = set(added_token_contents or ())
    result["special_token_strings"] = {text: target_vocab[text] for text in sorted(contents)}
    return result


def patched_model_config(source_config: dict[str, Any], target_vocab: dict[str, int]) -> dict[str, Any]:
    config = copy.deepcopy(source_config)
    if config.get("hidden_size") != HIDDEN_SIZE:
        raise ValueError(f"model hidden_size changed: {config.get('hidden_size')}")
    if config.get("vocab_size") != SOURCE_MODEL_VOCAB_SIZE:
        raise ValueError(f"model source vocab_size changed: {config.get('vocab_size')}")
    if config.get("tie_word_embeddings") is not True:
        raise ValueError("source model is not tied; refusing tied-table row transplant")
    specials = model_special_ids(target_vocab)
    config["vocab_size"] = TARGET_VOCAB_SIZE
    config["pad_token_id"] = specials["pad"]
    config["bos_token_id"] = specials["bos"]
    config["eos_token_id"] = specials["eos"]
    return config


def params_and_storage(vocab_size: int, hidden_size: int, bytes_per_param: int = 2) -> dict[str, int | float]:
    params = vocab_size * hidden_size
    byte_count = params * bytes_per_param
    return {
        "unique_tied_embedding_parameters": params,
        "bf16_bytes": byte_count,
        "bf16_decimal_mb": byte_count / 1_000_000,
        "bf16_binary_mib": byte_count / (1024 * 1024),
    }


def row_map_json(row_map: Sequence[RowRef]) -> dict[str, Any]:
    counts = {
        "exact": sum(item.kind == "exact" for item in row_map),
        "mean_of_source_pieces": sum(item.kind == "mean_of_source_pieces" for item in row_map),
    }
    return {
        "schema": "tensor64-lfm25-tied-row-map-v1",
        "label": "CPU row-map plan; no pretrained weights were opened",
        "source_rows": SOURCE_MODEL_VOCAB_SIZE,
        "target_rows": len(row_map),
        "counts": counts,
        "initializer": "copy exact token bytes; otherwise uniform mean over source BPE decomposition rows",
        "rows": [
            {
                "target_id": item.target_id,
                "token": item.token,
                "kind": item.kind,
                "source_row_ids": list(item.source_row_ids),
                "weights": list(item.weights),
            }
            for item in row_map
        ],
    }


def create_manifest(
    key: str,
    source_config: dict[str, Any],
    source_config_sha: str,
    source_tokenizer_config_sha: str,
    target_config: dict[str, Any],
    target_config_sha: str,
    tokenizer_sha: str,
    tokenizer_config_sha: str,
    row_map_sha: str,
    target_tokenizer: dict[str, Any],
    row_plan: Sequence[RowRef],
    build_details: dict[str, Any],
) -> dict[str, Any]:
    model_spec = MODEL_SPECS[key]
    target_vocab, target_by_id = effective_vocab(target_tokenizer)
    source_vocab_rows = int(source_config["vocab_size"])
    source_effective = EXPECTED_SOURCE_EFFECTIVE_SIZE
    special = model_special_ids(
        target_vocab,
        (item["content"] for item in target_tokenizer["added_tokens"]),
    )
    row_counts = {
        "exact": sum(item.kind == "exact" for item in row_plan),
        "mean_of_source_pieces": sum(item.kind == "mean_of_source_pieces" for item in row_plan),
    }
    return {
        "schema": "tensor64-lfm25-base-vocab16k-manifest-v1",
        "evidence": "CPU implementation / synthetic proof / HOST tokenizer timing",
        "label": "UNCLEAN",
        "checkpoint_status": "NOT_TRAINED; actual model weights were not loaded or written",
        "model": {
            "model_id": model_spec["model_id"],
            "repo_revision": model_spec["repo_revision"],
            "source_config_sha256": source_config_sha,
            "source_tokenizer_config_sha256": source_tokenizer_config_sha,
            "source_tokenizer_sha256": SOURCE_TOKENIZER_SHA256,
            "architecture": source_config["architectures"][0],
            "model_type": source_config["model_type"],
            "hidden_size": source_config["hidden_size"],
            "source_vocab_size": source_config["vocab_size"],
            "target_vocab_size": target_config["vocab_size"],
            "tie_word_embeddings": source_config["tie_word_embeddings"],
            "target_config_sha256": target_config_sha,
            "target_config_fields_changed": ["vocab_size", "pad_token_id", "bos_token_id", "eos_token_id"],
        },
        "tokenizer": {
            "candidate_name": "LFM Global-mass 16K",
            "candidate_source_sha256": CANDIDATE_SHA256,
            "source_tokenizer_sha256": SOURCE_TOKENIZER_SHA256,
            "target_tokenizer_sha256": tokenizer_sha,
            "target_tokenizer_config_sha256": tokenizer_config_sha,
            "source_effective_entries": source_effective,
            "source_model_vocab_size": source_vocab_rows,
            "target_effective_entries": len(target_by_id),
            "target_native_added_tokens": len(target_tokenizer["added_tokens"]),
            "target_bytelevel_pretokenizer_equal_to_source": True,
            "target_normalizer": target_tokenizer.get("normalizer"),
            "unknown_token": None,
            "merge_count": len(target_tokenizer["model"]["merges"]),
            "special_token_ids": special["special_token_strings"],
            "special_aliases": {key: value for key, value in special.items() if key != "special_token_strings"},
        },
        "row_map": {
            "sha256": row_map_sha,
            "source_row_count": SOURCE_MODEL_VOCAB_SIZE,
            "target_row_count": len(row_plan),
            "counts": row_counts,
            "weight_tying": "one shared embedding/output matrix; lm_head references embedding rows",
            "fallback": "uniform mean of source rows from ByteLevel BPE decomposition; the selected artifact has no unmatched pieces",
        },
        "tied_embedding_storage": {
            "source": params_and_storage(SOURCE_MODEL_VOCAB_SIZE, HIDDEN_SIZE),
            "target": params_and_storage(TARGET_VOCAB_SIZE, HIDDEN_SIZE),
            "parameter_reduction": SOURCE_MODEL_VOCAB_SIZE * HIDDEN_SIZE - TARGET_VOCAB_SIZE * HIDDEN_SIZE,
            "parameter_reduction_fraction": 1 - TARGET_VOCAB_SIZE / SOURCE_MODEL_VOCAB_SIZE,
        },
        "construction_provenance": {
            "candidate_host_result_sha256": HOST_RESULT_SHA256,
            "rank_receipt_sha256": RANK_RECEIPT_SHA256,
            "train_membership_receipt_sha256": TRAIN_MEMBERSHIP_RECEIPT_SHA256,
            "train_counts_sha256": COUNTS_SHA256,
            "construction": "LFM occurrence ranking on all pinned train documents; candidate rebuilt from train-only counts",
            "documents": 218_963,
            "utf8_bytes": 897_138_352,
            "selection_basis": "raw candidate train-role boundary/valid-target rate only; selection and confirmation roles were not used to select",
            "raw_candidate_train_metrics": {
                "lfm_global_mass16k": {
                    "documents": 4096,
                    "utf8_bytes": 16_344_028,
                    "bytes_per_student_token": 4.299578908212934,
                    "boundary_coverage": 0.9149742891198795,
                    "structural_valid_target_rate": 0.9148825730871563,
                },
                "lfm_merge_closed16k": {
                    "documents": 4096,
                    "utf8_bytes": 16_344_028,
                    "bytes_per_student_token": 4.152095910609166,
                    "boundary_coverage": 0.8821136022063186,
                    "structural_valid_target_rate": 0.8819908062486586,
                },
            },
            "final_special_preserving_variant_remeasured": False,
            "data_integrity_label": "UNCLEAN / owner-accepted residual risk",
            "residuals": [
                "Legacy General-root 178 train and 4 validation hits remain unmapped.",
                "297 train and 2 Q16 selection lexical candidates excluded, not independently dispositioned.",
                "No semantic/source-family or SFT all-turn scan; no clean-data claim.",
                "Stage A is selection and Stage B is confirmation, not train; never cache either for training.",
            ],
            "lockbox_used": False,
        },
        "reserved_special_token_rows": build_details["reserved_added_token_row_count"],
        "reserved_row_plan_sha256": sha256_bytes(stable_json_bytes(build_details["reserved_added_token_rows"])),
        "model_config_sha256": target_config_sha,
    }


def _train_receipt_metadata() -> tuple[dict[str, Any], dict[str, Any], tuple[int, ...]]:
    rank, rank_sha = read_pinned_json(SOURCE_ROOT / RANK_RECEIPT_REL, RANK_RECEIPT_SHA256)
    host, host_sha = read_pinned_json(SOURCE_ROOT / HOST_RESULT_REL, HOST_RESULT_SHA256)
    counts = read_npy_u64(SOURCE_ROOT / COUNTS_REL, COUNTS_SHA256)
    if rank.get("label") != "UNCLEAN" or host.get("label") != "UNCLEAN":
        raise ValueError("training provenance receipt lost its UNCLEAN label")
    if rank.get("train_receipt_sha256") != TRAIN_MEMBERSHIP_RECEIPT_SHA256:
        raise ValueError("rank receipt no longer pins the expected train membership receipt")
    if rank.get("counts_sha256") != COUNTS_SHA256:
        raise ValueError("rank receipt count artifact hash does not match")
    if host.get("construction") != "LFM occurrence ranking on all pinned train documents; rebuilt candidates, not claimed byte-identical to historical candidates":
        raise ValueError("candidate construction provenance changed")
    if rank.get("documents") != 218_963 or rank.get("utf8_bytes") != 897_138_352:
        raise ValueError("train-only tokenizer provenance counts changed")
    return rank, host, counts


def _load_model_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    source_tokenizer, _ = read_pinned_json(SOURCE_ROOT / SOURCE_TOKENIZER_REL, SOURCE_TOKENIZER_SHA256)
    candidate, _ = read_pinned_json(SOURCE_ROOT / CANDIDATE_REL, CANDIDATE_SHA256)
    merge_closed_candidate, _ = read_pinned_json(
        SOURCE_ROOT / MERGE_CLOSED_CANDIDATE_REL,
        MERGE_CLOSED_CANDIDATE_SHA256,
    )
    configs: dict[str, dict[str, Any]] = {}
    for key, spec in MODEL_SPECS.items():
        config, _ = read_pinned_json(PIN_ROOT / spec["config_name"], spec["config_sha256"])
        tokenizer_config, _ = read_pinned_json(PIN_ROOT / spec["tokenizer_config_name"], spec["tokenizer_config_sha256"])
        if config.get("hidden_size") != HIDDEN_SIZE or config.get("tie_word_embeddings") is not True:
            raise ValueError(f"{spec['model_id']} config geometry changed")
        if config.get("vocab_size") != SOURCE_MODEL_VOCAB_SIZE:
            raise ValueError(f"{spec['model_id']} source vocab size changed")
        if tokenizer_config.get("bos_token") != "<|startoftext|>" or tokenizer_config.get("eos_token") != "<|im_end|>":
            raise ValueError(f"{spec['model_id']} special token names changed")
        if tokenizer_config.get("pad_token") != "<|pad|>":
            raise ValueError(f"{spec['model_id']} pad token changed")
        configs[key] = {"config": config, "tokenizer_config": tokenizer_config}
    validate_bytelevel_pipeline(candidate, source_tokenizer)
    validate_bytelevel_pipeline(merge_closed_candidate, source_tokenizer)
    _merge_vocab, merge_by_id = effective_vocab(merge_closed_candidate)
    validate_contiguous_ids(merge_by_id, TARGET_VOCAB_SIZE, "merge-closed 16K comparison candidate")
    source_vocab, source_id_to_text = effective_vocab(source_tokenizer)
    validate_contiguous_ids(source_id_to_text, EXPECTED_SOURCE_EFFECTIVE_SIZE, "source LFM2.5 tokenizer")
    if len(source_tokenizer.get("added_tokens", [])) != EXPECTED_ADDED_TOKENS:
        raise ValueError("source tokenizer no longer has the expected 124 added tokens")
    return source_tokenizer, candidate, configs


def _target_config_and_tokenizer_config(
    model_config: dict[str, Any],
    tokenizer_config: dict[str, Any],
    target_vocab: dict[str, int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    config = patched_model_config(model_config, target_vocab)
    tokenizer_cfg = copy.deepcopy(tokenizer_config)
    tokenizer_cfg["bos_token"] = "<|startoftext|>"
    tokenizer_cfg["eos_token"] = "<|im_end|>"
    tokenizer_cfg["pad_token"] = "<|pad|>"
    return config, tokenizer_cfg


def _build_actual_row_map(
    source_tokenizer: dict[str, Any], target_tokenizer: dict[str, Any]
) -> tuple[list[RowRef], dict[str, int]]:
    source_vocab, _ = effective_vocab(source_tokenizer)
    target_vocab, _ = effective_vocab(target_tokenizer)
    source_encoder = ByteLevelBPE(source_tokenizer)
    target_added = {item["content"] for item in target_tokenizer.get("added_tokens", [])}
    plan = build_row_map(
        source_vocab,
        target_vocab,
        source_encoder.decompose_piece_ids,
        target_added_tokens=target_added,
    )
    if len(plan) != TARGET_VOCAB_SIZE:
        raise ValueError(f"row map produced {len(plan)} rows, expected {TARGET_VOCAB_SIZE}")
    if any(item.kind != "exact" for item in plan):
        # This is a valid general fallback but the selected source-derived
        # candidate is expected to be a byte-exact subset plus native tokens.
        pass
    return plan, target_vocab


SAMPLE_TEXTS = {
    "normal": "The quick brown fox jumps over 13 lazy dogs.\nA short CPU tokenizer check.",
    "digits": "0 1 12 123 1234 2026-10-29 3.14159 9876543210",
    "utf8": "naïve café — 東京の天気はどうですか？ Δ=0.125",
    "specials": "<|startoftext|><|im_start|>user\nHi 123<|im_end|>",
}


def benchmark_pair(source_tokenizer: dict[str, Any], target_tokenizer: dict[str, Any], repeat: int = 20) -> dict[str, Any]:
    results: dict[str, Any] = {
        "evidence": "HOST CPU reference implementation timing; not GPU or N64 timing",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "repeat_per_case_per_trial": repeat,
        "trials": 3,
        "tokenizers": {},
    }
    for label, tokenizer in (("source_125k", source_tokenizer), ("target_16k", target_tokenizer)):
        encoder = ByteLevelBPE(tokenizer)
        case_results = {}
        for case, text in SAMPLE_TEXTS.items():
            ids = encoder.encode(text)
            if encoder.decode(ids) != text:
                raise AssertionError(f"runtime fixture failed round-trip for {label}/{case}")
            timings = []
            for _ in range(3):
                start = time.perf_counter_ns()
                token_total = 0
                for _ in range(repeat):
                    token_total += len(encoder.encode(text))
                elapsed = time.perf_counter_ns() - start
                timings.append(elapsed)
            best_median_ns = median(timings)
            bytes_per_iteration = len(text.encode("utf-8"))
            case_results[case] = {
                "text_codepoints": len(text),
                "utf8_bytes": bytes_per_iteration,
                "tokens_per_iteration": len(ids),
                "median_trial_seconds": best_median_ns / 1_000_000_000,
                "median_bytes_per_second": bytes_per_iteration * repeat / (best_median_ns / 1_000_000_000),
                "median_tokens_per_second": len(ids) * repeat / (best_median_ns / 1_000_000_000),
            }
        results["tokenizers"][label] = case_results
    return results


def build_package(output_root: Path = DEFAULT_OUTPUT_ROOT, benchmark_repeat: int = 20) -> dict[str, Any]:
    source_tokenizer, candidate, configs = _load_model_inputs()
    rank_receipt, host_result, train_counts = _train_receipt_metadata()
    source_vocab, source_by_id = effective_vocab(source_tokenizer)
    candidate_vocab, candidate_by_id = effective_vocab(candidate)
    validate_contiguous_ids(source_by_id, EXPECTED_SOURCE_EFFECTIVE_SIZE, "source tokenizer")
    validate_contiguous_ids(candidate_by_id, TARGET_VOCAB_SIZE, "raw candidate")

    target_tokenizer, build_details = build_special_preserving_candidate(
        source_tokenizer,
        candidate,
        train_counts,
    )
    target_vocab, target_by_id = effective_vocab(target_tokenizer)
    row_plan, target_vocab = _build_actual_row_map(source_tokenizer, target_tokenizer)
    row_data = row_map_json(row_plan)
    if row_data["counts"]["exact"] != TARGET_VOCAB_SIZE:
        raise ValueError("the selected tokenizer should map every target piece exactly to a source row")

    output_root.mkdir(parents=True, exist_ok=True)
    target_tokenizer_path = output_root / "lfm25_base_globalmass16k.tokenizer.json"
    tokenizer_sha = write_json(target_tokenizer_path, target_tokenizer, preserve_order=True)
    row_map_sha = write_json(output_root / "tied_embedding_row_map.json", row_data)

    target_configs: dict[str, dict[str, Any]] = {}
    config_shas: dict[str, str] = {}
    tokenizer_config_shas: dict[str, str] = {}
    manifests: dict[str, dict[str, Any]] = {}
    manifest_shas: dict[str, str] = {}
    for key, spec in MODEL_SPECS.items():
        source_config = configs[key]["config"]
        source_tokenizer_config = configs[key]["tokenizer_config"]
        source_config_sha = sha256_file(PIN_ROOT / spec["config_name"])
        source_tokenizer_config_sha = sha256_file(PIN_ROOT / spec["tokenizer_config_name"])
        target_config, target_tokenizer_config = _target_config_and_tokenizer_config(
            source_config, source_tokenizer_config, target_vocab
        )
        target_configs[key] = target_config
        tokenizer_config_path = output_root / f"tokenizer_config_{key}.json"
        tokenizer_config_sha = write_json(tokenizer_config_path, target_tokenizer_config)
        tokenizer_config_shas[key] = tokenizer_config_sha
        config_path = output_root / f"config_{key}.json"
        config_sha = write_json(config_path, target_config)
        config_shas[key] = config_sha
        manifest = create_manifest(
            key,
            source_config,
            source_config_sha,
            source_tokenizer_config_sha,
            target_config,
            config_sha,
            tokenizer_sha,
            tokenizer_config_sha,
            row_map_sha,
            target_tokenizer,
            row_plan,
            build_details,
        )
        manifest["target_artifacts"] = {
            "tokenizer_path": target_tokenizer_path.name,
            "tokenizer_sha256": tokenizer_sha,
            "tokenizer_config_path": tokenizer_config_path.name,
            "tokenizer_config_sha256": tokenizer_config_sha,
            "config_path": config_path.name,
            "config_sha256": config_sha,
            "row_map_path": "tied_embedding_row_map.json",
            "row_map_sha256": row_map_sha,
        }
        manifest_path = output_root / f"manifest_{key}.json"
        manifests[key] = manifest
        manifest_shas[key] = write_json(manifest_path, manifest)

    # Verify the two configs can consume the exact same vocabulary and IDs.
    if target_configs["8b"]["vocab_size"] != target_configs["24b"]["vocab_size"]:
        raise AssertionError("8B and 24B target vocabularies differ")
    for key, config in target_configs.items():
        if config["hidden_size"] != HIDDEN_SIZE or config["tie_word_embeddings"] is not True:
            raise AssertionError(f"{key} target config lost tied 2048-wide geometry")
        if max(config["bos_token_id"], config["eos_token_id"], config["pad_token_id"]) >= TARGET_VOCAB_SIZE:
            raise AssertionError(f"{key} target config leaked an original special-token ID")

    source_report = host_result["roles"]["train"]
    candidate_choice = {
        "selected": "lfm_global_mass16k",
        "reason": "higher predeclared train-role structural valid-target rate than merge-closed (0.914883 vs 0.881991)",
        "raw_candidate_train_metrics": {
            name: source_report[name]
            for name in ("lfm_global_mass16k", "lfm_merge_closed16k")
        },
        "final_special_preserving_variant_remeasured": False,
    }
    runtime = benchmark_pair(source_tokenizer, target_tokenizer, repeat=benchmark_repeat)
    runtime_sha = write_json(output_root / "runtime_measurement.json", runtime)
    fixture = run_synthetic_fixture()
    fixture_sha = write_json(output_root / "synthetic_fixture.json", fixture)

    result = {
        "status": "CPU_PACKAGE_READY",
        "label": "UNCLEAN",
        "checkpoint_status": "NOT_TRAINED",
        "output_root": str(output_root),
        "source_hashes": {
            "base_tokenizer": SOURCE_TOKENIZER_SHA256,
            "global_mass_candidate": CANDIDATE_SHA256,
            "merge_closed_candidate": MERGE_CLOSED_CANDIDATE_SHA256,
            "train_counts": COUNTS_SHA256,
            "rank_receipt": RANK_RECEIPT_SHA256,
            "host_result": HOST_RESULT_SHA256,
        },
        "target_hashes": {
            "tokenizer": tokenizer_sha,
            "tokenizer_config_8b": tokenizer_config_shas["8b"],
            "tokenizer_config_24b": tokenizer_config_shas["24b"],
            "row_map": row_map_sha,
            "config_8b": config_shas["8b"],
            "config_24b": config_shas["24b"],
            "manifest_8b": manifest_shas["8b"],
            "manifest_24b": manifest_shas["24b"],
            "runtime_measurement": runtime_sha,
            "synthetic_fixture": fixture_sha,
        },
        "source_effective_entries": len(source_by_id),
        "target_effective_entries": len(target_by_id),
        "source_model_rows": SOURCE_MODEL_VOCAB_SIZE,
        "target_special_tokens": len(target_tokenizer["added_tokens"]),
        "reserved_special_token_rows": build_details["reserved_added_token_row_count"],
        "row_map_counts": row_data["counts"],
        "build_details": build_details,
        "candidate_choice": candidate_choice,
        "runtime_measurement": runtime,
        "synthetic_fixture": fixture,
        "no_lockbox": True,
        "gpu_handoff": "Tensor64 Training on parent SCO-266; fresh WRX resource admission is still required before any GPU job",
    }
    result_sha = write_json(output_root / "build_receipt.json", result)

    report = render_report(result)
    (output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"build_receipt_sha256": result_sha, **result}, indent=2, ensure_ascii=False))
    return result


def render_report(result: dict[str, Any]) -> str:
    details = result["build_details"]
    hashes = result["target_hashes"]
    added_token_rows = details["reserved_added_token_row_count"]
    extra_added_tokens = (
        details["native_added_tokens"]
        - details["candidate_native_added_tokens_already_present"]
    )
    if extra_added_tokens != added_token_rows:
        raise ValueError("AddedToken count does not match the ordinary rows reserved")
    runtime = result["runtime_measurement"]
    timing_rows = []
    for case in ("normal", "digits", "utf8", "specials"):
        source = runtime["tokenizers"]["source_125k"][case]
        target = runtime["tokenizers"]["target_16k"][case]
        timing_rows.append(
            f"| {case} | {source['median_bytes_per_second'] / 1_000_000:.3f} | "
            f"{target['median_bytes_per_second'] / 1_000_000:.3f} | "
            f"{source['median_tokens_per_second']:.0f} | {target['median_tokens_per_second']:.0f} |"
        )
    timing_table = "\n".join(timing_rows)
    source_hashes = result["source_hashes"]
    source_hash_table = "\n".join(
        f"| {label} | `{digest}` |"
        for label, digest in (
            ("Shared LFM2.5 Base tokenizer (8B/24B)", source_hashes["base_tokenizer"]),
            ("Raw Global-mass 16K candidate", source_hashes["global_mass_candidate"]),
            ("Raw merge-closed 16K comparison candidate", source_hashes["merge_closed_candidate"]),
            ("Train-only token counts", source_hashes["train_counts"]),
            ("Train ranking receipt", source_hashes["rank_receipt"]),
            ("Candidate host result", source_hashes["host_result"]),
        )
    )
    model_lineage = "\n".join(
        f"| {MODEL_SPECS[key]['model_id']} | `{MODEL_SPECS[key]['repo_revision']}` | "
        f"`{MODEL_SPECS[key]['config_sha256']}` | `{MODEL_SPECS[key]['tokenizer_config_sha256']}` |"
        for key in ("8b", "24b")
    )
    return f"""# LFM2.5 Base 16K CPU tokenizer and row-map package

**Status:** CPU package ready; data lineage UNCLEAN; no model was trained.

## Result

- Selected one common teacher-independent candidate: LFM Global-mass 16K. Its raw train-role structural valid-target rate was 91.4883%, against 88.1991% for merge-closed; this was the selection basis. The final special-preserving variant has not been re-scored, so those figures do not describe its final text segmentation.
- The output tokenizer has exactly 16,384 effective IDs and carries all 124 original LFM AddedTokens. It preserves the original ByteLevel pre-tokenizer, normalizer, decoder, post-processor and ordered merge behavior. All 256 one-byte ByteLevel alphabet rows remain present; the model's separate byte_fallback option remains false. Unknown-token mapping is disabled and rejected.
- The raw 16K candidate already contains {details['candidate_native_added_tokens_already_present']} original AddedTokens. Restoring all {details['native_added_tokens']} therefore uses {extra_added_tokens} additional rows, displacing exactly {added_token_rows} ordinary candidate pieces while keeping the total at 16,384.
- PAD maps to `<|pad|>`, BOS to `<|startoftext|>`, configured EOS and chat-turn end/EOT to `<|im_end|>`, and turn start to `<|im_start|>`. `<|endoftext|>` stays a separate token. Each model manifest records all 124 remapped AddedToken IDs.
- All 16,384 output rows map exactly by token string to a source tokenizer row. The general missing-piece fallback is uniform averaging across source BPE pieces and is exercised by the synthetic test fixture.
- 8B and 24B manifests point to the same tokenizer and row map. Both retain hidden size 2,048 and tied embedding/output weights. Only vocabulary size and PAD/BOS/EOS numeric IDs change in their configs.
- The shared tied table changes from 262,144,000 to 33,554,432 parameters (87.2% fewer). At BF16 that is 524,288,000 to 67,108,864 bytes (500 to 64 MiB).
- Original model vocabulary IDs cannot be used directly with the 16K tokenizer: the original tokenizer uses 125,017 effective IDs while the model has 128,000 rows. Source ID 2 spells eight newline ByteLevel glyphs (`ĊĊĊĊĊĊĊĊ`); target ID 2 is `Ā` (the ByteLevel representation of byte zero). Special-token IDs also move. Weight rows must be transplanted by token bytes and the model must be healed before it is called a 16K teacher.

## Artifact hashes

### Input lineage

| Input | SHA-256 |
|---|---|
{source_hash_table}

| Pinned model | Repository revision | Source model config SHA-256 | Source tokenizer config SHA-256 |
|---|---|---|---|
{model_lineage}

Train-membership receipt SHA-256: `{TRAIN_MEMBERSHIP_RECEIPT_SHA256}`. The official 24B tokenizer LFS object resolves to the same pinned tokenizer SHA-256 as the 8B source above.

### Output lineage

- Common tokenizer: `{hashes['tokenizer']}`
- 8B / 24B tokenizer configs: `{hashes['tokenizer_config_8b']}` / `{hashes['tokenizer_config_24b']}`
- Tied row map: `{hashes['row_map']}`
- 8B target config / manifest: `{hashes['config_8b']}` / `{hashes['manifest_8b']}`
- 24B target config / manifest: `{hashes['config_24b']}` / `{hashes['manifest_24b']}`
- Runtime measurement / synthetic fixture: `{hashes['runtime_measurement']}` / `{hashes['synthetic_fixture']}`

## Provenance and evidence limits

The Global-mass candidate was ranked from 218,963 pinned train documents (897,138,352 UTF-8 bytes). The rank and candidate receipts remain UNCLEAN with these residuals: 178 train and 4 validation General-root hits unmapped; 297 train and 2 Q16 selection lexical candidates excluded without independent disposition; no semantic/source-family or SFT all-turn scan; and Stage A/Stage B are selection/confirmation, never training. No lockbox data were used. The token counts and alignment panel are provenance evidence, not a clean-data claim. The final reserved-special variant needs re-scoring before its inherited candidate alignment numbers are used.

The timing numbers are for this pure-Python CPU reference implementation on this host, not Rust tokenizers, model inference, GPU, or N64 throughput.

| Fixture | 125K MB/s | 16K MB/s | 125K tokens/s | 16K tokens/s |
|---|---:|---:|---:|---:|
{timing_table}

Measured on {runtime['platform']} with Python {runtime['python']}; each fixture was encoded 1,000 times per trial over 3 trials, and the median trial rate is reported. These short-fixture rates are a local smoke measurement, not a comparative production benchmark.

## GPU handoff

Tensor64 Training owns the GPU work on [SCO-266](/SCO/issues/SCO-266). Use the single common `lfm25_base_globalmass16k.tokenizer.json`, the matching `config_8b.json` and `manifest_8b.json` for the first 8B proof, and the 16K row-map initializer. Before launch, re-score the special-preserving tokenizer on the authorized train-role panel, load only the selected Base checkpoint through the current training path, and obtain fresh WRX resource admission. Keep the artifact UNCLEAN; do not cache selection or confirmation roles for training. The 24B manifest is prepared for compatibility but is not a GPU go-ahead.

## Primary references

- [LFM2.5-8B-A1B-Base pinned model revision](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base/commit/52cbf00bba21d7b934ac033e34befb44ad558d89)
- [LFM2.5-24B-A2B-Base pinned model revision](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-Base/commit/9156f24f4a227a259b09011f4e0295aa8f57db01)
- [Hugging Face Tokenizers upstream BPE implementation](https://github.com/huggingface/tokenizers/blob/main/tokenizers/src/models/bpe/model.rs)

## Loaded manually

N64 corpus navigation, platform overview, reference research, reference corpus, corpus retrieval, Tensor64 codesign, T64 ML research, T64 training knowledge, Tensor64 branch workflow, and Paperclip workflow. Console-only guidance and hardware measurement skills were skipped because this was CPU/tokenizer work with no console plan.
"""


def verify_package(output_root: Path = DEFAULT_OUTPUT_ROOT) -> dict[str, Any]:
    tokenizer_path = output_root / "lfm25_base_globalmass16k.tokenizer.json"
    row_path = output_root / "tied_embedding_row_map.json"
    tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    vocab, by_id = effective_vocab(tokenizer)
    validate_contiguous_ids(by_id, TARGET_VOCAB_SIZE, "built target tokenizer")
    if len(tokenizer.get("added_tokens", [])) != EXPECTED_TARGET_ADDED_TOKENS:
        raise ValueError("built tokenizer lost native AddedTokens")
    ByteLevelBPE(tokenizer)
    row_map = json.loads(row_path.read_text(encoding="utf-8"))
    if row_map.get("target_rows") != TARGET_VOCAB_SIZE or len(row_map.get("rows", [])) != TARGET_VOCAB_SIZE:
        raise ValueError("row map row count mismatch")
    row_kinds = {"exact": 0, "mean_of_source_pieces": 0}
    for expected_id, row in enumerate(row_map["rows"]):
        if row.get("target_id") != expected_id or vocab.get(row.get("token")) != expected_id:
            raise ValueError(f"row map target token/ID mismatch at row {expected_id}")
        kind = row.get("kind")
        if kind not in row_kinds:
            raise ValueError(f"unexpected row-map initializer kind {kind!r}")
        row_kinds[kind] += 1
        source_ids = row.get("source_row_ids", [])
        weights = row.get("weights", [])
        if not source_ids or len(source_ids) != len(weights):
            raise ValueError(f"row map has invalid source rows/weights at row {expected_id}")
        if any(not isinstance(source_id, int) or source_id < 0 or source_id >= SOURCE_MODEL_VOCAB_SIZE for source_id in source_ids):
            raise ValueError(f"row map source ID out of model range at row {expected_id}")
        if any(not isinstance(weight, (int, float)) for weight in weights) or abs(sum(weights) - 1.0) > 1e-9:
            raise ValueError(f"row map weights do not sum to one at row {expected_id}")
        if kind == "exact" and (len(source_ids) != 1 or weights != [1.0]):
            raise ValueError(f"exact row initializer is not a single copied source row at row {expected_id}")
    if row_map.get("counts") != row_kinds:
        raise ValueError("row map initializer counts do not match its rows")
    token_sha = sha256_file(tokenizer_path)
    row_sha = sha256_file(row_path)
    for key in MODEL_SPECS:
        manifest_path = output_root / f"manifest_{key}.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["target_artifacts"]["tokenizer_sha256"] != token_sha:
            raise ValueError(f"{key} manifest tokenizer hash mismatch")
        tokenizer_config_path = output_root / manifest["target_artifacts"]["tokenizer_config_path"]
        if sha256_file(tokenizer_config_path) != manifest["target_artifacts"]["tokenizer_config_sha256"]:
            raise ValueError(f"{key} manifest tokenizer-config hash mismatch")
        if manifest["target_artifacts"]["row_map_sha256"] != row_sha:
            raise ValueError(f"{key} manifest row map hash mismatch")
        config = json.loads((output_root / f"config_{key}.json").read_text(encoding="utf-8"))
        if sha256_file(output_root / f"config_{key}.json") != manifest["target_artifacts"]["config_sha256"]:
            raise ValueError(f"{key} manifest model-config hash mismatch")
        if manifest.get("label") != "UNCLEAN" or manifest.get("checkpoint_status") != "NOT_TRAINED; actual model weights were not loaded or written":
            raise ValueError(f"{key} manifest lost its evidence labels")
        if config["vocab_size"] != TARGET_VOCAB_SIZE or config["hidden_size"] != HIDDEN_SIZE:
            raise ValueError(f"{key} config dimensions mismatch")
        if config["tie_word_embeddings"] is not True:
            raise ValueError(f"{key} config is not tied")
        if config["bos_token_id"] != vocab["<|startoftext|>"]:
            raise ValueError(f"{key} BOS ID mismatch")
        if config["eos_token_id"] != vocab["<|im_end|>"]:
            raise ValueError(f"{key} EOS ID mismatch")
        if config["pad_token_id"] != vocab["<|pad|>"]:
            raise ValueError(f"{key} PAD ID mismatch")
    return {
        "status": "PASS",
        "tokenizer_sha256": token_sha,
        "effective_entries": len(by_id),
        "added_tokens": len(tokenizer["added_tokens"]),
        "row_map_sha256": row_sha,
        "row_map_rows": row_map["target_rows"],
        "row_map_counts": row_kinds,
        "model_manifests": [f"manifest_{key}.json" for key in MODEL_SPECS],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="build the private tokenizer, row map, and two manifests")
    prepare.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    prepare.add_argument("--benchmark-repeat", type=int, default=20)
    verify = sub.add_parser("verify", help="verify the prepared output hashes and dimensions")
    verify.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    encode = sub.add_parser("encode", help="encode one text using a tokenizer.json")
    encode.add_argument("--tokenizer", type=Path, default=DEFAULT_OUTPUT_ROOT / "lfm25_base_globalmass16k.tokenizer.json")
    encode.add_argument("--text", required=True)
    decode = sub.add_parser("decode", help="decode comma-separated token IDs using a tokenizer.json")
    decode.add_argument("--tokenizer", type=Path, default=DEFAULT_OUTPUT_ROOT / "lfm25_base_globalmass16k.tokenizer.json")
    decode.add_argument("--ids", required=True)
    decode.add_argument("--skip-special-tokens", action="store_true")
    benchmark = sub.add_parser("benchmark", help="measure pure-Python CPU reference tokenization")
    benchmark.add_argument("--source-tokenizer", type=Path, default=SOURCE_ROOT / SOURCE_TOKENIZER_REL)
    benchmark.add_argument("--tokenizer", type=Path, default=DEFAULT_OUTPUT_ROOT / "lfm25_base_globalmass16k.tokenizer.json")
    benchmark.add_argument("--repeat", type=int, default=20)
    benchmark.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    if args.command == "prepare":
        build_package(args.output_root, benchmark_repeat=args.benchmark_repeat)
    elif args.command == "verify":
        print(json.dumps(verify_package(args.output_root), indent=2))
    elif args.command == "encode":
        tokenizer = json.loads(args.tokenizer.read_text(encoding="utf-8"))
        reference = ByteLevelBPE(tokenizer)
        ids = reference.encode(args.text)
        print(json.dumps({"ids": ids, "decoded": reference.decode(ids)}, ensure_ascii=False))
    elif args.command == "decode":
        tokenizer = json.loads(args.tokenizer.read_text(encoding="utf-8"))
        reference = ByteLevelBPE(tokenizer)
        ids = [int(value.strip()) for value in args.ids.split(",") if value.strip()]
        print(json.dumps({"text": reference.decode(ids, skip_special_tokens=args.skip_special_tokens)}, ensure_ascii=False))
    elif args.command == "benchmark":
        source = json.loads(args.source_tokenizer.read_text(encoding="utf-8"))
        tokenizer = json.loads(args.tokenizer.read_text(encoding="utf-8"))
        report = benchmark_pair(source, tokenizer, repeat=args.repeat)
        if args.output:
            write_json(args.output, report)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
