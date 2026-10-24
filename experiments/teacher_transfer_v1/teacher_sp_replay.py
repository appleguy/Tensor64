#!/usr/bin/env python3
"""Gemma SentencePiece-style BPE canonical replay preflight, CPU only.

Builds teacher prompt IDs and aligned student end -> teacher logit-row indices.
No model calls, no cache packets or inference, and no implicit EOS soft labels.
The old byte-level teacher_cache_packet producer is deliberately unchanged.

Gemma's BPE decoder uses SentencePiece U+2581 escaping plus byte fallback.
A standalone <0xXX> fragment might not be UTF-8, but sequences of fragments
can be valid. Replay accepts those fragments ONLY if the entire text block
round-trips to its exact original UTF-8 byte string. P1 map exclusions
are handled separately when the teacher's next-token logits are projected.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from tt_common import token_bytes
from tokenizer_compat_v3 import sp_bytes
from teacher_sp_p1_map import sp_piece_bytes


def plan_window(student_ids, student: Tokenizer, gemma: Tokenizer, *,
                bos_id: int, eos_id: int, eos_projection: np.ndarray | None = None):
    """Return (prompt_teacher_ids, logit_row_per_student_id, metadata).

    All student EOS markers insert teacher EOS as a logical byte unit (256),
    never as text. EOS labels remain invalid (-1) by default; explicitly
    supplying a pinned P1 map with map[eos_id]==student_eos enables them.
    Non-EOS position is aligned only when it is an exact raw byte-end match.

    Student windows that cut a UTF-8 code point at an EOS or final edge are
    rejected (the complete block must decode and re-encode byte-identically).
    Entire teacher token strings can include partial <0xXX> byte fragments.
    """
    student_eos = student.token_to_id("<|endoftext|>")
    if student_eos is None:
        raise ValueError("student_eos_missing")
    teacher_added = gemma.get_added_tokens_decoder()
    if bos_id not in teacher_added or eos_id not in teacher_added:
        raise ValueError("bos_eos_not_teacher_added")
    if gemma.id_to_token(bos_id) != "<bos>" or gemma.id_to_token(eos_id) != "<eos>":
        raise ValueError("unexpected_gemma_bos_eos_ids")
    if eos_projection is not None:
        eos_projection = np.asarray(eos_projection)
        if eos_projection.ndim != 1 or not 0 <= eos_id < len(eos_projection) or eos_projection[eos_id] != student_eos:
            raise ValueError("eos_projection_mismatch")
    student_added = set(student.get_added_tokens_decoder())
    student_size = student.get_vocab_size(with_added_tokens=True)
    prompt = [bos_id]
    teacher_units: list[int] = []
    source_units: list[int] = []
    source_ends: list[int] = []
    teacher_end_to_row: dict[int, int] = {}
    block: list[bytes] = []
    special_end_offsets: set[int] = set()
    byte_fallback_tokens = 0

    def flush():
        nonlocal byte_fallback_tokens
        if not block:
            return
        raw = b"".join(block)
        text = raw.decode("utf-8", "strict")
        tids = gemma.encode(text, add_special_tokens=False).ids
        if any(t in teacher_added for t in tids):
            raise ValueError("unexpected_teacher_control_in_text")
        teacher_bytes = [sp_bytes(gemma.id_to_token(t)) for t in tids]
        if any(not x for x in teacher_bytes) or b"".join(teacher_bytes) != raw:
            raise ValueError("teacher_normalization_or_byte_roundtrip")
        for tid, piece in zip(tids, teacher_bytes):
            if sp_piece_bytes(gemma.id_to_token(tid))[0] is None:
                byte_fallback_tokens += 1
            prompt.append(tid)
            teacher_units.extend(piece)
            teacher_end_to_row[len(teacher_units)] = len(prompt) - 1
        block.clear()

    for value in student_ids:
        if not isinstance(value, (int, np.integer)):
            raise ValueError("non_integral_student_id")
        token = int(value)
        if token == student_eos:
            flush()
            prompt.append(eos_id)
            teacher_units.append(256)
            source_units.append(256)
            end_offset = len(teacher_units)
            teacher_end_to_row[end_offset] = len(prompt) - 1
            special_end_offsets.add(end_offset)
        elif not 0 <= token < student_size or token in student_added:
            raise ValueError("unsupported_student_special_or_id")
        else:
            raw = token_bytes(student.id_to_token(token))
            if not raw:
                raise ValueError("invalid_student_token_bytes")
            source_units.extend(raw)
            block.append(raw)
        source_ends.append(len(source_units))
    flush()
    if source_units != teacher_units:
        raise ValueError("logical_prefix_stream_mismatch")
    aligned = []
    for end in source_ends:
        if end in special_end_offsets and eos_projection is None:
            aligned.append(-1)
        else:
            aligned.append(teacher_end_to_row.get(end, -1))
    valid = [i >= 0 for i in aligned]
    if len({i for i in aligned if i >= 0}) != sum(valid):
        raise ValueError("duplicate_logit_rows")
    return prompt, aligned, dict(
        student_tokens=len(source_ends), selected_positions=sum(valid),
        rejected_unaligned_positions=len(valid) - sum(valid),
        eos_rows=int(len(special_end_offsets)),
        eos_projection_enabled=eos_projection is not None,
        teacher_byte_fallback_occurrences=byte_fallback_tokens,
        method="byte-span alignment, NOT sequence marginalisation",
    )


def summarize(texts, student: Tokenizer, gemma: Tokenizer, *, bos_id: int, eos_id: int):
    """Read-only corpus preflight; report counts, not source text."""
    counts: Counter[str] = Counter()
    for text in texts:
        ids = student.encode(text, add_special_tokens=False).ids
        counts["documents"] += 1
        counts["student_tokens"] += len(ids)
        try:
            prompt, aligned, meta = plan_window(ids, student, gemma, bos_id=bos_id, eos_id=eos_id)
        except (ValueError, UnicodeDecodeError) as exc:
            counts["rejected_documents"] += 1
            counts["rejected_" + (str(exc) if isinstance(exc, ValueError) else "invalid_utf8")] += 1
            continue
        counts["teacher_tokens_including_bos"] += len(prompt)
        counts["aligned_student_tokens"] += sum(v >= 0 for v in aligned)
        counts["byte_fallback_occurrences"] += meta["teacher_byte_fallback_occurrences"]
    good = counts["student_tokens"]
    return dict(**counts, aligned_student_fraction=counts["aligned_student_tokens"] / good if good else None,
                warning="CPU byte-span occurrence metric; not projected teacher probability mass")


def main(argv=None):
    import argparse
    from tt_common import sha256_file, read_jsonl_texts
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--student-tokenizer", type=Path, required=True)
    ap.add_argument("--gemma-tokenizer", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    student = Tokenizer.from_file(str(a.student_tokenizer))
    gemma = Tokenizer.from_file(str(a.gemma_tokenizer))
    summary = summarize(read_jsonl_texts(a.corpus), student, gemma,
                        bos_id=gemma.token_to_id("<bos>"), eos_id=gemma.token_to_id("<eos>"))
    summary.update(schema="gemma-canonical-replay-preflight-v1",
                   student_tokenizer_sha256=sha256_file(a.student_tokenizer),
                   gemma_tokenizer_sha256=sha256_file(a.gemma_tokenizer),
                   corpus_sha256=sha256_file(a.corpus),
                   eos_translation="suppressed_for_soft_labels_by_default")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
