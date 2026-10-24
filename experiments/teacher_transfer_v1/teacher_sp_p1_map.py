#!/usr/bin/env python3
"""SentencePiece-style whitespace + byte-fallback BPE teacher -> byte-level BPE student P1.

Token-STRING first-piece projection; NOT sequence marginalisation and NOT ID-based KL.
Gemma 4 uses a BPE model with U+2581 space escaping and <0xXX> fallback.
New producer intentionally does not change teacher_p1_map.py or frozen Qwen/Nemotron maps.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

try:
    from teacher_p1_map import npy_bytes, sha256_file
    from tt_common import bytes_to_token_str, token_bytes
except ModuleNotFoundError:
    from .teacher_p1_map import npy_bytes, sha256_file
    from .tt_common import bytes_to_token_str, token_bytes

FALLBACK = re.compile(r"^<0x([0-9a-fA-F]{2})>$")


def sp_piece_bytes(piece: str, *, added: bool = False) -> tuple[bytes | None, str]:
    """Return (UTF-8 bytes, exclusion reason). Added tokens are controls regardless of flag."""
    if added:
        return None, "added_control"
    match = FALLBACK.fullmatch(piece)
    b = bytes((int(match.group(1), 16),)) if match else piece.replace("▁", " ").encode("utf-8")
    if not b:
        return None, "empty"
    try:
        b.decode("utf-8", "strict")
    except UnicodeDecodeError:
        return None, "partial_utf8_byte_piece"
    return b, "projectable"


def student_tiling(student: Tokenizer, raw: bytes) -> tuple[int, ...] | None:
    """Tile the teacher bytes in the byte-level BPE model's alphabet, without adding specials."""
    raw_bpe = bytes_to_token_str(raw)
    pieces = student.model.tokenize(raw_bpe)
    if not pieces or any(token_bytes(p.value) is None for p in pieces):
        return None
    if b"".join(token_bytes(p.value) for p in pieces) != raw:
        return None
    added = set(student.get_added_tokens_decoder())
    if any(p.id in added for p in pieces):
        return None
    return tuple(p.id for p in pieces)


def build_p1(student_json, teacher_json, logits_dim: int, eos_pairs: dict[int, int] | None = None):
    """Same map and meta field contract as teacher_p1_map.build_p1; explicit EOS pairs only."""
    if logits_dim <= 0:
        raise ValueError("logits_dim must be positive")
    student = Tokenizer.from_file(str(student_json))
    teacher = Tokenizer.from_file(str(teacher_json))
    added = {int(i): a.content for i, a in teacher.get_added_tokens_decoder().items()}
    sadd = {int(i): a.content for i, a in student.get_added_tokens_decoder().items()}
    tv = teacher.get_vocab()
    tsize = teacher.get_vocab_size(with_added_tokens=True)
    sv = student.get_vocab()
    ssize = student.get_vocab_size(with_added_tokens=True)
    if len(set(tv.values())) != len(tv):
        raise ValueError("teacher aliases / duplicate IDs; inspect before projection")
    if logits_dim < tsize:
        raise ValueError("logits_dim smaller than tokenizer vocabulary; would drop live tokens")
    out = np.full(logits_dim, -1, dtype=np.int64)
    reasons: Counter[str] = Counter()
    raw_by_tid: dict[int, bytes] = {}
    for piece, tid in tv.items():
        if tid >= logits_dim:
            continue
        raw, reason = sp_piece_bytes(piece, added=tid in added)
        if raw is None:
            reasons[reason] += 1
            continue
        raw_by_tid[tid] = raw
        bpe_str = bytes_to_token_str(raw)
        exact = sv.get(bpe_str)
        if exact is not None and exact not in sadd:
            out[tid] = exact
            reasons["exact_byte_string"] += 1
            continue
        seq = student_tiling(student, raw)
        if seq is None:
            reasons["untilable_student_bytes"] += 1
        else:
            out[tid] = seq[0]
            reasons["first_piece_expansion"] += 1

    # Keep only shared added-token content or explicit, checked EOS translations.
    shared = {}
    for tid, name in added.items():
        matches = [sid for sid, content in sadd.items() if content == name]
        if len(matches) == 1 and tid < logits_dim:
            shared[tid] = matches[0]
    eos_pairs = dict(eos_pairs or {})
    for tid, sid in eos_pairs.items():
        if tid not in added or sid not in sadd or tid >= logits_dim:
            raise ValueError(f"eos pair {tid}:{sid} requires in-range added tokens on both sides")
        if tid in shared and shared[tid] != sid:
            raise ValueError(f"eos pair {tid}:{sid} conflicts with shared special {shared[tid]}")
    kept = {**shared, **eos_pairs}
    for tid, sid in kept.items():
        out[tid] = sid
    reasons["kept_specials"] = len(kept)
    receiving = set(out[out >= 0].tolist())
    student_regular = {sid: token_bytes(s) for s, sid in sv.items() if sid not in sadd}
    teacher_regular_bytes = set(raw_by_tid.values())
    exact = sum(b is not None and b in teacher_regular_bytes for b in student_regular.values())
    missing = sum(b is None for b in student_regular.values())
    meta = dict(
        policy="shared-specials-v1" if not eos_pairs else "shared-specials-v1+eos-pair",
        adapter="sp-whitespace-byte-fallback-bpe-v1",
        projection_method="token-string P1 first-piece (NOT marginalisation)",
        teacher_vocab_tokenizer=tsize, logits_dim=int(logits_dim),
        teacher_added_tokens=len(added),
        teacher_added_excluded=sum(tid not in kept for tid in added),
        shared_special_kept={str(i): j for i, j in sorted(kept.items())},
        shared_special_names={str(i): added[i] for i in sorted(kept)},
        eos_pairs={str(i): j for i, j in sorted(eos_pairs.items())},
        mapped_rows=int((out >= 0).sum()), unmapped_rows=int((out < 0).sum()),
        unmapped_padded_rows=logits_dim - tsize,
        student_vocab=ssize, student_exact_in_teacher=exact,
        student_exact_frac=round(exact / ssize, 6),
        student_expanded=len(student_regular) - exact - missing,
        student_dropped=ssize - len(student_regular) + missing,
        distinct_student_ids_receiving_mass=len(receiving),
        student_ids_receiving_no_mass=ssize - len(receiving),
        student_ids_receiving_no_mass_list=sorted(set(range(ssize)) - receiving)[:64],
        exclusion_reasons=dict(sorted(reasons.items())),
        nonprojectable_partial_utf8_ids=sum(
            sp_piece_bytes(piece, added=False)[1] == "partial_utf8_byte_piece"
            for piece, tid in tv.items() if tid not in added
        ),
        projection_sha256=hashlib.sha256(npy_bytes(out)).hexdigest(),
    )
    return out, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teacher-tokenizer", type=Path, required=True)
    ap.add_argument("--student-tokenizer", type=Path, required=True)
    ap.add_argument("--logits-dim", type=int, required=True)
    ap.add_argument("--eos-pair", action="append", default=[])
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expect-sha256")
    a = ap.parse_args(argv)
    pairs = {int(x.split(":")[0]): int(x.split(":")[1]) for x in a.eos_pair}
    proj, meta = build_p1(a.student_tokenizer, a.teacher_tokenizer, a.logits_dim, pairs)
    if a.expect_sha256 and meta["projection_sha256"] != a.expect_sha256:
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / f"{a.label}.P1_projection.npy"
    target.write_bytes(npy_bytes(proj))
    assert sha256_file(target) == meta["projection_sha256"]
    meta.update(label=a.label, teacher_tokenizer_sha256=sha256_file(a.teacher_tokenizer),
                student_tokenizer_sha256=sha256_file(a.student_tokenizer),
                teacher_tokenizer=str(a.teacher_tokenizer), student_tokenizer=str(a.student_tokenizer))
    meta_path = a.out / f"{a.label}.P1_meta.json"
    meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    (a.out / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(path)}  {path.name}\n" for path in (target, meta_path)))
    print(json.dumps({k: v for k, v in meta.items() if not k.endswith("_list")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
