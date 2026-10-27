#!/usr/bin/env python3
"""Validate the frozen Lightning P1 artifact and prepare native cache-writer inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys_path = str(ROOT / "experiments/teacher_transfer_v1")
sys.path.insert(0, sys_path)
from tt_common import token_bytes  # noqa: E402

PINNED_P1 = "c4400d846b23324cdbfe814af77fa44d677428b6497f811d23c400158a27572f"
PINNED_P1_META = "e8e34dceb81c18905dfd54103896fc52a280a3d955297d29f41dc046748dda49"
PINNED_TEACHER_TOKENIZER = "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"
PINNED_STUDENT_TOKENIZER = "1888c8595d7dc066e7ebc13b15d84f8bac1349ad8d8b6a8ffe38a0df7f1843db"
BOUNDARY = (0x20, 0x0A, 0x09)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_tables(projection: np.ndarray, teacher: Tokenizer, student: Tokenizer, meta: dict) -> tuple[bytes, bytes, int]:
    tv = teacher.get_vocab_size(with_added_tokens=True)
    sv = student.get_vocab_size(with_added_tokens=True)
    if len(projection) != tv or sv != 16384:
        raise ValueError(f"expected Lightning 131072 x rebuilt-16K map, got {len(projection)} x {sv}; GGUF vocab is checked by writer")
    t_added = teacher.get_added_tokens_decoder()
    s_added = set(student.get_added_tokens_decoder())
    s_vocab = student.get_vocab()
    t_vocab = teacher.get_vocab()
    exact_student: set[int] = set()
    for text, sid in s_vocab.items():
        tid = t_vocab.get(text)
        if sid not in s_added and tid is not None and tid not in t_added and token_bytes(text) is not None:
            exact_student.add(int(sid))
    if len(exact_student) != 16382:
        raise ValueError(f"frozen exact 16K subset changed: expected 16382 text ids, got {len(exact_student)}")
    eos_ids = {int(i) for i in meta.get("eos_pairs", {})}
    if not eos_ids:
        raise ValueError("P1 metadata must pin an explicit EOS pair")
    flags = bytearray(tv)
    drops = bytearray([5]) * tv  # ids absent from the tokenizer table are padded output-head rows
    exact_ids = set()
    for token, tid in t_vocab.items():
        sid = int(projection[tid])
        added = tid in t_added
        b = token_bytes(token) if not added else None
        if (tid in t_added and t_added[tid].special) or (b and b[0] in BOUNDARY):
            flags[tid] |= 1 << 1
        if tid in eos_ids:
            flags[tid] |= 1 << 3
        elif added:
            flags[tid] |= 1 << 2
        if sid in exact_student and sid >= 0 and token == student.id_to_token(sid):
            flags[tid] |= 1 << 0
            exact_ids.add(sid)
        if sid >= 0:
            if sid >= sv:
                raise ValueError(f"P1 id {tid} points outside student vocabulary")
            drops[tid] = 0
        elif tid in eos_ids:
            drops[tid] = 2
        elif added:
            drops[tid] = 1
        elif not b:
            drops[tid] = 3
        else:
            drops[tid] = 4
    if len(exact_ids) != 16382:
        raise ValueError(f"P1 exact-subset receiver count changed: {len(exact_ids)}")
    return bytes(flags), bytes(drops), len(exact_ids)


def write_request(path: Path, out: Path) -> tuple[int, str]:
    req = json.loads(path.read_text(encoding="utf-8"))
    if req.get("protocol") != "window-reset-v1_diagnostic-approved":
        raise ValueError("request is not a canonical teacher_cache_packet request")
    samples = req.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("request JSON has no samples")
    with out.open("wb") as f:
        f.write(b"T64RQ002")
        f.write(struct.pack("<II", 2, len(samples)))
        total_rows = 0
        for s in samples:
            sid = str(s["sample_id"]).encode("utf-8")
            prompt = [int(x) for x in s["prompt_ids"]]
            rows = [int(x) for x in s["logit_rows"]]
            positions = [int(x) for x in s["student_positions"]]
            gold = [int(x) for x in s["gold_teacher_ids"]]
            gold_student = [int(x) for x in s["gold_student_ids"]]
            if not sid or not rows or not (len(rows) == len(positions) == len(gold) == len(gold_student)):
                raise ValueError(f"{s.get('sample_id')}: malformed row arrays")
            if (any(t < 0 or t >= 131072 for t in prompt + gold)
                    or any(p < 0 for p in positions)
                    or any(g < 0 or g >= 16384 for g in gold_student)):
                raise ValueError(f"{s['sample_id']}: token or student position outside pinned vocabulary")
            if rows != sorted(set(rows)) or any(r < 0 or r + 1 >= len(prompt) for r in rows):
                raise ValueError(f"{s['sample_id']}: noncanonical or targetless logit row")
            if any(prompt[r + 1] != g for r, g in zip(rows, gold)):
                raise ValueError(f"{s['sample_id']}: gold id differs from the canonical prompt continuation")
            f.write(struct.pack("<III", len(sid), len(prompt), len(rows)))
            f.write(sid)
            for token in prompt:
                f.write(struct.pack("<I", token))
            for r, pos, g, gs in zip(rows, positions, gold, gold_student):
                f.write(struct.pack("<IIiI", r, pos, g, gs))
            total_rows += len(rows)
    return total_rows, sha256(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--request-json", type=Path, required=True)
    ap.add_argument("--teacher-tokenizer", type=Path, required=True)
    ap.add_argument("--student-tokenizer", type=Path, required=True)
    ap.add_argument("--projection-npy", type=Path, required=True)
    ap.add_argument("--projection-meta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-nonpinned-tokenizers-for-test", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        raise SystemExit("refusing to overwrite a non-empty prepared-input directory")
    meta = json.loads(a.projection_meta.read_text())
    psha = sha256(a.projection_npy)
    meta_sha = sha256(a.projection_meta)
    if psha != PINNED_P1 or psha != meta.get("projection_sha256") or meta_sha != PINNED_P1_META:
        raise SystemExit(f"frozen P1 SHA mismatch: {psha}")
    teacher_sha, student_sha = sha256(a.teacher_tokenizer), sha256(a.student_tokenizer)
    if not a.allow_nonpinned_tokenizers_for_test and (teacher_sha != PINNED_TEACHER_TOKENIZER or student_sha != PINNED_STUDENT_TOKENIZER):
        raise SystemExit("teacher/student tokenizer SHA mismatch against the frozen Lightning map")
    projection = np.load(a.projection_npy, mmap_mode="r", allow_pickle=False)
    if projection.ndim != 1 or projection.dtype.kind not in "iu":
        raise SystemExit("P1 must be a one-dimensional integer array")
    teacher, student = Tokenizer.from_file(str(a.teacher_tokenizer)), Tokenizer.from_file(str(a.student_tokenizer))
    flags, drops, subset_count = build_tables(projection, teacher, student, meta)
    proj_i32 = np.asarray(projection, dtype="<i4")
    if np.any(proj_i32.astype(np.int64) != projection):
        raise SystemExit("P1 contains values outside int32")
    (a.out / "projection.i32le").write_bytes(proj_i32.tobytes())
    (a.out / "teacher_flags.u8").write_bytes(flags)
    (a.out / "drop_reasons.u8").write_bytes(drops)
    row_count, request_sha = write_request(a.request_json, a.out / "requests.bin")
    names = ("projection.i32le", "teacher_flags.u8", "drop_reasons.u8", "requests.bin")
    manifest = {
        "schema": "t64-lightning-cache-inputs-v2",
        "source_p1_sha256": psha,
        "projection_meta_sha256": meta_sha,
        "teacher_tokenizer_sha256": teacher_sha,
        "student_tokenizer_sha256": student_sha,
        "teacher_vocab": int(len(projection)), "student_vocab": int(student.get_vocab_size(with_added_tokens=True)),
        "exact_text_subset_ids": subset_count,
        "eos_teacher_ids": sorted(int(x) for x in meta.get("eos_pairs", {})),
        "request_rows": row_count, "request_sha256": request_sha,
        "files": {name: sha256(a.out / name) for name in names},
        "notes": "P1 is consumed as-is. No map rebuild or model logits are stored by this preparation step.",
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
