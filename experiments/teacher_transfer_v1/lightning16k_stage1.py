#!/usr/bin/env python3
"""Build and measure train-only Lightning 16K tokenizer candidates.

The input JSONL is private, and this program never writes or prints document
text, token strings, raw document hashes, or keyed identifiers. Candidate
tokenizers and numeric receipts belong in the private output directory.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import os
import stat
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from tt_common import bytes_to_unicode, sha256_file, token_bytes

EOS_SPECIAL = "<|endoftext|>"
PAD_SPECIAL = "<|pad|>"
EXPECTED_REFERENCE_SHA = "1888c8595d7dc066e7ebc13b15d84f8bac1349ad8d8b6a8ffe38a0df7f1843db"
EXPECTED_TEACHER_SHA = "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"


def read_jsonl(path: Path):
    with path.open("rb") as stream:
        for line_no, raw in enumerate(stream, 1):
            if raw.strip():
                yield line_no, raw, json.loads(raw)


def hmac_doc(key: bytes, raw_sha: str) -> str:
    return hmac.new(key, ("t64-q16-doc-v1:" + raw_sha).encode("ascii"), hashlib.sha256).hexdigest()


def load_exclusions(path: Path, key_path: Path) -> tuple[set[str], bytes]:
    mode = stat.S_IMODE(key_path.stat().st_mode)
    if mode != 0o600:
        raise PermissionError(f"HMAC key must be mode 0600; got {mode:04o}")
    key = key_path.read_bytes()
    if len(key) != 32:
        raise ValueError("HMAC key must be exactly 32 bytes")
    excluded = set()
    for _, _, row in read_jsonl(path):
        if row["corpus"] == "q16_train":
            excluded.add(row["doc_hmac_sha256"])
    if len(excluded) != 297:
        raise ValueError(f"expected 297 current-Q16 train exclusions; found {len(excluded)}")
    return excluded, key


def input_specs(manifest_path: Path, train_dir: Path) -> list[tuple[Path, str, int]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["target_tokenizer_sha256"] != EXPECTED_REFERENCE_SHA:
        raise ValueError("audit inputs are not pinned to the expected Lightning 16K tokenizer")
    parts = manifest["splits"]["train"]["partitions"]
    specs = []
    for i, part in enumerate(parts):
        path = train_dir / part["path"]
        specs.append((path, part["sha256"], int(part["documents"])))
    if len(specs) != 3:
        raise ValueError("expected the three pinned train partitions")
    return specs


def load_reference_and_teacher(reference_path: Path, teacher_path: Path):
    reference_sha = sha256_file(reference_path)
    teacher_sha = sha256_file(teacher_path)
    if reference_sha != EXPECTED_REFERENCE_SHA or teacher_sha != EXPECTED_TEACHER_SHA:
        raise ValueError("reference or Lightning teacher tokenizer hash differs from preregistration")
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    teacher_data = json.loads(teacher_path.read_text(encoding="utf-8"))
    teacher = Tokenizer.from_file(str(teacher_path))
    teacher_vocab = dict(teacher_data["model"]["vocab"])
    if len(teacher_vocab) != 131072 or sorted(teacher_vocab.values()) != list(range(131072)):
        raise ValueError("unexpected Lightning base model vocabulary IDs")
    teacher_special_ids = {int(a["id"]) for a in teacher_data.get("added_tokens", []) if a.get("special")}
    teacher_special_strings = {a["content"] for a in teacher_data.get("added_tokens", []) if a.get("special")}
    byte_tokens = set(bytes_to_unicode().values())
    if not byte_tokens.issubset(teacher_vocab) or not byte_tokens.issubset(reference["model"]["vocab"]):
        raise ValueError("the teacher/reference tokenizers do not contain all 256 protected bytes")
    ref_specials = {a["content"]: int(a["id"]) for a in reference.get("added_tokens", []) if a.get("special")}
    if ref_specials.get(EOS_SPECIAL) != 0 or ref_specials.get(PAD_SPECIAL) != 1:
        raise ValueError("reference special-token mapping differs from the pinned policy")
    reference_vocab = reference["model"]["vocab"]
    if len(reference_vocab) != 16384 or sorted(reference_vocab.values()) != list(range(16384)):
        raise ValueError("reference model vocabulary is not the expected dense 16,384-entry mapping")
    if reference_vocab.get(EOS_SPECIAL) != 0 or reference_vocab.get(PAD_SPECIAL) != 1:
        raise ValueError("reference model vocabulary does not preserve EOS/PAD at IDs 0/1")
    return (reference, teacher_data, teacher, teacher_vocab, byte_tokens,
            teacher_special_ids, teacher_special_strings)


def scan_train(specs, train_hash_path: Path, excluded_hmacs: set[str], key: bytes,
               teacher: Tokenizer, teacher_vocab: dict[str, int], teacher_special_ids: set[int],
               batch_size: int = 128):
    raw_hashes = [x.strip() for x in train_hash_path.read_text(encoding="ascii").splitlines() if x.strip()]
    total_expected = sum(count for _, _, count in specs)
    if len(raw_hashes) != total_expected:
        raise ValueError("train document hash count differs from the pinned audit input")
    counts = np.zeros(teacher.get_vocab_size(with_added_tokens=False), dtype=np.uint64)
    seen_excluded: set[str] = set()
    rows_seen = 0
    rows_eligible = 0
    raw_bytes = 0
    token_total = 0
    shard_receipts = []
    for shard_i, (path, expected_sha, expected_docs) in enumerate(specs):
        digest = hashlib.sha256()
        shard_rows = 0
        batch: list[str] = []
        batch_rows: list[tuple[int, int]] = []

        def flush():
            nonlocal rows_eligible, token_total
            if not batch:
                return
            encoded = teacher.encode_batch(batch, add_special_tokens=False)
            token_ids = [tid for enc in encoded for tid in enc.ids
                         if tid < len(counts) and tid not in teacher_special_ids]
            if token_ids:
                counts[:] += np.bincount(np.asarray(token_ids, dtype=np.int64), minlength=len(counts)).astype(np.uint64)
                token_total += len(token_ids)
            rows_eligible += len(batch)
            batch.clear()
            batch_rows.clear()

        for _, raw, row in read_jsonl(path):
            digest.update(raw)
            global_row = shard_i + shard_rows * len(specs)
            if global_row >= len(raw_hashes):
                raise ValueError("train partition contains more rows than the pinned hash list")
            text = row["text"]
            text_sha = hashlib.sha256(text.encode("utf-8", "strict")).hexdigest()
            if text_sha != raw_hashes[global_row]:
                raise ValueError(f"train partition row {global_row} does not match the pinned document SHA")
            row_hmac = hmac_doc(key, text_sha)
            rows_seen += 1
            if row_hmac in excluded_hmacs:
                seen_excluded.add(row_hmac)
                shard_rows += 1
                continue
            raw_bytes += len(text.encode("utf-8", "strict"))
            batch.append(text)
            batch_rows.append((global_row, len(text)))
            shard_rows += 1
            if len(batch) >= batch_size:
                flush()
        flush()
        if shard_rows != expected_docs:
            raise ValueError(f"train partition document count mismatch: {path.name}")
        observed_sha = digest.hexdigest()
        if observed_sha != expected_sha:
            raise ValueError(f"train partition SHA mismatch: {path.name}")
        shard_receipts.append({"documents": shard_rows, "sha256": observed_sha})
    if rows_seen != len(raw_hashes) or seen_excluded != excluded_hmacs:
        raise ValueError("train input/exclusion membership does not match the pinned current-Q16 view")
    if rows_eligible + len(excluded_hmacs) != rows_seen:
        raise ValueError("eligible and excluded train rows do not reconcile")
    if int(counts.sum()) != token_total:
        raise ValueError("teacher token count accumulator does not reconcile")
    return counts, {"documents_before_exclusion": rows_seen, "documents_excluded": len(excluded_hmacs),
                    "eligible_documents": rows_eligible, "eligible_utf8_bytes": raw_bytes,
                    "teacher_ordinary_tokens": token_total, "partitions": shard_receipts}


def merge_pairs(merges):
    pairs = []
    for merge in merges:
        if isinstance(merge, str):
            left, right = merge.split(" ", 1)
        else:
            left, right = merge
        pairs.append((left, right))
    return pairs


def merge_closure(vocab: dict[str, int], merges, excluded_tokens: set[str]):
    byte_tokens = set(bytes_to_unicode().values())
    producer = {}
    pairs = merge_pairs(merges)
    for rank, (left, right) in enumerate(pairs):
        result = left + right
        if (result in vocab and left in vocab and right in vocab and result not in producer
                and left not in excluded_tokens and right not in excluded_tokens and result not in excluded_tokens):
            producer[result] = (rank, left, right)

    def closure(token: str) -> set[str] | None:
        needed: set[str] = set()
        stack = [token]
        while stack:
            current = stack.pop()
            if current in excluded_tokens:
                return None
            if current in byte_tokens or current in needed:
                continue
            rule = producer.get(current)
            if rule is None:
                return None
            needed.add(current)
            stack.extend((rule[1], rule[2]))
        return needed

    return pairs, producer, closure


def select_candidates(reference, teacher_data, teacher_vocab, byte_tokens, counts,
                      teacher_special_ids: set[int], teacher_special_strings: set[str]):
    vocab = teacher_data["model"]["vocab"]
    model_vocab_size = len(vocab)
    budget = 16384 - 2 - len(byte_tokens)
    teacher_token_by_id = [None] * model_vocab_size
    for token, token_id in vocab.items():
        teacher_token_by_id[token_id] = token
    if any(token is None for token in teacher_token_by_id):
        raise ValueError("teacher model vocabulary IDs are not dense")
    nonbytes = [token for token in teacher_token_by_id
                if token not in byte_tokens and token not in teacher_special_strings
                and vocab[token] not in teacher_special_ids]
    order = sorted(nonbytes, key=lambda token: (-int(counts[teacher_vocab[token]]), teacher_vocab[token]))
    global_tokens = set(order[:budget])
    if len(global_tokens) != budget:
        raise ValueError("global-mass candidate did not fill the vocabulary")

    pairs, producer, closure = merge_closure(
        vocab, teacher_data["model"]["merges"], teacher_special_strings |
        {token for token, token_id in vocab.items() if token_id in teacher_special_ids}
    )
    closed: set[str] = set()
    for token in order:
        needed = closure(token)
        if needed is None:
            continue
        add = needed - closed
        if len(closed) + len(add) <= budget:
            closed.update(add)
    for token in sorted(producer, key=vocab.get):
        if len(closed) >= budget:
            break
        needed = closure(token)
        if needed is None:
            continue
        add = needed - closed
        if len(closed) + len(add) <= budget:
            closed.update(add)
    if len(closed) != budget:
        raise ValueError(f"merge-closed candidate filled {len(closed)} of {budget} ordinary slots")

    ref_vocab = reference["model"]["vocab"]
    byte_ids = {token: int(ref_vocab[token]) for token in byte_tokens}
    special_ids = {int(a["id"]) for a in reference.get("added_tokens", []) if a.get("special")}
    slots = sorted(set(range(16384)) - special_ids - set(byte_ids.values()))
    if len(slots) != budget or len(special_ids) != 2:
        raise ValueError("reference does not provide the expected fixed byte/special ID slots")

    def build(name: str, selected: set[str]):
        ranked = sorted(selected, key=lambda token: (-int(counts[teacher_vocab[token]]), teacher_vocab[token]))
        id_of = dict(byte_ids)
        id_of[EOS_SPECIAL] = 0
        id_of[PAD_SPECIAL] = 1
        id_of.update(zip(ranked, slots))
        keep = set(id_of)
        d = copy.deepcopy(teacher_data)
        d["model"]["vocab"] = id_of
        d["model"]["merges"] = [
            merge if isinstance(merge, str) else [left, right]
            for merge, (left, right) in zip(teacher_data["model"]["merges"], pairs)
            if left in keep and right in keep and left + right in keep
        ]
        d["added_tokens"] = copy.deepcopy(reference["added_tokens"])
        for field in ("normalizer", "pre_tokenizer", "post_processor", "decoder"):
            if field in reference:
                d[field] = copy.deepcopy(reference[field])
        if len(d["model"]["vocab"]) != 16384 or len(d["added_tokens"]) != 2:
            raise ValueError(f"{name} tokenizer does not have exactly 16,384 total entries")
        return d

    return {"global_mass": (global_tokens, build("global_mass", global_tokens)),
            "merge_closed": (closed, build("merge_closed", closed))}


def token_byte_lengths(tok: Tokenizer) -> np.ndarray:
    """Cache Lightning-compatible byte lengths once per tokenizer ID."""
    size = tok.get_vocab_size(with_added_tokens=True)
    lengths = np.full(size, -1, dtype=np.int32)
    for token_id in range(size):
        token = tok.id_to_token(token_id)
        if token is None:
            raise ValueError(f"tokenizer has no token string for ID {token_id}")
        piece = token_bytes(token)
        if piece is not None:
            lengths[token_id] = len(piece)
    return lengths


def encoding_ends(text: str, enc, tok: Tokenizer, special_ids: set[int],
                  byte_lengths: np.ndarray | None = None,
                  expected_bytes: int | None = None) -> tuple[list[int], list[int]]:
    if len(enc.ids) != len(enc.offsets):
        raise ValueError("encoding token IDs and offsets do not reconcile")
    expected_bytes = len(text.encode("utf-8")) if expected_bytes is None else expected_bytes
    if byte_lengths is None:
        byte_lengths = token_byte_lengths(tok)
    ids = np.asarray(enc.ids, dtype=np.int64)
    piece_lengths = byte_lengths[ids].astype(np.int64, copy=True)
    missing = piece_lengths < 0
    if np.any(missing):
        byte_prefix = [0]
        for char in text:
            byte_prefix.append(byte_prefix[-1] + len(char.encode("utf-8")))
        offsets = np.asarray(enc.offsets, dtype=np.int64)
        missing_indices = np.flatnonzero(missing)
        starts = offsets[missing_indices, 0]
        ends = offsets[missing_indices, 1]
        if np.any(starts < 0) or np.any(ends < starts) or np.any(ends >= len(byte_prefix)):
            raise ValueError("token offset is outside the source text")
        prefix = np.asarray(byte_prefix, dtype=np.int64)
        piece_lengths[missing_indices] = prefix[ends] - prefix[starts]
    ends = np.cumsum(piece_lengths, dtype=np.int64)
    if (int(ends[-1]) if len(ends) else 0) != expected_bytes:
        raise ValueError("tokenizer output did not reconstruct the source document byte length")
    ordinary_mask = np.fromiter((int(token_id) not in special_ids for token_id in ids),
                                dtype=np.bool_, count=len(ids))
    return ends.tolist(), ends[ordinary_mask].tolist()


def measure_train(specs, expected_hashes: list[str], excluded_hmacs: set[str], key: bytes,
                  teacher: Tokenizer, students: dict[str, Tokenizer], batch_size: int = 96):
    teacher_specials = {int(i) for i, item in teacher.get_added_tokens_decoder().items() if item.special}
    student_specials = {name: {int(i) for i, item in tok.get_added_tokens_decoder().items() if item.special}
                        for name, tok in students.items()}
    teacher_byte_lengths = token_byte_lengths(teacher)
    student_byte_lengths = {name: token_byte_lengths(tok) for name, tok in students.items()}
    per = {name: {"students": [], "aligned": [], "teacher": [], "bytes": [], "retained": [], "retained_total": 0}
           for name in students}
    rows_seen = rows_clean = 0
    for shard_i, (path, expected_sha, expected_docs) in enumerate(specs):
        digest = hashlib.sha256()
        local_rows = 0
        batch: list[str] = []
        batch_indices: list[int] = []

        def flush():
            nonlocal rows_clean
            if not batch:
                return
            teacher_enc = teacher.encode_batch(batch, add_special_tokens=False)
            student_enc = {name: tok.encode_batch(batch, add_special_tokens=False) for name, tok in students.items()}
            for j, text in enumerate(batch):
                raw_bytes = len(text.encode("utf-8"))
                _, teacher_ordinary_ends = encoding_ends(
                    text, teacher_enc[j], teacher, teacher_specials, teacher_byte_lengths, raw_bytes)
                teacher_end_set = set(teacher_ordinary_ends)
                for name, tok in students.items():
                    enc = student_enc[name][j]
                    _, student_ordinary_ends = encoding_ends(
                        text, enc, tok, student_specials[name], student_byte_lengths[name], raw_bytes)
                    aligned = sum(end in teacher_end_set for end in student_ordinary_ends)
                    n_student = len(student_ordinary_ends)
                    per[name]["students"].append(n_student)
                    per[name]["aligned"].append(aligned)
                    per[name]["teacher"].append(len(teacher_ordinary_ends))
                    per[name]["bytes"].append(raw_bytes)
                    per[name]["retained_total"] += n_student
            rows_clean += len(batch)
            batch.clear()
            batch_indices.clear()

        for _, raw, row in read_jsonl(path):
            digest.update(raw)
            global_row = shard_i + local_rows * len(specs)
            if global_row >= len(expected_hashes):
                raise ValueError("train partition contains more rows than the pinned hash list")
            text = row["text"]
            raw_sha = hashlib.sha256(text.encode("utf-8", "strict")).hexdigest()
            if raw_sha != expected_hashes[global_row]:
                raise ValueError(f"train partition row {global_row} does not match the pinned document SHA")
            rows_seen += 1
            local_rows += 1
            if hmac_doc(key, raw_sha) in excluded_hmacs:
                continue
            batch.append(text)
            batch_indices.append(global_row)
            if len(batch) >= batch_size:
                flush()
        flush()
        if local_rows != expected_docs or digest.hexdigest() != expected_sha:
            raise ValueError(f"train partition integrity mismatch: {path.name}")
    if rows_seen != len(expected_hashes) or rows_clean != rows_seen - len(excluded_hmacs):
        raise ValueError("measurement train membership does not reconcile")

    result = {"documents": rows_clean, "route": "HOST", "special_token_rows_excluded": True,
              "method": "ordinary student token end byte offsets also present in ordinary Lightning teacher end offsets"}
    for name, values in per.items():
        n = sum(values["students"])
        a = sum(values["aligned"])
        t = sum(values["teacher"])
        b = sum(values["bytes"])
        doc_shares = [al / st for al, st in zip(values["aligned"], values["students"]) if st]
        result[name] = {
            "student_ordinary_tokens": n,
            "teacher_ordinary_tokens": t,
            "utf8_bytes": b,
            "bytes_per_non_special_token": b / n,
            "aligned_rows": a,
            "aligned_row_share_pooled": a / n,
            "aligned_row_share_document_mean": float(np.mean(doc_shares)),
            "aligned_row_share_document_median": float(np.median(doc_shares)),
            "teacher_tokens_per_student_token": t / n,
        }
    return result


def main() -> None:
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-tokenizer", type=Path, required=True)
    ap.add_argument("--reference-tokenizer", type=Path, required=True)
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--input-manifest", type=Path, required=True)
    ap.add_argument("--train-export", type=Path, required=True)
    ap.add_argument("--exclusions", type=Path, required=True)
    ap.add_argument("--hmac-key", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=96)
    args = ap.parse_args()
    if args.out_dir.exists():
        raise FileExistsError(f"private output must be create-only: {args.out_dir}")
    args.out_dir.mkdir(mode=0o700, parents=True)
    specs = input_specs(args.input_manifest, args.train_dir)
    excluded, key = load_exclusions(args.exclusions, args.hmac_key)
    (reference, teacher_data, teacher, teacher_vocab, byte_tokens,
     teacher_special_ids, teacher_special_strings) = load_reference_and_teacher(
        args.reference_tokenizer, args.teacher_tokenizer)
    train_hash_path = args.train_export / "train.doc_hashes_sha256.txt"
    expected_hashes = [x.strip() for x in train_hash_path.read_text(encoding="ascii").splitlines() if x.strip()]

    start = time.perf_counter()
    frequencies, train_receipt = scan_train(
        specs, train_hash_path, excluded, key, teacher, teacher_vocab, teacher_special_ids)
    candidates = select_candidates(
        reference, teacher_data, teacher_vocab, byte_tokens, frequencies,
        teacher_special_ids, teacher_special_strings)
    for name, (_, data) in candidates.items():
        (args.out_dir / f"{name}.tokenizer.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    np.savez_compressed(args.out_dir / "teacher_token_counts.npz", count_by_teacher_id=frequencies)
    student_paths = {"reference_1888": args.reference_tokenizer}
    for name in candidates:
        student_paths[name] = args.out_dir / f"{name}.tokenizer.json"
    students = {name: Tokenizer.from_file(str(path)) for name, path in student_paths.items()}
    metrics = measure_train(specs, expected_hashes, excluded, key, teacher, students, args.batch_size)

    freq_total = int(frequencies.sum())
    ordinary_teacher_ids = set(teacher_vocab.values())
    selected_reference = set(reference["model"]["vocab"]) - {EOS_SPECIAL, PAD_SPECIAL}
    token_sets = {"reference_1888": selected_reference,
                  **{name: token_set | byte_tokens for name, (token_set, _) in candidates.items()}}
    retained = {}
    for name, token_set in token_sets.items():
        ids = [teacher_vocab[t] for t in token_set if t in teacher_vocab
               and teacher_vocab[t] in ordinary_teacher_ids
               and teacher_vocab[t] not in teacher_special_ids]
        retained[name] = sum(int(frequencies[i]) for i in ids) / freq_total
    receipt = {
        "schema": "t64-lightning16k-stage1-train-v1",
        "route": "HOST",
        "teacher_tokenizer_sha256": sha256_file(args.teacher_tokenizer),
        "reference_tokenizer_sha256": sha256_file(args.reference_tokenizer),
        "audit_input_manifest_sha256": sha256_file(args.input_manifest),
        "q16_reencode_manifest_sha256": sha256_file(args.train_export / "reencode_manifest.json"),
        "exclusion_sidecar_sha256": sha256_file(args.exclusions),
        "train": train_receipt,
        "candidates": {
            name: {"tokenizer_sha256": sha256_file(path),
                   "selected_teacher_occurrence_share": retained[name],
                   "metrics": metrics[name]}
            for name, path in student_paths.items()
        },
        "unavailable_candidates": {
            "group_balanced_mass": "not built: current re-encode/export omits per-document source-group membership; the available source-group table is aggregate-only"
        },
        "sensitivity_check": "skipped: no pinned locked-prompt input for the legacy-hit text-match exclusion was present in the scoped local input set; legacy hit sidecar remains unavailable",
        "hold": "OPEN; the 178 legacy train hits and four validation hits remain unmapped to current Q16; this receipt is not a disjointness clearance",
        "elapsed_seconds": round(time.perf_counter() - start, 1),
    }
    (args.out_dir / "stage1_train_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"schema": receipt["schema"], "route": "HOST", "train": train_receipt,
                      "candidate_names": list(receipt["candidates"]),
                      "unavailable_candidates": receipt["unavailable_candidates"],
                      "sensitivity_check": receipt["sensitivity_check"],
                      "receipt": str(args.out_dir / "stage1_train_receipt.json")}, sort_keys=True))


if __name__ == "__main__":
    main()
