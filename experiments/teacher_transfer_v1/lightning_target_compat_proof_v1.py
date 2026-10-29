#!/usr/bin/env python3
"""Fail-closed, weight-free proof for the Global-mass Lightning target tokenizer.

This preflight binds a freshly generated teacher-to-target P1 map to the exact
teacher and tokenizer files, checks source and target encode/decode round trips,
and keeps split membership identity separate from tokenizer-specific token-stream
identity. It never reads model weights or corpus/split/lockbox data.

The only supported inputs to the CLI are caller-supplied public or synthetic
text fixtures. Output contains hashes and token counts, never the input text.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


EXPECTED_SOURCE_TOKENIZER_SHA256 = "69582074375f349f9233cac95cd5f8e554cb6f8c2f5d32c45a26c0efaf17ed8a"
EXPECTED_TARGET_TOKENIZER_SHA256 = "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
EXPECTED_TEACHER_TOKENIZER_SHA256 = "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"
EXPECTED_TEACHER_LOGITS_DIM = 131072
RETIRED_TARGET_TOKENIZER_SHA256 = "1888c8595d7dc066e7ebc13b15d84f8bac1349ad8d8b6a8ffe38a0df7f1843db"
SCHEMA = "tensor64-lightning-target-compat-proof-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_tokenizer_pins(hashes: dict[str, str]) -> None:
    expected = {"source": EXPECTED_SOURCE_TOKENIZER_SHA256,
                "teacher": EXPECTED_TEACHER_TOKENIZER_SHA256,
                "target": EXPECTED_TARGET_TOKENIZER_SHA256}
    if hashes == expected:
        return
    if hashes.get("target") == RETIRED_TARGET_TOKENIZER_SHA256:
        raise ValueError("retired 1888 target tokenizer rejected; Global-mass target must be b6f63c50…")
    raise ValueError("one or more tokenizer files differ from the pinned source/teacher/Global-mass target")


def membership_hasher():
    """Start an ordered, tokenizer-independent split membership digest."""
    return hashlib.sha256(b"tensor64-item-membership-v1\0")


def membership_update(h, split: str, item_id: str) -> None:
    """Add one opaque item ID; token lengths intentionally are not accepted."""
    if not split or "\t" in split or "\n" in split:
        raise ValueError("split labels must be non-empty single TSV fields")
    if (len(item_id) != 64 or
            any(ch not in "0123456789abcdef" for ch in item_id)):
        raise ValueError("item id must be a lowercase 64-character digest")
    h.update(split.encode("utf-8") + b"\t" + item_id.encode("ascii") + b"\n")


def membership_digest(rows: Iterable[tuple[str, str]]) -> str:
    """Digest ordered (split, opaque item id) rows independently of tokenization."""
    h = membership_hasher()
    for split, item_id in rows:
        membership_update(h, split, item_id)
    return h.hexdigest()


def token_stream_digest(tokenizer_sha256: str, split: str,
                        documents: Iterable[Sequence[int]]) -> str:
    """Hash the tokenized stream with an explicit tokenizer and split basis."""
    if len(tokenizer_sha256) != 64 or any(c not in "0123456789abcdef" for c in tokenizer_sha256):
        raise ValueError("tokenizer SHA-256 must be lowercase hexadecimal")
    if not split or "\0" in split:
        raise ValueError("split label must be non-empty and contain no NUL")
    h = hashlib.sha256(b"tensor64-token-stream-v1\0")
    header = json.dumps({"tokenizer_sha256": tokenizer_sha256, "split": split},
                        sort_keys=True, separators=(",", ":")).encode("ascii")
    h.update(struct.pack("<I", len(header)) + header)
    for ids in documents:
        values = tuple(int(token_id) for token_id in ids)
        if any(token_id < 0 or token_id > 0xFFFFFFFF for token_id in values):
            raise ValueError("token IDs must fit unsigned 32-bit integers")
        h.update(struct.pack("<I", len(values)))
        if values:
            h.update(struct.pack("<" + "I" * len(values), *values))
    return h.hexdigest()


def checked_encode_decode(tokenizer, text: str, label: str) -> list[int]:
    """Return ordinary IDs only after a strict exact-string round trip."""
    encoded = tokenizer.encode(text, add_special_tokens=False)
    ids = [int(token_id) for token_id in encoded.ids]
    vocab_size = int(tokenizer.get_vocab_size(with_added_tokens=True))
    if any(token_id < 0 or token_id >= vocab_size for token_id in ids):
        raise ValueError(f"{label}: encoded ID outside tokenizer vocabulary")
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    if decoded != text or decoded.encode("utf-8", "strict") != text.encode("utf-8", "strict"):
        raise ValueError(f"{label}: encode/decode did not reproduce exact UTF-8 text")
    # Also prove that decoding the IDs is a stable encoding basis.
    if [int(x) for x in tokenizer.encode(decoded, add_special_tokens=False).ids] != ids:
        raise ValueError(f"{label}: decode/encode token IDs are not stable")
    return ids


def validate_eos_binding(teacher_eos_id: int, target_eos_id: int, meta: dict) -> None:
    """Require the pinned P1 map to translate the teacher document EOS to target EOS."""
    shared = meta.get("shared_special_kept", {})
    explicit = meta.get("eos_pairs", {})
    mapped = explicit.get(str(teacher_eos_id), shared.get(str(teacher_eos_id)))
    if mapped is None or int(mapped) != int(target_eos_id):
        raise ValueError("P1 projection does not bind teacher EOS to target EOS")


def validate_added_token_exclusions(projection: np.ndarray, meta: dict, *,
                                    teacher_tokenizer, teacher_eos_id: int,
                                    target_eos_id: int) -> dict:
    """Require the production text-only P1 policy: only the explicit document EOS may map."""
    added = {int(token_id): token.content
             for token_id, token in teacher_tokenizer.get_added_tokens_decoder().items()}
    if teacher_eos_id not in added:
        raise ValueError("pinned teacher EOS must be an added token")
    if meta.get("policy") != "shared-specials-v1+eos-pair":
        raise ValueError("P1 metadata does not declare the required shared-specials-v1+eos-pair policy")
    expected_pairs = {str(teacher_eos_id): int(target_eos_id)}
    if meta.get("eos_pairs") != expected_pairs:
        raise ValueError("P1 metadata EOS pair does not match the pinned teacher and target EOS IDs")
    if meta.get("shared_special_kept") != expected_pairs:
        raise ValueError("P1 metadata kept-special set differs from the single pinned EOS mapping")
    excluded = set(added) - {teacher_eos_id}
    if int(meta.get("teacher_added_tokens", -1)) != len(added):
        raise ValueError("P1 metadata added-token count differs from the teacher tokenizer")
    if int(meta.get("teacher_added_excluded", -1)) != len(excluded):
        raise ValueError("P1 metadata added-token exclusion count is incorrect")
    for token_id in added:
        expected = target_eos_id if token_id == teacher_eos_id else -1
        if int(projection[token_id]) != expected:
            raise ValueError(f"P1 projection violates added-token exclusion at teacher ID {token_id}")
    return {"teacher_added_tokens": len(added), "teacher_added_excluded": len(excluded),
            "eos_teacher_id": int(teacher_eos_id), "eos_target_id": int(target_eos_id)}


def validate_projection(projection: np.ndarray, meta: dict, *,
                        teacher_sha256: str, target_sha256: str,
                        teacher_vocab_size: int, target_vocab_size: int,
                        expected_logits_dim: int = EXPECTED_TEACHER_LOGITS_DIM) -> dict:
    """Validate row count, token bounds, content digest and tokenizer bindings."""
    if projection.ndim != 1 or projection.dtype != np.dtype("int64"):
        raise ValueError("projection must be a one-dimensional int64 array")
    if meta.get("teacher_tokenizer_sha256") != teacher_sha256:
        raise ValueError("projection metadata is bound to a different teacher tokenizer")
    if meta.get("student_tokenizer_sha256") != target_sha256:
        raise ValueError("projection metadata is bound to a different target tokenizer")
    if int(meta.get("logits_dim", -1)) != len(projection):
        raise ValueError("projection row count does not match teacher logits width")
    if len(projection) != expected_logits_dim:
        raise ValueError("projection row count differs from pinned Lightning logits width")
    if int(meta.get("teacher_vocab_tokenizer", -1)) != teacher_vocab_size:
        raise ValueError("projection teacher vocabulary size does not match tokenizer")
    if int(meta.get("student_vocab", -1)) != target_vocab_size:
        raise ValueError("projection target vocabulary size does not match tokenizer")
    mapped_rows = int(np.count_nonzero(projection >= 0))
    unmapped_rows = int(np.count_nonzero(projection == -1))
    if int(meta.get("mapped_rows", -1)) != mapped_rows:
        raise ValueError("projection mapped-row count does not match metadata")
    if int(meta.get("unmapped_rows", -1)) != unmapped_rows:
        raise ValueError("projection unmapped-row count does not match metadata")
    if np.any(projection < -1) or np.any(projection >= target_vocab_size):
        raise ValueError("projection contains a target ID outside {-1} U target vocabulary")
    buffer = io.BytesIO()
    np.save(buffer, projection, allow_pickle=False)
    content_sha = hashlib.sha256(buffer.getvalue()).hexdigest()
    if meta.get("projection_sha256") != content_sha:
        raise ValueError("projection content hash does not match metadata")
    return {"logits_rows": len(projection), "mapped_rows": mapped_rows,
            "unmapped_rows": unmapped_rows, "projection_sha256": content_sha}


def rebuild_expected_p1_mapping(teacher_path: Path, target_path: Path, *,
                                teacher_eos_id: int, target_eos_id: int
                                ) -> tuple[np.ndarray, dict]:
    """Rebuild the pinned P1 policy from tokenizer bytes with the production builder."""
    try:
        from .teacher_p1_map import build_p1
    except ImportError:  # Direct script execution puts this directory on sys.path.
        from teacher_p1_map import build_p1
    return build_p1(target_path, teacher_path, EXPECTED_TEACHER_LOGITS_DIM,
                    {int(teacher_eos_id): int(target_eos_id)},
                    policy="shared-specials-v1")


def validate_rebuilt_p1_mapping(projection: np.ndarray, meta: dict, *,
                                expected_projection: np.ndarray,
                                expected_meta: dict) -> None:
    """Bind every projection row and builder-defined policy field to a fresh rebuild."""
    if not np.array_equal(projection, expected_projection):
        raise ValueError("projection mapping differs from the full P1 map rebuilt from pinned tokenizer bytes")
    for key, expected_value in expected_meta.items():
        if key not in meta or meta[key] != expected_value:
            raise ValueError(f"projection P1 policy metadata field {key!r} differs from rebuilt tokenizer mapping")


def _read_fixture(path: Path) -> list[str]:
    texts: list[str] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        text = row.get("text") if isinstance(row, dict) else None
        if not isinstance(text, str) or not text:
            raise ValueError(f"fixture row {line_no} must contain non-empty string field 'text'")
        texts.append(text)
    if not texts:
        raise ValueError("fixture must contain at least one public or synthetic text")
    return texts


def prove(source_path: Path, teacher_path: Path, target_path: Path,
          projection_path: Path, projection_meta_path: Path,
          fixture_path: Path, fixture_class: str, out_path: Path) -> dict:
    """Validate a P1 map + tokenizer evidence using only fixture text."""
    hashes = {"source": sha256_file(source_path), "teacher": sha256_file(teacher_path),
              "target": sha256_file(target_path)}
    validate_tokenizer_pins(hashes)
    if fixture_class not in {"public", "synthetic"}:
        raise ValueError("fixture class must be explicitly public or synthetic")
    if out_path.exists() or out_path.is_symlink():
        raise FileExistsError("proof output is create-only")
    try:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(f"TOKENIZER_DEPENDENCY_MISSING: {exc}") from exc
        out_path.mkdir(parents=True)
        source, teacher, target = (Tokenizer.from_file(str(path))
                                   for path in (source_path, teacher_path, target_path))
        if source.get_vocab_size(with_added_tokens=True) != 16384 or target.get_vocab_size(with_added_tokens=True) != 16384:
            raise ValueError("source and target tokenizer vocabularies must each contain 16,384 entries")
        projection = np.load(projection_path, allow_pickle=False)
        map_meta = json.loads(projection_meta_path.read_text(encoding="utf-8"))
        map_check = validate_projection(projection, map_meta, teacher_sha256=hashes["teacher"],
                                        target_sha256=hashes["target"],
                                        teacher_vocab_size=teacher.get_vocab_size(with_added_tokens=True),
                                        target_vocab_size=target.get_vocab_size(with_added_tokens=True))
        if sha256_file(projection_path) != map_check["projection_sha256"]:
            raise ValueError("projection file SHA does not match the metadata projection digest")
        texts = _read_fixture(fixture_path)
        sample_rows = []
        source_docs: list[list[int]] = []
        teacher_docs: list[list[int]] = []
        target_docs: list[list[int]] = []
        source_eos = source.token_to_id("<|endoftext|>")
        target_eos = target.token_to_id("<|endoftext|>")
        teacher_eos = teacher.token_to_id("</s>")
        if teacher_eos is None:
            teacher_eos = teacher.token_to_id("<|endoftext|>")
        if source_eos is None or target_eos is None or teacher_eos is None:
            raise ValueError("source, teacher and target tokenizers must define their pinned document EOS")
        expected_projection, expected_meta = rebuild_expected_p1_mapping(
            teacher_path, target_path, teacher_eos_id=int(teacher_eos),
            target_eos_id=int(target_eos))
        validate_rebuilt_p1_mapping(projection, map_meta,
                                    expected_projection=expected_projection,
                                    expected_meta=expected_meta)
        validate_eos_binding(int(teacher_eos), int(target_eos), map_meta)
        added_check = validate_added_token_exclusions(
            projection, map_meta, teacher_tokenizer=teacher,
            teacher_eos_id=int(teacher_eos), target_eos_id=int(target_eos))
        for index, text in enumerate(texts):
            source_ids = checked_encode_decode(source, text, f"source fixture row {index}")
            teacher_ids = checked_encode_decode(teacher, text, f"teacher fixture row {index}")
            target_ids = checked_encode_decode(target, text, f"target fixture row {index}")
            source_docs.append([*source_ids, int(source_eos)])
            teacher_docs.append([*teacher_ids, int(teacher_eos)])
            target_docs.append([*target_ids, int(target_eos)])
            sample_rows.append({"text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                "source_token_count_with_eos": len(source_ids) + 1,
                                "target_token_count_with_eos": len(target_ids) + 1})
            sample_rows[-1]["teacher_token_count_with_eos"] = len(teacher_ids) + 1
        proof = {
            "schema": SCHEMA,
            "status": "STRUCTURAL_SYNTHETIC_OR_PUBLIC_PROOF_ONLY",
            "fixture_class": fixture_class,
            "tokenizers": {name: {"sha256": digest} for name, digest in hashes.items()},
            "source_target_vocab_size": 16384,
            "teacher_logits_rows_validated": len(projection),
            "teacher_tokenizer_vocab_size": teacher.get_vocab_size(with_added_tokens=True),
            "projection": {**map_check, "mapping_rebuilt_from_pinned_tokenizers": True,
                           "policy": expected_meta["policy"],
                           "metadata_path": projection_meta_path.name,
                           "array_path": projection_path.name,
                           "metadata_sha256": sha256_file(projection_meta_path),
                           "array_file_sha256": sha256_file(projection_path)},
            "roundtrip": {"fixture_rows": sample_rows,
                          "all_source_teacher_and_target_utf8_roundtrips": True,
                          "source_token_stream_sha256": token_stream_digest(hashes["source"], "fixture", source_docs),
                          "teacher_token_stream_sha256": token_stream_digest(hashes["teacher"], "fixture", teacher_docs),
                          "target_token_stream_sha256": token_stream_digest(hashes["target"], "fixture", target_docs)},
            "eos_binding": {"teacher_eos_id": int(teacher_eos), "target_eos_id": int(target_eos),
                            "map_metadata_translation_verified": True,
                            "added_token_policy_verified": added_check},
            "digest_basis": {
                "item_membership": "ordered split + opaque item digest only; token counts excluded",
                "token_stream": "tokenizer SHA-256 + split + length-prefixed uint32 document IDs",
                "synthetic_membership_example_sha256": membership_digest(
                    [("fixture", hashlib.sha256(text.encode("utf-8")).hexdigest()) for text in texts]),
                "real_split_membership_validated": False,
                "real_split_token_stream_validated": False,
            },
            "probability_mass_coverage": "NOT_MEASURED; this proof is not a mass-coverage claim",
        }
        out_path.joinpath("compatibility_proof.json").write_text(
            json.dumps(proof, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        return proof
    except BaseException:
        # Preserve partial evidence for inspection; never delete or overwrite.
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source-tokenizer", type=Path, required=True)
    ap.add_argument("--teacher-tokenizer", type=Path, required=True)
    ap.add_argument("--target-tokenizer", type=Path, required=True)
    ap.add_argument("--projection", type=Path, required=True, help="P1 .npy produced by teacher_p1_map.py")
    ap.add_argument("--projection-meta", type=Path, required=True, help="matching P1 metadata JSON")
    ap.add_argument("--fixture", type=Path, required=True, help="JSONL rows containing {\"text\": ...}")
    ap.add_argument("--fixture-class", choices=("public", "synthetic"), required=True)
    ap.add_argument("--out", type=Path, required=True, help="create-only proof directory")
    args = ap.parse_args(argv)
    try:
        proof = prove(args.source_tokenizer, args.teacher_tokenizer, args.target_tokenizer,
                      args.projection, args.projection_meta, args.fixture,
                      args.fixture_class, args.out)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": proof["status"], "out": str(args.out),
                      "projection_sha256": proof["projection"]["projection_sha256"],
                      "fixture_rows": len(proof["roundtrip"]["fixture_rows"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
