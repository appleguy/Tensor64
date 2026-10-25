#!/usr/bin/env python3
"""Bindings for the shared-original-byte BPB sensitivity scorer.

This module does not alter the frozen Q16 scorer. Tokenizer files and their
digests are explicit inputs because the public checkout does not pin the
private frozen tokenizer paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Callable, Mapping, Sequence

from experiments.teacher_transfer_v1 import shared_byte_bpb as shared


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _bytelevel_decoder() -> dict[str, int]:
    """Return the reversible GPT-2/ByteLevel visible-Unicode to byte map."""
    bs = list(range(ord("!"), ord("~") + 1))
    bs += list(range(ord("¡"), ord("¬") + 1))
    bs += list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _contains_bytelevel(node: object) -> bool:
    if isinstance(node, dict):
        return node.get("type") == "ByteLevel" or any(_contains_bytelevel(v) for v in node.values())
    if isinstance(node, list):
        return any(_contains_bytelevel(v) for v in node)
    return False


def build_tokenizer_encoder(tokenizer_json: Path, expected_sha256: str) -> Callable[[str], Sequence[shared.Piece]]:
    """Build an exact byte-level BPE encoder after verifying the tokenizer file digest."""
    path = Path(tokenizer_json)
    if len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256):
        raise ValueError("expected_sha256 must be a lowercase SHA-256 hex digest")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"tokenizer SHA-256 mismatch: expected {expected_sha256}, got {actual}")

    raw = json.loads(path.read_text(encoding="utf8"))
    if raw.get("model", {}).get("type") != "BPE":
        raise ValueError("only tokenizer.json BPE models are supported")
    if not _contains_bytelevel(raw.get("pre_tokenizer")) or not _contains_bytelevel(raw.get("decoder")):
        raise ValueError("tokenizer.json must use ByteLevel pre-tokenization and decoding")

    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise RuntimeError("the 'tokenizers' package is required for tokenizer.json bindings") from exc
    tokenizer = Tokenizer.from_file(str(path))
    special_ids = {int(item["id"]) for item in raw.get("added_tokens", []) if item.get("special", False)}
    byte_map = _bytelevel_decoder()
    digest = actual

    def encode(text: str) -> Sequence[shared.Piece]:
        if not isinstance(text, str):
            raise TypeError("tokenizer input must be str")
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        pieces = []
        for token_id in ids:
            if token_id in special_ids:
                raise ValueError(f"special/control token {token_id} has no source-byte emission")
            token = tokenizer.id_to_token(token_id)
            if token is None:
                raise ValueError(f"tokenizer has no token string for id {token_id}")
            try:
                emitted = bytes(byte_map[ch] for ch in token)
            except KeyError as exc:
                raise ValueError(f"token {token_id} is not represented by the ByteLevel alphabet") from exc
            if not emitted:
                raise ValueError(f"token {token_id} emits no source bytes")
            pieces.append(shared.Piece(token_id, emitted))
        source = text.encode("utf8", "strict")
        if b"".join(piece.data for piece in pieces) != source:
            raise ValueError("tokenizer byte emissions do not exactly reproduce source UTF-8")
        return pieces

    encode.tokenizer_sha256 = digest  # type: ignore[attr-defined]
    encode.tokenizer_path = str(path)  # type: ignore[attr-defined]
    return encode


def build_checkpoint_scorer(checkpoint_path: Path, arm: str) -> Callable[[str, Sequence[shared.Piece]], Sequence[float]]:
    """Load a frozen Q16 compact T64CS arm on CPU and return fresh-window NLL scoring."""
    import torch
    from experiments.t64_quality.q16_score_checkpoint_v1 import (
        load_model, validate_frozen_q16_arm_config,
    )

    model, checkpoint_sha256, checkpoint = load_model(Path(checkpoint_path))
    config = checkpoint.get("arch_config")
    if not isinstance(config, dict):
        raise ValueError("checkpoint lacks arch_config")
    validate_frozen_q16_arm_config(config, arm)
    vocab_size = int(config["vocab_size"])
    bos_id, pad_id = 0, 1

    def score_token_nll(label: str, fresh_window_pieces: Sequence[shared.Piece]) -> Sequence[float]:
        del label  # The checkpoint is already bound to the explicit frozen arm above.
        ids = []
        for piece in fresh_window_pieces:
            token_id = piece.token_id
            if type(token_id) is not int or not 0 <= token_id < vocab_size:
                raise ValueError("window token ID is outside the checkpoint vocabulary")
            if token_id in (bos_id, pad_id):
                raise ValueError("BOS/PAD are forbidden as target tokens")
            if not piece.data:
                raise ValueError("empty/special emitted token is forbidden")
            ids.append(token_id)
        if not 1 <= len(ids) <= 256:
            raise ValueError("fresh window must contain 1..256 target tokens")

        # This mirrors the frozen scorer: BOS is input-only, and each invocation
        # calls the model from position zero with no carried KV or Engram state.
        x = torch.tensor([[bos_id] + ids[:-1]], dtype=torch.long, device="cpu")
        y = torch.tensor([ids], dtype=torch.long, device="cpu")
        with torch.inference_mode():
            logits, _ = model(x)
            nll = -torch.log_softmax(logits.float(), dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
        values = nll[0].tolist()
        if len(values) != len(ids) or any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("checkpoint produced invalid natural-log token NLL")
        return values

    score_token_nll.arm = arm  # type: ignore[attr-defined]
    score_token_nll.checkpoint_sha256 = checkpoint_sha256  # type: ignore[attr-defined]
    return score_token_nll


def document_set_sha256(documents: Sequence[bytes]) -> str:
    h = hashlib.sha256()
    for document in documents:
        if not isinstance(document, bytes):
            raise TypeError("documents must be original UTF-8 bytes")
        h.update(len(document).to_bytes(8, "big"))
        h.update(document)
    return h.hexdigest()


def _p99(values: Sequence[int]) -> int:
    if not values:
        raise ValueError("no windows were derived")
    ordered = sorted(values)
    return ordered[math.ceil(0.99 * len(ordered)) - 1]


def derive_byte_budget_feasibility(
    documents: Sequence[bytes],
    encoders: Mapping[str, Callable[[str], Sequence[shared.Piece]]],
    tokenizer_hashes: Mapping[str, str],
    *,
    max_target_tokens: int = 256,
    max_bytes: int = 1024,
    boundary: str = "grapheme",
) -> dict:
    """Return the largest feasible candidate budget, without accepting model scores."""
    if not documents or not encoders:
        raise ValueError("nonempty documents and encoders are required")
    if type(max_target_tokens) is not int or max_target_tokens < 1:
        raise ValueError("max_target_tokens must be positive")
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    if set(tokenizer_hashes) != set(encoders):
        raise ValueError("tokenizer hashes must be supplied for every encoder")
    for label, digest in tokenizer_hashes.items():
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"{label}: invalid tokenizer SHA-256")
    for doc in documents:
        if not doc:
            raise ValueError("documents must be nonempty")
        doc.decode("utf8", "strict")

    selected = None
    selected_table = None
    candidates_examined = 0
    for budget in range(max_bytes, 0, -1):
        candidates_examined += 1
        table_values = {label: [] for label in encoders}
        try:
            for doc in documents:
                doc.decode("utf8", "strict")
                spans, _ = shared.plan_windows(
                    doc, encoders,
                    shared.Policy("shared_bytes", boundary, budget, "error", "score_reset"),
                )
                for start, stop in spans:
                    segment = doc[start:stop].decode("utf8", "strict")
                    for label, encode in encoders.items():
                        pieces = tuple(encode(segment))
                        # The shared scorer applies the same token/byte validity check.
                        shared._checked(pieces, segment.encode("utf8"), label)
                        table_values[label].append(len(pieces))
        except ValueError:
            continue
        table = {
            label: {"windows": len(values), "p99_tokens_per_window": _p99(values),
                    "max_tokens_per_window": max(values)}
            for label, values in table_values.items()
        }
        if all(row["p99_tokens_per_window"] <= max_target_tokens for row in table.values()):
            selected, selected_table = budget, table
            break
    if selected is None:
        raise ValueError(f"no candidate byte budget satisfies p99 <= {max_target_tokens} for every arm")

    policy = {"reset": "shared_bytes", "boundary": boundary, "max_bytes": selected,
              "oversize": "error", "retokenization": "score_reset",
              "max_target_tokens": max_target_tokens,
              "p99_method": "nearest_rank_ceil_0.99_n"}
    return {
        "schema": "t64-shared-byte-feasibility-v1",
        "policy": policy,
        "document_set_sha256": document_set_sha256(documents),
        "document_count": len(documents),
        "tokenizer_sha256": dict(sorted(tokenizer_hashes.items())),
        "per_arm_p99": selected_table,
        "candidate_max_bytes_ceiling": max_bytes,
        "candidates_examined_descending": candidates_examined,
        "quality_scores_used": False,
    }


def _parse_assignments(values: Sequence[str], *, label: str) -> dict[str, str]:
    result = {}
    for value in values:
        key, sep, content = value.partition("=")
        if not sep or not key or not content or key in result:
            raise ValueError(f"{label} entries must be unique LABEL=VALUE assignments")
        result[key] = content
    return result


def _load_documents(path: Path) -> list[bytes]:
    rows = json.loads(Path(path).read_text(encoding="utf8"))
    if not isinstance(rows, list) or not rows or any(not isinstance(row, str) for row in rows):
        raise ValueError("--docs must be a nonempty JSON array of UTF-8 strings")
    return [row.encode("utf8", "strict") for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", required=True, type=Path,
                        help="JSON array of original UTF-8 document strings")
    parser.add_argument("--tokenizer", action="append", required=True, metavar="LABEL=PATH=SHA256")
    parser.add_argument("--arm", action="append", default=[], metavar="LABEL=FROZEN_ARM")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument("--max-bytes", type=int, default=1024,
                        help="largest byte-budget candidate to examine")
    parser.add_argument("--max-target-tokens", type=int, default=256)
    parser.add_argument("--boundary", choices=("token", "grapheme", "word"), default="grapheme")
    parser.add_argument("--output", type=Path, help="write JSON receipt; default stdout")
    args = parser.parse_args()
    try:
        tokenizer_specs = {}
        for spec in args.tokenizer:
            label, sep1, rest = spec.partition("=")
            path, sep2, digest = rest.rpartition("=")
            if not sep1 or not sep2 or not label or not path or not digest or label in tokenizer_specs:
                raise ValueError("--tokenizer entries must be unique LABEL=PATH=SHA256 assignments")
            tokenizer_specs[label] = (Path(path), digest)
        encoders = {label: build_tokenizer_encoder(path, digest)
                    for label, (path, digest) in tokenizer_specs.items()}
        docs = _load_documents(args.docs)
        receipt = derive_byte_budget_feasibility(
            docs, encoders, {label: digest for label, (_, digest) in tokenizer_specs.items()},
            max_target_tokens=args.max_target_tokens, max_bytes=args.max_bytes, boundary=args.boundary,
        )
        checkpoints = _parse_assignments(args.checkpoint, label="--checkpoint")
        arms = _parse_assignments(args.arm, label="--arm")
        if checkpoints:
            if set(checkpoints) != set(encoders) or set(arms) != set(encoders):
                raise ValueError("scoring requires one --checkpoint and --arm for every tokenizer label")
            callbacks = {label: build_checkpoint_scorer(Path(checkpoints[label]), arms[label])
                         for label in encoders}

            def dispatch(label: str, pieces: Sequence[shared.Piece]) -> Sequence[float]:
                return callbacks[label](label, pieces)

            receipt["scoring"] = shared.score_documents(
                docs, encoders, dispatch,
                shared.Policy("shared_bytes", args.boundary, receipt["policy"]["max_bytes"],
                              "error", "score_reset", args.max_target_tokens),
            )
            receipt["scoring_arms"] = dict(sorted(arms.items()))
            receipt["scoring_checkpoints_sha256"] = {
                label: callbacks[label].checkpoint_sha256 for label in sorted(callbacks)
            }
        elif args.arm:
            raise ValueError("--arm requires --checkpoint for every tokenizer label")
        output = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf8")
        else:
            print(output, end="")
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
