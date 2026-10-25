#!/usr/bin/env python3
"""CPU shared-original-byte-span BPB scorer; a NEW sensitivity policy, never Q16's frozen primary.

Plan on common full-document token boundaries; optionally require Unicode grapheme or word
boundaries. Retokenize each reset window *from its original text* and evaluate from a fresh
model state. Uniform per-byte token NLL attribution is accounting, NOT an exact likelihood
for an arbitrary partial token. Token boundary matching is not a guarantee of retokenized
token-ID matching. The scorer detects and reports this drift.

The callback is responsible for computing full-vocabulary, per-target-token causal NLL
at the given fresh reset; the CPU toy oracle bundled here demonstrates its contract.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

LN2 = math.log(2)


@dataclass(frozen=True)
class Piece:
    token_id: int | str
    data: bytes


@dataclass(frozen=True)
class Policy:
    reset: str                       # 'document' or 'shared_bytes': always explicitly selected
    boundary: str = "grapheme"       # 'token', 'grapheme', or 'word'
    max_bytes: int | None = None      # required for shared_bytes; soft ONLY with oversize='allow'
    oversize: str = "error"          # 'error' or 'allow'
    retokenization: str = "score_reset"  # 'score_reset' or 'reject_drift'
    max_target_tokens: int | None = None  # optional hard context guard per reset window

    def __post_init__(self):
        if self.reset not in ("document", "shared_bytes"):
            raise ValueError("reset must be document or shared_bytes")
        if self.boundary not in ("token", "grapheme", "word"):
            raise ValueError("boundary must be token, grapheme, or word")
        if self.oversize not in ("error", "allow"):
            raise ValueError("oversize must be error or allow")
        if self.retokenization not in ("score_reset", "reject_drift"):
            raise ValueError("retokenization must be score_reset or reject_drift")
        if self.max_target_tokens is not None and (type(self.max_target_tokens) is not int or self.max_target_tokens < 1):
            raise ValueError("max_target_tokens must be positive")
        if self.reset == "shared_bytes":
            if type(self.max_bytes) is not int or self.max_bytes < 1:
                raise ValueError("shared_bytes requires a positive max_bytes")
        elif self.max_bytes is not None:
            raise ValueError("document reset must not specify max_bytes")


def _text(raw: bytes) -> str:
    if not isinstance(raw, bytes):
        raise TypeError("source must be original UTF-8 bytes")
    return raw.decode("utf8", "strict")


def _checked(pieces: Sequence[Piece], raw: bytes, label: str) -> tuple[Piece, ...]:
    pieces = tuple(pieces)
    if any(not isinstance(p, Piece) or not isinstance(p.data, bytes) or not p.data for p in pieces):
        raise ValueError(f"{label}: blank, special or malformed emitted token")
    if b"".join(p.data for p in pieces) != raw:
        raise ValueError(f"{label}: normalized, lost or invented bytes; source alignment invalid")
    return pieces


def _ends(pieces: Sequence[Piece]) -> set[int]:
    ends = {0}
    pos = 0
    for p in pieces:
        pos += len(p.data)
        ends.add(pos)
    return ends


def _linguistic_offsets(text: str, boundary: str) -> set[int]:
    if boundary == "token":
        # A byte-level tokenizer may end inside a UTF-8 scalar: never reset there.
        offsets = {0}
        pos = 0
        for ch in text:
            pos += len(ch.encode("utf8"))
            offsets.add(pos)
        return offsets
    try:
        import regex  # Unicode UAX #29 extended grapheme clusters, regex \X.
    except ImportError as exc:
        raise RuntimeError("grapheme/word policies require the 'regex' Python package") from exc
    if boundary == "grapheme":
        chunks = [m.group() for m in regex.finditer(r"\X", text)]
        pos, offsets = 0, {0}
        for chunk in chunks:
            pos += len(chunk.encode("utf8"))
            offsets.add(pos)
        return offsets
    # regex.WORD activates Unicode default word boundaries; intersect grapheme ends.
    char_offsets = [0]
    for ch in text:
        char_offsets.append(char_offsets[-1] + len(ch.encode("utf8")))
    graphemes = _linguistic_offsets(text, "grapheme")
    return graphemes & {char_offsets[m.start()] for m in regex.finditer(r"\b", text, flags=regex.WORD)}


def plan_windows(raw: bytes, encoders: Mapping[str, Callable[[str], Sequence[Piece]]],
                 policy: Policy) -> tuple[list[tuple[int, int]], dict[str, tuple[Piece, ...]]]:
    text = _text(raw)
    if not raw or not encoders:
        raise ValueError("nonempty source and at least one encoder required")
    full = {label: _checked(encode(text), raw, label) for label, encode in encoders.items()}
    if policy.reset == "document":
        return [(0, len(raw))], full
    ends = set.intersection(*(_ends(v) for v in full.values()))
    eligible = sorted(ends & _linguistic_offsets(text, policy.boundary))
    if eligible[0] != 0 or eligible[-1] != len(raw):
        raise ValueError("no common, boundary-safe document endpoints")
    spans = []
    start = 0
    while start < len(raw):
        hi = bisect.bisect_right(eligible, start + policy.max_bytes)  # latest common boundary within the budget
        if hi and eligible[hi - 1] > start:
            stop = eligible[hi - 1]
        else:
            if policy.oversize == "error":
                raise ValueError(f"no common {policy.boundary} boundary within {policy.max_bytes} bytes at {start}")
            stop = eligible[bisect.bisect_right(eligible, start)]
        spans.append((start, stop))
        start = stop
    return spans, full


def byte_attribution(pieces: Sequence[Piece], nll_nats: Sequence[float]) -> list[float]:
    """Assign each whole-token NLL evenly across its emitted bytes, conserving token mass."""
    if len(pieces) != len(nll_nats):
        raise ValueError("token NLL length mismatch")
    out = []
    for p, nll in zip(pieces, nll_nats):
        if type(nll) not in (int, float) or not math.isfinite(nll) or nll < 0:
            raise ValueError("NLL must be finite, numeric, nonnegative")
        if not p.data:
            raise ValueError("empty token cannot carry byte NLL")
        out.extend([nll / len(p.data)] * len(p.data))
    return out


def score_document(raw: bytes, encoders: Mapping[str, Callable[[str], Sequence[Piece]]],
                   nll_callback: Callable[[str, Sequence[Piece]], Sequence[float]],
                   policy: Policy) -> dict:
    """nll_callback(label,pieces) MUST reset all model state and prepend its declared BOS."""
    spans, full = plan_windows(raw, encoders, policy)
    values = {label: {"token_nll_nats": 0., "byte_nll_nats": 0., "tokens": 0,
                      "drift_windows": 0, "windows": 0, "bytes": 0}
              for label in encoders}
    for start, stop in spans:
        segment = raw[start:stop]
        segtext = _text(segment)  # never replacement-decode a partial UTF-8 codepoint
        for label, encode in encoders.items():
            # For document reset, use the exact full-document encoding.
            pcs = _checked(encode(segtext), segment, label)
            # A common boundary makes slicing well-defined, but retokenizing at a BOS
            # reset can change token IDs or segmentation. Never silently use old IDs.
            at, expected = 0, []
            for p in full[label]:
                nxt = at + len(p.data)
                if at >= start and nxt <= stop:
                    expected.append(p)
                at = nxt
            drift = tuple(expected) != pcs
            if drift and policy.retokenization == "reject_drift":
                raise ValueError(f"{label}: retokenization drift at span {start}:{stop}")
            if policy.max_target_tokens is not None and len(pcs) > policy.max_target_tokens:
                raise ValueError(f"{label}: {len(pcs)} targets exceed hard context cap "+
                                 f"{policy.max_target_tokens} at span {start}:{stop}")
            nll = tuple(nll_callback(label, pcs))
            attrib = byte_attribution(pcs, nll)
            if len(attrib) != len(segment):
                raise AssertionError("byte attribution length drift")
            a = math.fsum(attrib)
            t = math.fsum(nll)
            if not math.isclose(a, t, rel_tol=1e-12, abs_tol=1e-12):
                raise AssertionError("token/byte NLL conservation violated")
            rec = values[label]
            rec["token_nll_nats"] += t
            rec["byte_nll_nats"] += a
            rec["tokens"] += len(pcs)
            rec["drift_windows"] += int(drift)
            rec["windows"] += 1
            rec["bytes"] += len(segment)
    for label, rec in values.items():
        if rec["bytes"] != len(raw):
            raise AssertionError(f"{label}: incomplete or duplicated source coverage")
        rec["bpb"] = rec["token_nll_nats"] / (LN2 * len(raw))
        rec["coverage_fraction"] = rec["bytes"] / len(raw)
    return {"policy": asdict(policy), "source_sha256": hashlib.sha256(raw).hexdigest(),
            "source_bytes": len(raw),
            "windows": [list(span) for span in spans], "results": values}


def score_documents(documents: Sequence[bytes], encoders: Mapping[str, Callable[[str], Sequence[Piece]]],
                    nll_callback: Callable[[str, Sequence[Piece]], Sequence[float]],
                    policy: Policy) -> dict:
    if not documents:
        raise ValueError("no documents")
    rows = [score_document(doc, encoders, nll_callback, policy) for doc in documents]
    total_bytes = sum(len(doc) for doc in documents)
    results = {}
    for label in encoders:
        results[label] = {
            "scored_bytes": sum(r["results"][label]["bytes"] for r in rows),
            "total_nll_nats": math.fsum(r["results"][label]["token_nll_nats"] for r in rows),
            "attributed_nll_nats": math.fsum(r["results"][label]["byte_nll_nats"] for r in rows),
            "drift_windows": sum(r["results"][label]["drift_windows"] for r in rows),
            "tokens": sum(r["results"][label]["tokens"] for r in rows)}
        results[label]["bpb"] = results[label]["total_nll_nats"] / (total_bytes * LN2)
        results[label]["coverage_fraction"] = results[label]["scored_bytes"] / total_bytes
        if results[label]["scored_bytes"] != total_bytes:
            raise AssertionError("coverage mismatch")
    policy_json = json.dumps(asdict(policy), sort_keys=True, separators=(",", ":"))
    h = hashlib.sha256()
    for doc in documents:
        h.update(len(doc).to_bytes(8, "big"))
        h.update(doc)
    return {"schema": "t64-shared-byte-bpb-v1", "policy": asdict(policy),
            "policy_sha256": hashlib.sha256(policy_json.encode()).hexdigest(),
            "dataset_sha256": h.hexdigest(),
            "document_count": len(documents), "source_bytes": total_bytes,
            "total_windows": sum(len(r["windows"]) for r in rows), "results": results,
            "documents": [
                {"source_sha256": row["source_sha256"], "source_bytes": row["source_bytes"],
                 "window_count": len(row["windows"]),
                 "results": {label: {"nll_nats": rec["token_nll_nats"], "bpb": rec["bpb"],
                                     "bytes": rec["bytes"], "drift_windows": rec["drift_windows"]}
                             for label, rec in row["results"].items()}}
                for row in rows]}


def fixed_char_encoder(width: int) -> Callable[[str], list[Piece]]:
    """TOY UTF-8-preserving character segmentation, NOT an 8K/12K/16K tokenizer."""
    if width < 1:
        raise ValueError("width must be positive")
    def encode(text: str) -> list[Piece]:
        cs = list(text)
        return [Piece("".join(cs[i:i+width]), "".join(cs[i:i+width]).encode("utf8"))
                for i in range(0, len(cs), width)]
    return encode


def byte_oracle(label: str, pcs: Sequence[Piece]) -> list[float]:
    """TOY 1 bit per original byte, invariant to segmentation and reset."""
    return [len(p.data) * LN2 for p in pcs]


PUBLIC_DOCS = (  # SYNTHETIC/TOY, public crafted source bytes; no private corpus
    "A quick brown fox.", "Hello, world!", "midword boundary", "  leading",
    "caf\u00e9", "cafe\u0301", "a\u0327\u0301", "I \U0001f469\u200d\U0001f4bb code",
    "\U0001f1fa\U0001f1f8 / \u2764\ufe0f", "na\u00efve", "a\u20acb", "Hello\r\nworld",
    "\u5317\u4eac", "\u0e01\u0e32\u0e23", "a b c", "\tstart\nend ",
    "pseudotokenization", "123456789", "multiple    spaces",
    "https://example.org/docs?q=1", "a\U0001f642b\U0001f642c", "fin.",
    "The quick brown fox jumps over the lazy dog. " * 12,
)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Public/TOY CPU oracle; no checkpoint/private corpus access")
    ap.add_argument("--reset-policy", choices=["document", "shared_bytes"], required=True)
    ap.add_argument("--boundary", choices=["token", "grapheme", "word"], default="grapheme")
    ap.add_argument("--max-bytes", type=int, default=None)
    ap.add_argument("--oversize", choices=["error", "allow"], default="allow")
    ap.add_argument("--retokenization", choices=["score_reset", "reject_drift"], default="score_reset")
    ap.add_argument("--max-target-tokens", type=int)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args(argv)
    policy = Policy(args.reset_policy, args.boundary, args.max_bytes, args.oversize, args.retokenization,
                    args.max_target_tokens)
    docs = [t.encode("utf8") for t in PUBLIC_DOCS]
    encoders = {"TOY-8K": fixed_char_encoder(1), "TOY-12K": fixed_char_encoder(2),
                "TOY-16K": fixed_char_encoder(3)}
    receipt = score_documents(docs, encoders, byte_oracle, policy)
    receipt["evidence_label"] = "SYNTHETIC/TOY"
    receipt["tokenizer_labels_are_nominal"] = True
    if args.output:
        args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "documents"}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
