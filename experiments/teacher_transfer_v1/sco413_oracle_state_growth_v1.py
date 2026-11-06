#!/usr/bin/env python3
"""SCO-413 / SCO-634: how fast does the exact byte-event oracle's state grow?

HOST (CPU, tokenizer-only) measurement.  No model weights, no C1 text, no logits.

The exact multi-token byte-event oracle (sco301_multitoken_completion_oracle_v1.
complete_byte_prefix, imported and driven unmodified) enumerates teacher-token
histories whose bytes are a strict prefix of a requested Ultra piece and sums the
teacher tokens whose bytes start with the remaining requested bytes.  Which
histories exist depends ONLY on the teacher tokenizer, so we drive the real
oracle with a model-free stub and count what it enumerates.

Stub / wrapper (why it is a wrapper, not a literal probability-1 stub):
  complete_byte_prefix demands a NORMALIZED next-token distribution (sum 1 within
  1e-8, validated on every query) and asserts total path-mass conservation, so a
  literal "every probability = 1" stub is rejected.  UniformStubTeacher therefore
  returns the uniform distribution p = 1/V over the V ordinary teacher tokens
  ("every continuation has the same probability"), folds all byte-inconsistent
  ordinary tokens plus all special tokens into one terminal sink branch (the
  oracle counts that as failure, exactly what it does with each mismatching
  token), and uses a sorted-vocabulary range lookup instead of scanning V tokens
  per query.  Path counts are read off the wrapper (one call per visited history;
  the oracle never revisits or merges histories) and cross-checked three ways:
  oracle query counter, oracle success mass versus sum(count_by_depth * p^depth),
  and an independent polynomial dynamic program.

By default the (possibly thousands of) success tokens at a node are folded into
ONE aggregate success branch of the same total mass; expand_success=True emits
one branch per token (used by the tests and by a random in-run verification
sample to show the two give identical counts, queries and mass).

Definitions (all per Ultra piece X of L bytes and one teacher tokenizer):
  history          teacher-token sequence whose concatenated bytes are a strict
                   prefix X[:i], 0 <= i < L (the empty history is the root)
  queries          number of histories = teacher next-token distributions needed
  segmentations    teacher-token sequences t1..tn where t1..t(n-1) is a history
                   and tn's bytes start with the remaining X[i:] (cylinder event;
                   tn may overshoot X).  exact = those where tn == X[i:].
  frontier_d       number of histories with exactly d tokens (batch width of a
                   level-synchronous evaluation); max_frontier = max over d
  depth            tokens in the longest valid segmentation
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import sco301_multitoken_completion_oracle_v1 as oracle  # noqa: E402  (reused, not copied)
from sco301_multitoken_completion_oracle_v1 import TeacherBranch, complete_byte_prefix  # noqa: E402

SCHEMA = "tensor64-sco413-oracle-state-growth-v1"
EVIDENCE = "HOST tokenizer-only; no model weights, no C1 text or logits"

# ----------------------------------------------------------------------------
# Fixed inputs (tokenizer JSON files only)
# ----------------------------------------------------------------------------
PRIV = Path("/Volumes/NVM/Tensor64-Private/working")
ULTRA_DIR = PRIV / "training_panel/ultra16k_native_20261030_v1"
ULTRA_CANDIDATES = ("direct", "reason_8", "reason_16", "reason_30")
C1_MANIFEST = (PRIV / "teacher_instruction_transfer_20261101/REAL_LFM_POSTTRAINED_BF16_C1_20261101"
               "/PROJECTED_C1_258_EVENTS/MANIFEST.json")
TEACHERS = {
    "lfm": PRIV / "teacher_instruction_transfer_20261101/lfm-post/tokenizer.json",
    "nemotron": PRIV / "teacher_instruction_transfer_20261101/nemotron-post/tokenizer.json",
    "qwen": PRIV / "teacher_transfer_v1/qwen38/Qwen_Qwen3.8-27B/tokenizer.json",
}
DEFAULT_QUERY_CAP = 2_000_000
DEFAULT_TIME_CAP_S = 20.0
ASCII_WS = frozenset(b" \t\n\r\x0b\x0c")
LEN_BUCKETS = ("1", "2-3", "4-7", "8-15", "16+")
C1_QUALIFIED_POSITIONS = 606  # SCO-413 report: rows under the frozen first-byte mask


def sha256_file(path: os.PathLike | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Byte vocabulary (tokenizer.json -> ordinary token byte strings)
# ----------------------------------------------------------------------------
def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


_UNICODE_TO_BYTE = {v: k for k, v in _bytes_to_unicode().items()}


def _succ(prefix: bytes) -> bytes | None:
    """Smallest byte string greater than every string that starts with prefix."""
    p = prefix.rstrip(b"\xff")
    if not p:
        return None
    return p[:-1] + bytes([p[-1] + 1])


class ByteVocab:
    """Ordinary teacher tokens as byte strings with prefix-range lookups."""

    def __init__(self, name: str, pairs: Iterable[tuple[bytes, int]], info: dict | None = None):
        by_key: dict[bytes, list[int]] = {}
        for b, i in pairs:
            if not b:
                raise ValueError("zero-byte ordinary token is not allowed in a ByteVocab")
            by_key.setdefault(bytes(b), []).append(int(i))
        self.name = name
        self.keys: list[bytes] = sorted(by_key)
        self.ids: list[tuple[int, ...]] = [tuple(sorted(by_key[k])) for k in self.keys]
        self.key_to_ids: dict[bytes, tuple[int, ...]] = dict(zip(self.keys, self.ids))
        self.cum: list[int] = [0]
        for t in self.ids:
            self.cum.append(self.cum[-1] + len(t))
        self.total: int = self.cum[-1]  # V = number of ordinary token IDs
        self.max_id: int = max((i for t in self.ids for i in t), default=-1)
        self.info = dict(info or {})

    def mult(self, b: bytes) -> int:
        t = self.key_to_ids.get(b)
        return len(t) if t else 0

    def prefixed_range(self, s: bytes) -> tuple[int, int]:
        lo = bisect.bisect_left(self.keys, s)
        upper = _succ(s)
        hi = len(self.keys) if upper is None else bisect.bisect_left(self.keys, upper)
        return lo, hi

    def count_prefixed(self, s: bytes) -> int:
        lo, hi = self.prefixed_range(s)
        return self.cum[hi] - self.cum[lo]


def load_byte_vocab(path: os.PathLike | str, name: str) -> ByteVocab:
    """Read a ByteLevel-BPE tokenizer.json: ordinary tokens = every vocab/added
    token whose added_tokens entry is not special."""
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    vocab = d["model"]["vocab"]
    added = d.get("added_tokens", [])
    special = {a["id"] for a in added if a.get("special")}
    pairs: list[tuple[bytes, int]] = []
    n_bad = n_empty = 0
    vocab_ids = set(vocab.values())
    for s, i in vocab.items():
        if i in special:
            continue
        try:
            b = bytes(_UNICODE_TO_BYTE[c] for c in s)
        except KeyError:
            n_bad += 1
            b = s.encode("utf-8")
        if not b:
            n_empty += 1
            continue
        pairs.append((b, i))
    n_added_ordinary = 0
    for a in added:  # non-special added tokens that are not already vocab entries
        if not a.get("special") and a["id"] not in vocab_ids:
            b = a["content"].encode("utf-8")
            if b:
                pairs.append((b, a["id"]))
                n_added_ordinary += 1
    info = {
        "tokenizer_path": str(path),
        "tokenizer_sha256": sha256_file(path),
        "model_type": d["model"].get("type"),
        "vocab_entries": len(vocab),
        "added_tokens": len(added),
        "special_ids_excluded": len(special),
        "added_nonspecial_outside_vocab": n_added_ordinary,
        "bytelevel_unmappable_tokens": n_bad,
        "zero_byte_tokens_skipped": n_empty,
        "normalizer": (d.get("normalizer") or {}).get("type"),
    }
    bv = ByteVocab(name, pairs, info)
    bv.info["ordinary_token_ids"] = bv.total
    bv.info["distinct_byte_strings"] = len(bv.keys)
    bv.info["duplicate_byte_strings"] = sum(1 for t in bv.ids if len(t) > 1)
    return bv


def ultra_pieces(path: os.PathLike | str) -> list[tuple[int, bytes]]:
    """All ordinary Ultra pieces (every ID except added specials), sorted by ID."""
    bv = load_byte_vocab(path, "ultra")
    out = [(i, k) for k, t in zip(bv.keys, bv.ids) for i in t]
    out.sort()
    return out


def identify_ultra() -> dict:
    """Which Ultra16K candidate is the frozen one: match the SHA-256 of each
    candidate tokenizer.json to student_tokenizer_sha256 in the C1 MANIFEST.json
    (metadata only; nothing else of the manifest is used)."""
    cands = {}
    for c in ULTRA_CANDIDATES:
        p = ULTRA_DIR / c / "tokenizer.json"
        cands[c] = {"path": str(p), "sha256": sha256_file(p)}
    manifest_sha = None
    try:
        manifest_sha = json.loads(C1_MANIFEST.read_text(encoding="utf-8")).get("student_tokenizer_sha256")
    except (OSError, ValueError):
        manifest_sha = None
    matches = [c for c in ULTRA_CANDIDATES if manifest_sha and cands[c]["sha256"] == manifest_sha]
    if matches:
        chosen, how = matches[0], "sha256 matches C1 MANIFEST.json student_tokenizer_sha256"
        established = True
    else:
        chosen, how = "direct", "C1 manifest SHA not matched or unreadable; defaulted to direct"
        established = False
    return {
        "chosen_variant": chosen,
        "chosen_path": cands[chosen]["path"],
        "chosen_sha256": cands[chosen]["sha256"],
        "established_from_c1_manifest": established,
        "how": how,
        "c1_manifest_student_tokenizer_sha256": manifest_sha,
        "c1_manifest_path": str(C1_MANIFEST),
        "matching_variants": matches,
        "all_candidates_identical": len({v["sha256"] for v in cands.values()}) == 1,
        "candidates": cands,
    }


# ----------------------------------------------------------------------------
# Model-free stub and per-piece measurement
# ----------------------------------------------------------------------------
class PieceTimeCap(Exception):
    """Per-piece wall-time cap hit while the oracle was running."""


class UniformStubTeacher:
    """Callable teacher_next(history) for one target; uniform p = 1/V over the V
    ordinary tokens; records what the oracle enumerates."""

    def __init__(self, vocab: ByteVocab, target: bytes, *, expand_success: bool = False,
                 deadline: float | None = None):
        if not target:
            raise ValueError("empty target")
        self.vocab, self.target = vocab, target
        self.expand_success = expand_success
        self.deadline = deadline
        self.p = 1.0 / vocab.total
        self.sink_id = vocab.max_id + 1
        self.agg_id = vocab.max_id + 2
        self.queries = 0
        self.segs = 0
        self.exact = 0
        self.depth_counts: dict[int, int] = {}   # history length -> queries
        self.seg_by_len: dict[int, int] = {}     # tokens in the segmentation -> count
        self.root_success_tokens = 0
        self._off: dict[tuple[int, ...], int] = {}

    def __call__(self, history: tuple[int, ...]) -> list[TeacherBranch]:
        if self.deadline is not None and time.perf_counter() > self.deadline:
            raise PieceTimeCap()
        v, p = self.vocab, self.p
        off = self._off.pop(history) if history else 0
        rem = self.target[off:]
        d = len(history)
        self.queries += 1
        self.depth_counts[d] = self.depth_counts.get(d, 0) + 1
        branches: list[TeacherBranch] = []
        lo, hi = v.prefixed_range(rem)
        n_succ = v.cum[hi] - v.cum[lo]
        if d == 0:
            self.root_success_tokens = n_succ
        if n_succ:
            self.segs += n_succ
            self.exact += v.mult(rem)
            self.seg_by_len[d + 1] = self.seg_by_len.get(d + 1, 0) + n_succ
            if self.expand_success:
                for idx in range(lo, hi):
                    for tid in v.ids[idx]:
                        branches.append(TeacherBranch(tid, p, v.keys[idx]))
            else:
                branches.append(TeacherBranch(self.agg_id, n_succ * p, rem))
        k = n_succ
        for j in range(1, len(rem)):          # tokens that are strict prefixes of rem
            key = rem[:j]
            ids = v.key_to_ids.get(key)
            if ids:
                for tid in ids:
                    self._off[history + (tid,)] = off + j
                    branches.append(TeacherBranch(tid, p, key))
                    k += 1
        branches.append(TeacherBranch(self.sink_id, (v.total - k) / v.total, b"", terminal=True))
        return branches


@dataclass
class PieceStats:
    teacher: str
    ultra_id: int
    piece_hex: str
    piece_len: int
    lead_ws: int
    bucket: str
    segmentations: int
    exact_segmentations: int
    overshoot_segmentations: int
    queries: int
    depth: int
    max_frontier: int
    frontier_peak_depth: int
    root_success_tokens: int
    wall_us: float
    capped: int
    cap_reason: str
    unresolved_mass: float
    success_mass: float
    dp_segmentations: int = -1
    dp_exact_segmentations: int = -1
    dp_queries: int = -1
    dp_match: str = "na"      # "1" ok, "0" mismatch, "na" when capped
    mass_check: str = "na"    # "1" ok, "0" mismatch, "na" when time-capped
    frontier_profile: str = ""  # "d:count;..." histories per history length
    frontier_by_depth: dict = field(default_factory=dict)


def length_bucket(n: int) -> str:
    if n <= 1:
        return "1"
    if n <= 3:
        return "2-3"
    if n <= 7:
        return "4-7"
    if n <= 15:
        return "8-15"
    return "16+"


def dp_piece(vocab: ByteVocab, target: bytes, memo: dict[bytes, int]) -> dict:
    """Independent polynomial count (no oracle, no stub): E[i] = number of teacher
    segmentations of target[:i]; queries = sum_{i<L} E[i]; segmentations =
    sum_{i<L} E[i]*C(target[i:]); exact = E[L]."""
    n = len(target)
    e = [1]
    for i in range(1, n + 1):
        pre = target[:i]
        val = memo.get(pre)
        if val is None:
            val = 0
            for j in range(i):
                m = vocab.mult(target[j:i])
                if m:
                    val += m * e[j]
            memo[pre] = val
        e.append(val)
    segs = sum(e[i] * vocab.count_prefixed(target[i:]) for i in range(n))
    return {"queries": sum(e[:n]), "segmentations": segs, "exact": e[n], "e": e}


def measure_piece(vocab: ByteVocab, target: bytes, *, ultra_id: int = -1, query_cap: int = DEFAULT_QUERY_CAP,
                  time_cap_s: float | None = DEFAULT_TIME_CAP_S, hop_cap: int | None = None,
                  expand_success: bool = False, dp_memo: dict[bytes, int] | None = None) -> PieceStats:
    n = len(target)
    max_hops = n + 1 if hop_cap is None else hop_cap   # n+1 can never bind: a history has <= n-1 tokens
    t0 = time.perf_counter_ns()
    deadline = None if not time_cap_s else time.perf_counter() + time_cap_s
    stub = UniformStubTeacher(vocab, target, expand_success=expand_success, deadline=deadline)
    iv = None
    reasons: list[str] = []
    try:
        iv = complete_byte_prefix(target, stub, max_teacher_hops=max_hops, max_teacher_queries=query_cap)
    except PieceTimeCap:
        reasons.append("time")
    wall_us = (time.perf_counter_ns() - t0) / 1000.0
    if iv is not None:
        if iv.hit_query_budget:
            reasons.append("queries")
        if iv.reached_max_depth:
            reasons.append("depth")
    capped = 1 if reasons else 0
    mass_check = "na"
    if iv is not None:
        expect = math.fsum(c * stub.p ** m for m, c in stub.seg_by_len.items())
        ok = iv.teacher_queries == stub.queries and abs(iv.proven_success - expect) <= 1e-9 * max(expect, 1e-300)
        mass_check = "1" if ok else "0"
    dc = stub.depth_counts
    peak_depth = max(dc, key=lambda d: (dc[d], -d)) if dc else 0
    st = PieceStats(
        teacher=vocab.name, ultra_id=ultra_id, piece_hex=target.hex(), piece_len=n,
        lead_ws=1 if target[0] in ASCII_WS else 0, bucket=length_bucket(n),
        segmentations=stub.segs, exact_segmentations=stub.exact,
        overshoot_segmentations=stub.segs - stub.exact, queries=stub.queries,
        depth=max(stub.seg_by_len, default=0), max_frontier=max(dc.values(), default=0),
        frontier_peak_depth=peak_depth, root_success_tokens=stub.root_success_tokens,
        wall_us=wall_us, capped=capped, cap_reason="+".join(reasons),
        unresolved_mass=(iv.unresolved if iv is not None else float("nan")),
        success_mass=(iv.proven_success if iv is not None else float("nan")),
        mass_check=mass_check, frontier_by_depth=dict(dc),
        frontier_profile=";".join(f"{d}:{dc[d]}" for d in sorted(dc)))
    if dp_memo is not None:
        dp = dp_piece(vocab, target, dp_memo)
        st.dp_segmentations, st.dp_exact_segmentations, st.dp_queries = dp["segmentations"], dp["exact"], dp["queries"]
        if not capped:
            st.dp_match = "1" if (dp["segmentations"] == st.segmentations and dp["exact"] == st.exact_segmentations
                                  and dp["queries"] == st.queries) else "0"
    return st


CSV_COLUMNS = ["teacher", "ultra_id", "piece_hex", "piece_len", "lead_ws", "bucket", "segmentations",
               "exact_segmentations", "overshoot_segmentations", "queries", "depth", "max_frontier",
               "frontier_peak_depth", "root_success_tokens", "wall_us", "capped", "cap_reason",
               "unresolved_mass", "success_mass", "dp_segmentations", "dp_exact_segmentations", "dp_queries",
               "dp_match", "mass_check", "frontier_profile"]


# ----------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------
def nearest_rank(sorted_vals: Sequence[float], q: float):
    if not sorted_vals:
        return None
    k = max(1, math.ceil(q / 100.0 * len(sorted_vals)))
    return sorted_vals[min(k, len(sorted_vals)) - 1]


def dist(vals: Sequence[float]) -> dict:
    s = sorted(vals)
    if not s:
        return {"n": 0}
    return {"n": len(s), "mean": math.fsum(s) / len(s), "p50": nearest_rank(s, 50), "p95": nearest_rank(s, 95),
            "p99": nearest_rank(s, 99), "max": s[-1]}


METRICS = (("segmentations", "segmentations"), ("max_frontier", "max_frontier"), ("queries", "queries"),
           ("depth", "depth"), ("wall_us", "time_us_per_piece"))


def stratum_block(rows: Sequence[dict]) -> dict:
    out = {"n_pieces": len(rows), "n_capped": sum(r["capped"] for r in rows)}
    for col, label in METRICS:
        out[label] = dist([r[col] for r in rows])
    return out


def _strata(rows: Sequence[dict]) -> dict:
    return {
        "overall": stratum_block(rows),
        "by_length": {b: stratum_block([r for r in rows if r["bucket"] == b]) for b in LEN_BUCKETS},
        "by_leading_ws": {str(f): stratum_block([r for r in rows if r["lead_ws"] == f]) for f in (0, 1)},
    }


def summarize_teacher(rows: Sequence[dict], meta: dict) -> dict:
    out = {"index": meta.get("index", {}), "run": {k: v for k, v in meta.items() if k != "index"}}
    rows_u = [r for r in rows if not r["capped"]]
    out["overall"] = stratum_block(rows)
    out["overall"]["wall_seconds_sum_oracle_calls"] = math.fsum(r["wall_us"] for r in rows) / 1e6
    out["overall"]["note"] = "capped pieces contribute their PARTIAL (capped) counts here; see dp_exact and uncapped"
    out["overall"]["capped_pieces"] = [
        {"ultra_id": r["ultra_id"], "piece_hex": r["piece_hex"], "piece_len": r["piece_len"], "reason": r["cap_reason"],
         "unresolved_mass_uniform_stub": r["unresolved_mass"], "partial_queries": r["queries"],
         "partial_segmentations": r["segmentations"], "partial_max_frontier": r["max_frontier"],
         "partial_depth": r["depth"], "wall_us": r["wall_us"],
         "dp_exact_queries": r["dp_queries"], "dp_exact_segmentations": r["dp_segmentations"],
         "dp_exact_exact_segmentations": r["dp_exact_segmentations"]} for r in rows if r["capped"]][:200]
    out["by_length"] = _strata(rows)["by_length"]
    out["by_leading_ws"] = _strata(rows)["by_leading_ws"]
    out["by_length_x_leading_ws"] = {
        f"{b}|ws={f}": stratum_block([r for r in rows if r["bucket"] == b and r["lead_ws"] == f])
        for b in LEN_BUCKETS for f in (0, 1)}
    out["uncapped"] = _strata(rows_u)       # every piece whose oracle run finished; used for projections
    out["uncapped"]["overall"]["queries_sum"] = sum(r["queries"] for r in rows_u)
    out["uncapped"]["overall"]["extra_teacher_evals_sum"] = sum(r["queries"] - 1 for r in rows_u)
    out["uncapped"]["overall"]["segmentations_sum"] = sum(r["segmentations"] for r in rows_u)
    out["uncapped"]["overall"]["wall_seconds_sum"] = math.fsum(r["wall_us"] for r in rows_u) / 1e6
    out["dp_exact_all_pieces"] = {
        "label": "ANALYTIC exact (independent DP, equals the oracle count on every uncapped piece)",
        "queries": dist([r["dp_queries"] for r in rows]),
        "segmentations": dist([r["dp_segmentations"] for r in rows]),
        "queries_sum": sum(r["dp_queries"] for r in rows),
        "segmentations_sum": sum(r["dp_segmentations"] for r in rows),
    }
    checked = [r for r in rows if r["dp_match"] != "na"]
    out["cross_checks"] = {
        "dp_compared_pieces": len(checked),
        "dp_mismatches": sum(1 for r in checked if r["dp_match"] == "0"),
        "mass_check_mismatches": sum(1 for r in rows if r["mass_check"] == "0"),
        "capped_pieces_not_dp_compared": sum(1 for r in rows if r["capped"]),
    }
    top = sorted(rows, key=lambda r: (-r["dp_queries"], r["ultra_id"]))[:10]
    out["top10_by_dp_exact_queries"] = [
        {"ultra_id": r["ultra_id"], "piece_hex": r["piece_hex"], "piece_len": r["piece_len"],
         "dp_queries": r["dp_queries"], "dp_segmentations": r["dp_segmentations"], "capped": r["capped"],
         "measured_queries": r["queries"], "measured_max_frontier": r["max_frontier"],
         "measured_depth": r["depth"]} for r in top]
    return out


def _g(block: dict, metric: str, stat: str) -> float:
    return block.get(metric, {}).get(stat, 0.0) or 0.0


def project(summary_by_teacher: dict, union: dict) -> dict:
    """ANALYTIC projections from the HOST measurements above (uncapped pieces only;
    capped pieces are listed separately with their exact DP sizes)."""
    rates = (10, 100, 1000)  # assumed (NOT measured) batched single-token teacher evaluations / s
    proj: dict = {"label": "ANALYTIC (arithmetic on HOST tokenizer-only counts; rates are assumptions, not measurements)",
                  "c1_mismatch_24": {}, "full_16k_pass": {}}
    for t, s in summary_by_teacher.items():
        u = s["uncapped"]
        ws, nws = u["by_leading_ws"]["1"], u["by_leading_ws"]["0"]

        def mix(metric: str, stat: str) -> float:
            return 22 * _g(ws, metric, stat) + 2 * _g(nws, metric, stat)

        scen = {}
        for label, stat in (("mean", "mean"), ("p95", "p95"), ("p99", "p99"), ("max", "max")):
            q = mix("queries", stat)
            scen[label] = {"queries": q, "extra_teacher_evals": max(q - 24, 0),
                           "stub_enumeration_cpu_seconds": mix("time_us_per_piece", stat) / 1e6,
                           "segmentations": mix("segmentations", stat), "max_frontier_single_piece":
                               max(_g(ws, "max_frontier", stat), _g(nws, "max_frontier", stat))}
        proj["c1_mismatch_24"][t] = {
            "basis": ("the 24 mismatch piece IDs are NOT listed in the SCO-413 report or the C1 MANIFEST.json and "
                      "recovering them needs C1 text/gold-ID rows (not read), so this is a stratum projection: "
                      "22 pieces drawn from the leading-ASCII-whitespace stratum and 2 from the other, all at the "
                      "same statistic (mean / p95 / p99 / max of finished pieces)"),
            "scenarios": scen,
            "extra_teacher_evals_24x_by_length_stratum_mean": {
                b: max(24 * (_g(u["by_length"][b], "queries", "mean") - 1), 0)
                for b in LEN_BUCKETS if u["by_length"][b]["n_pieces"]},
            "teacher_eval_seconds_mean_scenario_at_assumed_evals_per_s": {
                str(r): scen["mean"]["extra_teacher_evals"] / r for r in rates},
            "capped_tail_pieces_excluded": [
                {"ultra_id": c["ultra_id"], "piece_len": c["piece_len"], "dp_exact_queries": c["dp_exact_queries"]}
                for c in s["overall"]["capped_pieces"]],
        }
        uo = u["overall"]
        un = union[t]
        proj["full_16k_pass"][t] = {
            "basis": "per scored context position over all ordinary Ultra pieces; 'extra' evals exclude each "
                     "query's root (the position's own teacher distribution already exists)",
            "independent_per_piece_extra_teacher_evals_finished_pieces": uo["extra_teacher_evals_sum"],
            "independent_per_piece_dp_exact_queries_all_pieces": s["dp_exact_all_pieces"]["queries_sum"],
            "capped_pieces_dp_exact_queries": [c["dp_exact_queries"] for c in s["overall"]["capped_pieces"]],
            "shared_union_histories_all_pieces": un["union_histories"],
            "shared_union_extra_evals_by_max_piece_len": {
                k: v - 1 for k, v in un["by_max_piece_len"].items()},
            "stub_enumeration_cpu_seconds_finished_pieces": uo["wall_seconds_sum"],
            "shared_union_extra_evals_pieces_le_16_bytes_x_c1_positions":
                (un["by_max_piece_len"].get("16", 1) - 1) * C1_QUALIFIED_POSITIONS,
            "teacher_eval_seconds_per_position_pieces_le_16_bytes_at_assumed_evals_per_s": {
                str(r): (un["by_max_piece_len"].get("16", 1) - 1) / r for r in rates},
        }
    return proj


def recommend(summary_by_teacher: dict, proj: dict) -> dict:
    enum_ok = all(s["uncapped"]["overall"]["time_us_per_piece"].get("max", 0) < 1e6
                  for s in summary_by_teacher.values())
    p95 = max(p["scenarios"]["p95"]["extra_teacher_evals"] for p in proj["c1_mismatch_24"].values())
    mean = max(p["scenarios"]["mean"]["extra_teacher_evals"] for p in proj["c1_mismatch_24"].values())
    u16 = max(p["shared_union_extra_evals_by_max_piece_len"].get("16", 0) for p in proj["full_16k_pass"].values())
    uall = max(p["shared_union_histories_all_pieces"] for p in proj["full_16k_pass"].values())
    return {
        "kind": "recommendation only; no accelerator work launched",
        "path_enumeration_cpu_sufficient": bool(enum_ok),
        "c1_mismatch_24_cpu_sufficient": bool(enum_ok),
        "c1_mismatch_24_extra_teacher_evals_mean_scenario_max_over_teachers": mean,
        "c1_mismatch_24_extra_teacher_evals_p95_scenario_max_over_teachers": p95,
        "full_16k_shared_extra_teacher_evals_per_position_pieces_le_16_bytes_max_over_teachers": u16,
        "full_16k_shared_union_histories_all_pieces_max_over_teachers": uall,
        "text": ("Oracle path enumeration is cheap CPU work (see time_us_per_piece). The open cost is extra "
                 "single-token teacher evaluations (counts above), which the existing teacher scorer must run; that "
                 "is a teacher-evaluation batching/KV question, not an oracle-enumeration one. State growth is "
                 "heavily tailed (repeated-character pieces explode), so an exact full-16K pass needs explicit "
                 "state/branch caps with reported residual mass."),
    }


# ----------------------------------------------------------------------------
# Union of histories over all pieces (full 16K pass, evaluations shared across pieces)
# ----------------------------------------------------------------------------
UNION_LEN_CAPS = (4, 8, 12, 16, 20, 24)


def union_histories(vocab: ByteVocab, pieces: Sequence[tuple[int, bytes]], memo: dict[bytes, int]) -> dict:
    """Distinct teacher histories (token sequences spelling a strict prefix of some piece) needed to
    evaluate ALL pieces at one context position when the evaluations are shared across pieces.
    Requires dp_piece to have filled memo for every prefix.  Reported for all pieces and for pieces
    of at most K bytes (by_max_piece_len), because repeated-character pieces dominate the total."""
    longest = max((len(b) for _, b in pieces), default=0)
    caps = sorted({k for k in UNION_LEN_CAPS if k < longest} | {longest})

    def union_for(max_len: int) -> tuple[int, int]:
        prefixes: set[bytes] = {b""}
        for _, b in pieces:
            if len(b) <= max_len:
                for i in range(1, len(b)):
                    prefixes.add(b[:i])
        return sum(1 if not p else memo[p] for p in prefixes), len(prefixes)

    total, nprefix = union_for(longest)
    all_bytes = all(bytes([i]) in vocab.key_to_ids for i in range(256))
    return {"union_histories": total, "distinct_strict_prefixes": nprefix,
            "by_max_piece_len": {str(k): union_for(k)[0] for k in caps},
            "longest_piece_bytes": longest,
            "union_max_history_tokens": (longest - 1) if all_bytes else None,
            "all_256_single_byte_tokens": all_bytes}


# ----------------------------------------------------------------------------
# Teacher run (one process per teacher)
# ----------------------------------------------------------------------------
def run_teacher(task: dict) -> dict:
    name = task["teacher"]
    t_load = time.perf_counter()
    vocab = load_byte_vocab(TEACHERS[name] if "tokenizer" not in task else task["tokenizer"], name)
    pieces = ultra_pieces(task["ultra_path"])
    if task.get("limit"):
        pieces = pieces[: task["limit"]]
    load_s = time.perf_counter() - t_load
    memo: dict[bytes, int] = {}
    rows: list[dict] = []
    t_run = time.perf_counter()
    for uid, b in pieces:
        st = measure_piece(vocab, b, ultra_id=uid, query_cap=task["query_cap"], time_cap_s=task["time_cap_s"],
                           dp_memo=memo)
        rows.append({k: getattr(st, k) for k in CSV_COLUMNS})
    run_s = time.perf_counter() - t_run
    uni = union_histories(vocab, pieces, memo)
    # in-run equivalence check: aggregate-success folding vs one branch per token
    rng = random.Random(634)
    pool = [(uid, b) for uid, b in pieces
            if sum(dp_piece(vocab, b, memo)["e"][i] * vocab.count_prefixed(b[i:]) for i in range(len(b))) <= 20000]
    sample = rng.sample(pool, min(task.get("verify_sample", 200), len(pool)))
    bad = 0
    for uid, b in sample:
        a = measure_piece(vocab, b, ultra_id=uid, query_cap=task["query_cap"], time_cap_s=None)
        e = measure_piece(vocab, b, ultra_id=uid, query_cap=task["query_cap"], time_cap_s=None, expand_success=True)
        if (a.segmentations, a.exact_segmentations, a.queries, a.depth, a.max_frontier) != \
                (e.segmentations, e.exact_segmentations, e.queries, e.depth, e.max_frontier) \
                or abs(a.success_mass - e.success_mass) > 1e-9 * max(e.success_mass, 1e-300):
            bad += 1
    meta = {"index": vocab.info, "ultra_pieces": len(pieces), "query_cap": task["query_cap"],
            "time_cap_s": task["time_cap_s"], "hop_cap": "none (L+1, cannot bind)",
            "tokenizer_load_seconds": load_s, "run_seconds_total": run_s,
            "expand_vs_aggregate_verified_pieces": len(sample), "expand_vs_aggregate_mismatches": bad,
            "stub": "uniform p=1/V over ordinary tokens; specials + byte-inconsistent tokens folded into one terminal sink",
            "success_folding": "aggregate branch per node (expand_success verified on sample)"}
    return {"teacher": name, "rows": rows, "meta": meta, "union": uni}


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    with open(path, "x", newline="", encoding="utf-8") as fh:   # "x": never overwrite
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(CSV_COLUMNS)
        for r in rows:
            w.writerow([repr(r[c]) if isinstance(r[c], float) else r[c] for c in CSV_COLUMNS])


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True, help="NEW directory; refuses to reuse an existing one")
    ap.add_argument("--teachers", default="lfm,nemotron,qwen")
    ap.add_argument("--query-cap", type=int, default=DEFAULT_QUERY_CAP)
    ap.add_argument("--time-cap-s", type=float, default=DEFAULT_TIME_CAP_S)
    ap.add_argument("--limit", type=int, default=0, help="first N ordinary Ultra pieces only (smoke runs)")
    ap.add_argument("--verify-sample", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--write-manifest", nargs="*", metavar="EXTRA_FILE",
                    help="instead of measuring: write SHA256_MANIFEST.json for OUT_DIR files plus EXTRA_FILEs")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)

    if args.write_manifest is not None:
        files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "SHA256_MANIFEST.json")
        extra = [Path(p) for p in args.write_manifest]
        man = {"schema": SCHEMA + "-sha256-manifest", "evidence": EVIDENCE,
               "private_files": {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in files},
               "repo_and_other_files": {str(p): {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in extra}}
        with open(out / "SHA256_MANIFEST.json", "x", encoding="utf-8") as fh:
            json.dump(man, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print(f"wrote {out/'SHA256_MANIFEST.json'}")
        return 0

    out.mkdir(parents=True, exist_ok=False)
    ultra = identify_ultra()
    names = [t for t in args.teachers.split(",") if t]
    tasks = [{"teacher": t, "ultra_path": ultra["chosen_path"], "query_cap": args.query_cap,
              "time_cap_s": args.time_cap_s, "limit": args.limit, "verify_sample": args.verify_sample}
             for t in names]
    t0 = time.perf_counter()
    if args.jobs > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks))) as ex:
            results = list(ex.map(run_teacher, tasks))
    else:
        results = [run_teacher(t) for t in tasks]
    wall = time.perf_counter() - t0

    all_rows = [r for res in results for r in res["rows"]]
    csv_path = out / "sco413_oracle_state_growth_v1.csv"
    write_csv(csv_path, all_rows)
    by_teacher = {res["teacher"]: summarize_teacher(res["rows"], res["meta"]) for res in results}
    union = {res["teacher"]: res["union"] for res in results}
    proj = project(by_teacher, union)
    rec = recommend(by_teacher, proj)
    summary = {
        "schema": SCHEMA, "evidence_class": "HOST tokenizer-only (counts/timings); projections ANALYTIC",
        "constraints": "no model weights, no C1 text, no logits, CPU only, no GPU/network/paid API",
        "ultra16k": {**{k: v for k, v in ultra.items() if k != "candidates"}, "candidate_sha256": {
            c: v["sha256"] for c, v in ultra["candidates"].items()},
            "ordinary_pieces": results[0]["meta"]["ultra_pieces"] if results else 0,
            "excluded": "added special tokens (IDs 0 EOS, 1 PAD)"},
        "oracle": {"module": "sco301_multitoken_completion_oracle_v1.complete_byte_prefix (imported, unmodified)",
                   "source_sha256": sha256_file(oracle.__file__)},
        "script_sha256": sha256_file(__file__),
        "host": {"loadavg_end": os.getloadavg(), "wall_seconds_total": wall, "cpu_count": os.cpu_count(),
                 "platform": sys.platform, "python": sys.version.split()[0],
                 "note": "other agents share this host; wall times carry contention noise"},
        "limit_pieces": args.limit or None,
        "teachers": by_teacher, "union_over_all_pieces": union,
        "projection": proj, "recommendation": rec,
    }
    sp = out / "sco413_oracle_state_growth_summary_v1.json"
    with open(sp, "x", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True, default=repr, allow_nan=True)
        fh.write("\n")
    print(json.dumps({"csv": str(csv_path), "summary": str(sp), "wall_seconds": round(wall, 1),
                      "capped": {t: s["overall"]["n_capped"] for t, s in by_teacher.items()},
                      "dp_mismatches": {t: s["cross_checks"]["dp_mismatches"] for t, s in by_teacher.items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
