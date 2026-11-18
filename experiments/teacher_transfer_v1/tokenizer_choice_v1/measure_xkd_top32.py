#!/usr/bin/env python3
"""Measure span_rows vs. top-k byte-prefix marginalization on cached Nemotron rows.

Run with the agent-runtime CPython (which provides `tokenizers`):
  /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 measure_xkd_top32.py

This is a CPU-only measurement. It streams input JSONL, uses the 4K/6K/8K
tokenizer JSON files from SMALL_VOCAB_V1, leaves production span_rows unchanged,
and reports top-32 truncation through unconditional retained mass.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import re
from statistics import fmean
import sys

from tokenizers import Tokenizer
from xkd_mapping import prefix_marginalize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PRIVATE = Path("/Volumes/NVM/Tensor64-Private/working")
DEFAULT_INPUT = PRIVATE / "nemo-teacher-gen/items.jsonl"
TEACHER_JSON = PRIVATE / "teacher_instruction_transfer_20261101/nemotron-post/tokenizer.json"
STUDENT_JSON = {
    "4K": Path("/Volumes/NVM/AI_Agent_Runtime/tmp/t913l2/small_vocab_v1/mix-4096.json"),
    "6K": Path("/Volumes/NVM/AI_Agent_Runtime/tmp/t913l2/small_vocab_v1/mix-6144.json"),
    "8K": Path("/Volumes/NVM/AI_Agent_Runtime/tmp/t913l2/tokt/mix-8192.json"),
}
CLOSURE_JSON = {
    f"{teacher}-{size}": PRIVATE / "tokenizer_choice_v4" / f"{teacher}-{size}" / "tokenizer.json"
    for teacher in ("Nemotron3.5", "Qwen3.6", "Ling3.0", "Mellum2")
    for size in (4096, 8192)
}
STUDENT_EOS = 1  # SMALL_VOCAB_V1 ABI: <|t64_eos|>
EOT = {"<|im_end|>", "</s>", "<|endoftext|>"}
MARK = re.compile(rb"\*\*|__|(?m:^[ \t]*#{1,6}[ \t]+)")
MIN_MASS = 0.5
KEEP = 24  # production build_records.py --keep default


def byte_decoder() -> dict[str, int]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


DEC = byte_decoder()


def teacher_table(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    by_id = [None] * (max(vocab.values()) + 1)
    for token, idx in vocab.items():
        by_id[idx] = token
    special = {}
    for item in data.get("added_tokens", []):
        idx, token = item["id"], item["content"]
        if idx >= len(by_id):
            by_id.extend([None] * (idx + 1 - len(by_id)))
        by_id[idx] = token
        if item.get("special") or (token.startswith("<") and token.endswith(">")):
            special[idx] = token

    def token_bytes(idx):
        token = special.get(idx, by_id[idx] if 0 <= idx < len(by_id) else None)
        if token is None:
            return None, None
        if token in EOT:
            return b"", token
        if token.startswith("<") and token.endswith(">"):
            return None, token
        try:
            return bytes(DEC[ch] for ch in token), None
        except KeyError:
            return None, None

    return token_bytes


def byte_offsets(text: str):
    out = [0]
    for char in text:
        out.append(out[-1] + len(char.encode("utf-8")))
    return out


def student_spans(tok: Tokenizer, text: str):
    enc = tok.encode(text, add_special_tokens=False)
    char_to_byte = byte_offsets(text)
    spans = []
    for idx, (start, end) in zip(enc.ids, enc.offsets):
        if end <= start:
            continue
        spans.append((char_to_byte[start], char_to_byte[end], idx))
    if spans and spans[-1][1] != len(text.encode("utf-8")):
        raise ValueError("student byte spans do not reach answer end")
    return spans


def clean_map(raw: bytes):
    """Match build_records.clean_map(raw, markdown=True) byte-for-byte."""
    keep = bytearray(b"\1" * len(raw))
    for match in MARK.finditer(raw):
        keep[match.start():match.end()] = b"\0" * (match.end() - match.start())
    idx = [i for i, value in enumerate(keep) if value]
    while idx and raw[idx[0]] in b" \t\r\n":
        keep[idx.pop(0)] = 0
    while idx and raw[idx[-1]] in b" \t\r\n":
        keep[idx.pop()] = 0
    mapping, kept, out = [-1] * (len(raw) + 1), [0] * (len(raw) + 1), bytearray()
    for i, value in enumerate(keep):
        kept[i] = len(out)
        if value:
            mapping[i] = len(out)
            out.append(raw[i])
    mapping[len(raw)] = kept[len(raw)] = len(out)
    return bytes(out), mapping, kept


def encoded_paths(tok: Tokenizer, token_bytes, teacher_size: int):
    cache = [None] * teacher_size

    def path(tid, allow_eot):
        value = cache[tid]
        if value is None:
            raw, special = token_bytes(tid)
            if special in EOT:
                value = (STUDENT_EOS,)  # cached independent of allow_eot; gated at return
            elif raw is None or MARK.search(raw) or b"*" in raw or b"#" in raw:
                value = ()
            else:
                try:
                    value = tuple(tok.encode(raw.decode("utf-8"), add_special_tokens=False).ids)
                except UnicodeDecodeError:
                    value = ()
            cache[tid] = value
        if value == (STUDENT_EOS,) and not allow_eot:
            return ()
        return value

    return path


def entropy(values):
    total = math.fsum(values)
    if total <= 0:
        return 0.0
    return -math.fsum((v / total) * math.log(v / total) for v in values if v > 0)


def targets(candidate_paths, probabilities, observed, offset):
    result = prefix_marginalize(candidate_paths, probabilities, observed, offset)
    entries = [(sid, prob * result.transferred_mass)
               for sid, prob in zip(result.ids, result.probs)]
    return entries, result.transferred_mass


def target_summary(entries):
    """Apply production --keep, reporting stored probability mass and entropy."""
    masses = [mass for _, mass in sorted(entries, key=lambda item: (-item[1], item[0]))[:KEEP]]
    return math.fsum(masses), entropy(masses)


def mass_partition(retained, routed, listed):
    """Partition one teacher row's unconditional mass, not a student KL target."""
    if not (0 <= retained <= routed + 1e-10 and routed <= listed + 1e-10
            and 0 < listed <= 1 + 1e-6):
        raise ValueError("inconsistent cached probability mass")
    return (retained, max(0.0, routed - retained), max(0.0, listed - routed),
            max(0.0, 1 - listed))


PARTS = ("retained", "routed_pruned_by_keep", "listed_unrouted", "omitted_top32")


def rounded_mass_sensitivity(probs, tail):
    """Test a legacy four-decimal logp/five-decimal tail rounding model.

    A common scale selects one total from the intersection of two mass
    intervals. It preserves relative listed weights; it cannot recover the
    original per-candidate probabilities or distribution of the tail.
    """
    total = math.fsum(probs)
    if not (math.isfinite(total) and total > 0 and
            math.isfinite(tail) and 0 <= tail < 1):
        raise ValueError("invalid legacy mass input")
    # exp(rounded_logp - 0.00005) <= source probability <=
    # exp(rounded_logp + 0.00005). Tail is rounded independently.
    lo = max(total * math.exp(-0.00005), 1 - tail - 0.000005, 0.0)
    hi = min(total * math.exp(0.00005), 1 - tail + 0.000005, 1.0)
    if lo > hi + 1e-12:
        raise ValueError("legacy logp and tail rounding envelopes do not intersect")
    selected = min(hi, max(lo, 1 - tail))
    return [p * (selected / total) for p in probs]


def paired_partition(baseline, prefix):
    """Keep the slot denominator explicit, including coverage added or lost."""
    if set(baseline) - {"boundary"} or set(prefix) - {"boundary", "interior"}:
        raise ValueError("unexpected position kind")
    base = baseline.get("boundary", {})
    boundary = prefix.get("boundary", {})
    interior = prefix.get("interior", {})
    if interior.keys() & (base.keys() | boundary.keys()):
        raise ValueError("conflicting teacher rows for an interior student slot")
    shared = base.keys() & boundary.keys()
    return {
        "shared_baseline": [base[i] for i in sorted(shared)],
        "shared_prefix": [boundary[i] for i in sorted(shared)],
        "baseline_only": [base[i] for i in sorted(base.keys() - shared)],
        "prefix_only_boundary": [boundary[i] for i in sorted(boundary.keys() - shared)],
        "prefix_only_interior": list(interior.values()),
    }


def put_mass(by_kind, kind, slot, mass):
    group = by_kind.setdefault(kind, {})
    if slot in group:
        raise ValueError("duplicate target for one student slot")
    group[slot] = mass


def record_targets(row, tok, token_bytes, path, *, partitions=None, rounding_sensitivity=False):
    teacher_spans, raw_parts, pos = [], [], 0
    eos_at_end = False
    for tid in row["ids"]:
        token, special = token_bytes(tid)
        if special in EOT:
            if tid != row["ids"][-1] or eos_at_end:
                raise ValueError("EOT is not the unique final teacher token")
            eos_at_end = True
            teacher_spans.append((pos, pos, tid, True))
            continue
        if token is None:
            raise ValueError("unmapped special/invalid teacher token")
        teacher_spans.append((pos, pos + len(token), tid, False))
        raw_parts.append(token)
        pos += len(token)
    if not eos_at_end:
        raise ValueError("teacher IDs lack final EOT")
    raw = b"".join(raw_parts)
    if raw.decode("utf-8") != row["answer"]:
        raise ValueError("teacher IDs do not reconstruct answer exactly")
    clean, mapping, clean_kept = clean_map(raw)
    text = clean.decode("utf-8")
    student = student_spans(tok, text)

    all_row_ids, all_row_lp = row["top"]
    if len(all_row_ids) != len(row["ids"]) or len(all_row_lp) != len(row["ids"]):
        raise ValueError("top-k rows do not align with teacher token IDs")
    if rounding_sensitivity and len(row["tail"]) != len(teacher_spans):
        raise ValueError("tail rows do not align with teacher token IDs")
    by_start = {start: i for i, (start, _, _) in enumerate(student)}
    baseline, prefix = [], []
    # Student token slots plus one EOS slot.
    denominator = len(student) + 1
    total_topmass = 0.0
    for j, (start, end, actual_tid, is_eos) in enumerate(teacher_spans):
        ids, lps = all_row_ids[j], all_row_lp[j]
        probs = [math.exp(float(lp)) for lp in lps]
        if rounding_sensitivity:
            probs = rounded_mass_sensitivity(probs, float(row["tail"][j]))
        topmass = math.fsum(probs)
        if partitions is not None:
            if len(ids) != len(probs) or len(ids) != 32 or len(set(ids)) != 32:
                raise ValueError("partition requires 32 distinct cached candidates")
            mass_partition(0.0, 0.0, topmass)
        total_topmass += topmass
        allow_eot = is_eos
        cpaths = [path(int(tid), allow_eot) for tid in ids]
        clean_start = mapping[start] if start <= len(raw) else -1
        clean_next = clean_kept[end] if end <= len(raw) else -1
        if is_eos:
            base_offsets = []
        else:
            actual_path = path(int(actual_tid), False)
            inside = [(i, sid) for i, (a, b, sid) in enumerate(student)
                      if clean_start <= a < clean_next and b <= clean_next]
            base_offsets = []
            observed = tuple(sid for _, sid in inside)
            contiguous = all(student[x][1] == student[x + 1][0]
                             for x in range(inside[0][0], inside[-1][0])) if inside else False
            actual_clean_bytes = clean[clean_start:clean_next] if clean_start >= 0 and clean_next >= clean_start else b""
            actual_clean_path = tuple(tok.encode(actual_clean_bytes.decode("utf-8"), add_special_tokens=False).ids) if actual_clean_bytes else ()
            if (inside and actual_path and observed == actual_clean_path and contiguous
                    and student[inside[0][0]][0] == clean_start
                    and student[inside[-1][0]][1] == clean_next):
                for k, (student_i, _) in enumerate(inside):
                    base_offsets.append((student_i, (observed, k)))

        # span_rows: only at the teacher boundary, and only when the complete
        # student token lies inside the teacher token.
        if is_eos:
            offsets = [(len(student), (STUDENT_EOS,), 0)]
        else:
            i = by_start.get(clean_start) if clean_start >= 0 else None
            offsets = [(i, (student[i][2],), 0)] if i is not None and student[i][1] <= clean_next else []
            if offsets and (clean_next < 0 or clean_next < student[i][1]):
                offsets = []
        for slot, observed, offset in offsets:
            mapped, compatible_mass = targets(cpaths, probs, observed, offset)
            if mapped and compatible_mass >= MIN_MASS * topmass:
                retained, ent = target_summary(mapped)
                baseline.append((slot, ent, retained, topmass))
                if partitions is not None:
                    put_mass(partitions[0], "boundary", slot,
                             mass_partition(retained, compatible_mass, topmass))

        # Prefix marginal: each student token wholly inside the observed
        # teacher-token bytes receives a conditional top-k continuation target.
        prefix_offsets = ([(len(student), (STUDENT_EOS,), 0)] if is_eos else
                          [(slot, observed, offset) for slot, (observed, offset) in base_offsets])
        for slot, observed, offset in prefix_offsets:
            mapped, compatible_mass = targets(cpaths, probs, observed, offset)
            if mapped and compatible_mass >= MIN_MASS * topmass:
                retained, ent = target_summary(mapped)
                prefix.append((slot, ent, retained, topmass))
                if partitions is not None:
                    kind = "interior" if offset else "boundary"
                    put_mass(partitions[1], kind, slot,
                             mass_partition(retained, compatible_mass, topmass))
    return denominator, baseline, prefix, total_topmass / max(1, len(teacher_spans))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--teacher-tokenizer", type=Path, default=TEACHER_JSON)
    ap.add_argument("--limit", type=int, default=0, help="first N valid records; 0 means all")
    ap.add_argument("--include-closures", action="store_true",
                    help="also measure the 4K/8K per-teacher closure tokenizers")
    ap.add_argument("--mass-partition", action="store_true",
                    help="audit unconditional mass on paired/added student slots; CPU only")
    ap.add_argument("--rounded-mass-sensitivity", action="store_true",
                    help="use the legacy rounding envelope and recorded tail (audit only)")
    ap.add_argument("--scan-limit", type=int, default=0,
                    help="stop after this many input lines, including rejects; 0 means unlimited")
    a = ap.parse_args()
    if a.rounded_mass_sensitivity and not a.mass_partition:
        ap.error("--rounded-mass-sensitivity requires --mass-partition")
    if a.scan_limit < 0:
        ap.error("--scan-limit cannot be negative")
    token_bytes = teacher_table(a.teacher_tokenizer)
    teacher_json = json.loads(a.teacher_tokenizer.read_text(encoding="utf-8"))
    teacher_size = max(teacher_json["model"]["vocab"].values()) + 1
    students = dict(STUDENT_JSON)
    if a.include_closures:
        students.update(CLOSURE_JSON)
    summaries = {}
    tokenizers = {}
    routes = {}
    stats_by_label = {}
    for label, path in students.items():
        tok = Tokenizer.from_file(str(path))
        expected_vocab = int(label.rsplit("-", 1)[-1]) if label.endswith(("-4096", "-8192")) else {"4K": 4096, "6K": 6144, "8K": 8192}[label]
        if tok.get_vocab_size() != expected_vocab:
            raise ValueError(f"unexpected {label} tokenizer vocab")
        tokenizers[label] = tok
        routes[label] = encoded_paths(tok, token_bytes, teacher_size)
        stats_by_label[label] = {"records": 0, "skipped": 0, "student_slots": 0,
                                 "baseline": [], "prefix": [], "top32_mass": [],
                                 "mass_partition": {}}
    scanned = hashlib.sha256()
    rejected = Counter()
    with a.input.open(encoding="utf-8", newline="") as stream:
        for line in islice(stream, a.scan_limit or None):
            if a.mass_partition:
                scanned.update(line.encode("utf-8"))
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                partition_args = {label: ({}, {}) if a.mass_partition else None for label in students}
                row_results = {label: record_targets(row, tokenizers[label], token_bytes, routes[label],
                                                     partitions=partition_args[label],
                                                     rounding_sensitivity=a.rounded_mass_sensitivity)
                               for label in students}
                paired = ({label: paired_partition(*group) for label, group in partition_args.items()}
                          if a.mass_partition else {})
            except (json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError, OverflowError) as e:
                if a.mass_partition:
                    reason = str(e)
                    if reason not in {
                        "EOT is not the unique final teacher token", "unmapped special/invalid teacher token",
                        "teacher IDs lack final EOT", "teacher IDs do not reconstruct answer exactly",
                        "top-k rows do not align with teacher token IDs",
                        "partition requires 32 distinct cached candidates", "inconsistent cached probability mass",
                        "conflicting teacher rows for an interior student slot",
                        "duplicate target for one student slot",
                        "invalid legacy mass input", "tail rows do not align with teacher token IDs",
                        "legacy logp and tail rounding envelopes do not intersect",
                    }:
                        reason = type(e).__name__
                    rejected[reason] += 1
                for stats in stats_by_label.values():
                    stats["skipped"] += 1
                continue
            for label, (denom, base, pref, topmass) in row_results.items():
                stats = stats_by_label[label]
                stats["records"] += 1
                stats["student_slots"] += denom
                stats["baseline"].extend(base)
                stats["prefix"].extend(pref)
                stats["top32_mass"].append(topmass)
                if a.mass_partition:
                    for name, entries in paired[label].items():
                        total = stats["mass_partition"].setdefault(name, [0, *[0.0] * len(PARTS)])
                        total[0] += len(entries)
                        for j, column in enumerate(zip(*entries), 1):
                            total[j] += math.fsum(column)
            if a.limit and stats_by_label[next(iter(students))]["records"] >= a.limit:
                break
    for label, path in students.items():
        tok, stats = tokenizers[label], stats_by_label[label]
        summaries[label] = {
            "tokenizer": str(path), "vocab": tok.get_vocab_size(),
            "records": stats["records"], "skipped": stats["skipped"],
            "student_slots": stats["student_slots"],
            "baseline_soft_share": len(stats["baseline"]) / max(1, stats["student_slots"]),
            "prefix_soft_share": len(stats["prefix"]) / max(1, stats["student_slots"]),
            "baseline_entropy_nats": fmean(x[1] for x in stats["baseline"]) if stats["baseline"] else None,
            "prefix_entropy_nats": fmean(x[1] for x in stats["prefix"]) if stats["prefix"] else None,
            "baseline_teacher_mass_transferred": fmean(x[2] for x in stats["baseline"]) if stats["baseline"] else None,
            "prefix_teacher_mass_transferred": fmean(x[2] for x in stats["prefix"]) if stats["prefix"] else None,
            "mean_top32_teacher_mass": fmean(stats["top32_mass"]) if stats["top32_mass"] else None,
        }
        if a.mass_partition:
            summaries[label]["unconditional_mass_by_slot_group"] = {
                name: {"slots": values[0], "mean": (
                    {part: values[j] / values[0] for j, part in enumerate(PARTS, 1)}
                    if values[0] else None)}
                for name, values in stats["mass_partition"].items()
            }
    digest = hashlib.sha256(a.input.read_bytes()).hexdigest() if a.input.stat().st_size < 1_000_000_000 else "large-file-hash-checked-separately"
    result = {"input": str(a.input), "input_bytes": a.input.stat().st_size,
              "input_sha256": digest, "teacher": "Nemotron",
              "measurement_limit": a.limit or "all-valid", "results": summaries}
    if a.mass_partition:
        result["mass_partition_provenance"] = {
            "input_scanned_prefix_sha256": scanned.hexdigest(),
            "teacher_tokenizer_sha256": hashlib.sha256(a.teacher_tokenizer.read_bytes()).hexdigest(),
            "student_tokenizer_sha256": {
                name: hashlib.sha256(file.read_bytes()).hexdigest() for name, file in students.items()
            },
            "rejected_records_by_reason": dict(rejected),
            "scan_limit": a.scan_limit or None,
            "mass_mode": ("legacy_rounding_sensitivity" if a.rounded_mass_sensitivity
                          else "strict_legacy_values"),
            "scope": "unconditional teacher route mass; not student REST or a trained quality result",
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
