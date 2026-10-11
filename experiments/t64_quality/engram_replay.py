#!/usr/bin/env python3
"""Reproduce Engram locality/collision tradeoffs on real T64 token-ID traces.

Runs entirely on host CPU with sparse sectors. Cold SD latency assumptions
are explicit scenarios, never measurements; values are untrained placeholders.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from experiments.t64_quality.engram_store import (
    SECTOR_BYTES, SectorTable, ngram_slot, unpack_record,
)
from experiments.t64_quality.engram_bloom import GramBloom, build_bloom
from experiments.t64_quality.hybrid_rdram_ledger_256 import (
    PHYSICAL_PI_FRONTIER_BYTES_PER_SECOND, candidates, ledger,
)

TOKENIZER_SHA256 = "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"


def sample_token_windows(
    path: Path, *, windows: int, tokens_per_window: int,
) -> tuple[list[tuple[int, ...]], dict]:
    """Read at most windows * tokens_per_window uint16s from disjoint spans.

    Keeps original local ngram correlation; do not bridge window boundaries.
    Does not load whole training arrays or touch files in write mode.
    """
    if windows < 1 or tokens_per_window < 3:
        raise ValueError("invalid sampling parameters")
    if not path.is_file() or path.stat().st_size % 2:
        raise ValueError("missing or malformed uint16 corpus")
    data = np.memmap(path, dtype="<u2", mode="r")
    total = len(data)
    if total < windows * tokens_per_window:
        raise ValueError("not enough tokens for disjoint windows")
    starts = [((total - tokens_per_window) * i) // (windows - 1)
              if windows > 1 else (total - tokens_per_window) // 2
              for i in range(windows)]
    if len(set(starts)) < len(starts) or any(starts[i+1] < starts[i] + tokens_per_window
                                            for i in range(len(starts)-1)):
        raise ValueError("sample windows overlap")
    captured = [tuple(map(int, data[pos:pos + tokens_per_window]))
                for pos in starts]
    if any(max(sample) >= 8192 for sample in captured):
        raise ValueError("sample contains token outside T64CS vocabulary")
    digest = hashlib.sha256()
    for sample in captured:
        digest.update(np.asarray(sample, dtype="<u2").tobytes())
    return captured, {
        "source_tokens": total,
        "sample_windows": windows,
        "sample_tokens": windows * tokens_per_window,
        "sample_token_sha256": digest.hexdigest(),
    }


def iter_grams(windows: Iterable[tuple[int, ...]]):
    """At each generated-token step, fetch bigram and trigram (no EOS crossing)."""
    for seq in windows:
        if len(seq) < 3:
            continue
        for i in range(2, len(seq)):
            yield ((seq[i-1], seq[i]), (seq[i-2], seq[i-1], seq[i]))


class SectorLRU:
    def __init__(self, capacity: int, loader):
        if capacity < 0:
            raise ValueError("negative cache")
        self.capacity = capacity
        self.loader = loader
        self.entries: OrderedDict[tuple[int, int], bytes] = OrderedDict()

    def fetch(self, head: int, slot: int) -> tuple[bytes, bool]:
        key = (head, slot)
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key], True
        raw = self.loader(head, slot)
        if self.capacity:
            self.entries[key] = raw
            if len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
        return raw, False


def percentile(samples: list[int], pct: int) -> int:
    if not samples:
        raise ValueError("empty samples")
    ordered = sorted(samples)
    return ordered[(len(ordered) * pct + 99) // 100 - 1]


def replay(table: SectorTable, windows: list[tuple[int, ...]],
           *, cache_sectors: int, second_pass: bool = False,
           presence: GramBloom | None = None) -> dict:
    lru = SectorLRU(cache_sectors, table.read_sector)
    requests = 0
    matches = 0
    cache_hits = 0
    sector_reads = 0
    false_matches = 0
    collision_hidden = 0
    presence_rejects = 0
    unnecessary_positive_reads = 0
    misses_per_token: list[int] = []
    passes = 2 if second_pass else 1
    for _ in range(passes):
        for grams in iter_grams(windows):
            read_count = 0
            for gram in grams:
                h = len(gram)
                slot = ngram_slot(gram, table.slots_per_head)
                oracle = (h, tuple(gram)) in table.exact_keys
                # Fail-closed: a false negative is a correctness violation.
                if presence is not None and not presence.might_contain(gram):
                    if oracle:
                        raise AssertionError("Engram presence filter false negative")
                    presence_rejects += 1
                    requests += 1
                    continue
                if presence is not None and not oracle:
                    unnecessary_positive_reads += 1
                raw, hit = lru.fetch(h, slot)
                valid, _ = unpack_record(raw, h, gram)
                if valid and not oracle:
                    false_matches += 1
                if oracle and not valid:
                    collision_hidden += 1
                matches += int(valid)
                requests += 1
                cache_hits += int(hit)
                if not hit:
                    sector_reads += 1
                    read_count += 1
            misses_per_token.append(read_count)
    if not requests:
        raise ValueError("insufficient trace")
    generated = len(misses_per_token)
    return {
        "cache_sectors": cache_sectors,
        "nominal_cache_payload_bytes": cache_sectors * SECTOR_BYTES,
        "passes": passes,
        "token_steps": generated,
        "lookup_requests": requests,
        "engram_matches": matches,
        "engram_match_fraction": matches / requests,
        "cache_hits": cache_hits,
        "cache_hit_fraction": cache_hits / requests,
        "sd_sector_reads_proxy": sector_reads,
        "sd_payload_bytes_proxy": sector_reads * SECTOR_BYTES,
        "sd_payload_bytes_per_token": sector_reads * SECTOR_BYTES / generated,
        "mean_reads_per_token": sector_reads / generated,
        "p50_reads_per_token": percentile(misses_per_token, 50),
        "p95_reads_per_token": percentile(misses_per_token, 95),
        "p99_reads_per_token": percentile(misses_per_token, 99),
        "max_reads_per_token": max(misses_per_token),
        "false_matches": false_matches,
        "hidden_or_corrupt_known_matches": collision_hidden,
        "prefilter_bytes_resident": presence.nbytes if presence is not None else 0,
        "prefilter_skipped_sd_requests": presence_rejects,
        "prefilter_positive_but_absent": unnecessary_positive_reads,
        "unmeasured_serial_sd_stall_scenarios_ms": {
            str(ms): {
                "mean_ms": (sector_reads / generated) * ms,
                "p99_ms": percentile(misses_per_token, 99) * ms,
            } for ms in (0.25, 1.0, 5.0, 20.0)
        },
    }


def replay_one_read_policy(table: SectorTable, windows: list[tuple[int, ...]],
                           *, presence: GramBloom, cache_sectors: int,
                           prefer_trigram: bool) -> dict:
    """Prototype capped policy: at most ONE uncached sector load per token.

    Cached rows are free in logical SD-transaction count, not in CPU/PI cost.
    This *can drop retrievable records*, so compare served matches to an
    unrestricted two-head oracle before ever promoting the policy.
    """
    cache = SectorLRU(cache_sectors, table.read_sector)
    reads: list[int] = []
    possible_matches = 0
    served_matches = 0
    throttled = 0
    false_positives = 0
    for pair in iter_grams(windows):
        used = 0
        # Prioritize specificity versus frequency; compare both directions.
        ordered = (pair[1], pair[0]) if prefer_trigram else pair
        for gram in ordered:
            head = len(gram)
            possible = (head, tuple(gram)) in table.exact_keys
            possible_matches += int(possible)
            if not presence.might_contain(gram):
                if possible:
                    raise AssertionError("Bloom false negative in capped policy")
                continue
            slot = ngram_slot(gram, table.slots_per_head)
            cached = (head, slot) in cache.entries
            if not cached and used == 1:
                throttled += int(possible)
                continue
            raw, hit = cache.fetch(head, slot)
            if not hit:
                used += 1
            match, _ = unpack_record(raw, head, gram)
            if match and not possible:
                raise AssertionError("unexpected fingerprint match")
            if not match and not possible:
                false_positives += 1
            served_matches += int(match)
        reads.append(used)
    if not reads:
        raise ValueError("empty token replay")
    return {
        "policy": "prefer_trigram" if prefer_trigram else "prefer_bigram",
        "cache_sectors": cache_sectors,
        "bloom_bytes": presence.nbytes,
        "token_steps": len(reads),
        "possible_matched_records": possible_matches,
        "served_matched_records": served_matches,
        "matched_record_retention_fraction": (
            served_matches / possible_matches if possible_matches else 1.0),
        "known_matches_deferred_by_budget": throttled,
        "read_sector_proxy": sum(reads),
        "mean_reads_per_token": sum(reads) / len(reads),
        "p99_reads_per_token": percentile(reads, 99),
        "false_positive_empty_fetches": false_positives,
    }


def build_table(training: dict[str, list[tuple[int, ...]]], slots_per_head: int) -> SectorTable:
    table = SectorTable(slots_per_head)
    for label in sorted(training):
        for grams in iter_grams(training[label]):
            for gram in grams:
                table.insert(gram)
    return table


def evaluate(training: dict, validation: dict, *,
             slots_per_head: int, cache_sizes=(0, 16, 64, 256)) -> dict:
    table = build_table(training, slots_per_head)
    results = {}
    bloom = {str(k): build_bloom(table, k * 1024)
             for k in (32, 64, 128)}
    for label, windows in validation.items():
        rows = {}
        for cache in cache_sizes:
            rows[str(cache)] = replay(table, windows, cache_sectors=cache)
        # Warm replay deliberately reports second pass separately; distinct
        # from fitting entries to the held-out validation distribution.
        rows["warm_second_pass_64"] = replay(
            table, windows, cache_sectors=64, second_pass=True,
        )
        for kib, idx in bloom.items():
            rows[f"prefilter_{kib}KiB_cache64"] = replay(
                table, windows, cache_sectors=64, presence=idx,
            )
            rows[f"prefilter_{kib}KiB_cache256"] = replay(
                table, windows, cache_sectors=256, presence=idx,
            )
        for prefer_trigram in (False, True):
            suffix = "trigram" if prefer_trigram else "bigram"
            rows[f"one_read_prefer_{suffix}"] = replay_one_read_policy(
                table, windows, presence=bloom["128"], cache_sectors=256,
                prefer_trigram=prefer_trigram,
            )
        results[label] = rows
    f = ledger(candidates()["shared_2kv_top2"])
    pi_ms = 1000 * f["pi_stream_bytes_per_token_estimated"] / PHYSICAL_PI_FRONTIER_BYTES_PER_SECOND
    return {
        "classification": "HOST_TOKEN_TRACE_REPLAY_NO_PHYSICAL_SD_OR_MODEL_QUALITY",
        "source_kind": "read_only_true_t64cs_token_id_memmaps",
        "tokenizer_sha256": TOKENIZER_SHA256,
        "slots_per_head": slots_per_head,
        "logical_store_bytes": (1 + 2 * slots_per_head) * SECTOR_BYTES,
        "record_data_are_untrained_deterministic_test_bytes": True,
        "build": vars(table.stats),
        "distinct_filled_slots": len(table.rows),
        "presence_index_design": "resident_5_hash_Bloom_full_fingerprint_keys_not_slot_ids",
        "results": results,
        "pi_only_floor_ms_per_token_shared_top2": pi_ms,
        "per_token_slack_after_pi_only_ms": {
            str(rate): 1000 / rate - pi_ms for rate in (1.0, 1.5, 2.0)
        },
        "limitations": [
            "Cache sector fetches are logical, not physical SD commands or measured latencies",
            "No Engram quality or factual QA gain measured: vectors are dummy bytes",
            "Cache hits count empty-sector and collided-record fetches too",
            "A 64-bit digest is a probabilistic collision guard, not full exact-key equality",
            "Cached sectors omit LRU metadata and allocator alignment",
            "Bloom CPU hash/probe cost is not benchmarked on the N64",
            "Training and validation are different memmaps but dedup/near-overlap not audited",
            "PI-only latency floor excludes RSP, CPU, SD arbitration and prefetched overlap",
            "No FlashAttention or actual hybrid N64 runtime was changed",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--slots-per-head", type=int, default=524287)
    p.add_argument("--train-windows", type=int, default=32)
    p.add_argument("--val-windows", type=int, default=8)
    p.add_argument("--tokens-per-window", type=int, default=1024)
    a = p.parse_args()
    training, validation = {}, {}
    provenance = {}
    for source in ("fineweb", "tinystories", "instruct"):
        train, provenance_train = sample_token_windows(
            a.data_dir / f"train_{source}.bin",
            windows=a.train_windows, tokens_per_window=a.tokens_per_window)
        val, provenance_val = sample_token_windows(
            a.data_dir / f"val_{source}.bin",
            windows=a.val_windows, tokens_per_window=a.tokens_per_window)
        training[source], validation[source] = train, val
        provenance[source] = {"train": provenance_train, "validation": provenance_val}
    tok = a.data_dir / "tokenizer" / "tokenizer.json"
    actual = hashlib.sha256(tok.read_bytes()).hexdigest()
    if actual != TOKENIZER_SHA256:
        raise ValueError("T64CS tokenizer SHA256 mismatch: cannot compare corpora")
    result = evaluate(training, validation, slots_per_head=a.slots_per_head)
    result["trace_provenance"] = provenance
    if a.output.exists():
        raise FileExistsError(f"will not overwrite prior evidence: {a.output}")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "output": str(a.output),
        "build": result["build"],
        "source_summary": {
            source: {
                size: {key: round(rows[size][key], 4) for key in (
                    "engram_match_fraction", "cache_hit_fraction",
                    "mean_reads_per_token", "p99_reads_per_token")}
                for size in ("0", "64", "256")
            } for source, rows in result["results"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
