#!/usr/bin/env python3
"""SHA-verified, document-level locked-test exclusions over immutable data.

Use a virtual filtered view instead of allocating 4 GB of copied pretraining
binary per arm. Every document whose compiled uint16 stream contains a frozen
test prompt must be ineligible for both training and heldout sampling.

The parent binary stays unchanged, so this is safe ONLY when the explicit
wrapper and its receipt SHA are mandatory. This module itself does not train.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

FIXTURE_SHA = "d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5"
TOKENIZER_SHA = "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"
PAIRS = {("train", "general"), ("train", "reasoning"),
         ("val", "general"), ("val", "reasoning")}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pinned_exclusion_groups(audit_file: Path, expected_sha: str,
                            expected_compiled_manifest: str) -> dict[str, dict[str, set[str]]]:
    if (not audit_file.is_file() or audit_file.is_symlink() or
            sha(audit_file) != expected_sha):
        raise RuntimeError("Exact-subsequence audit SHA mismatch")
    data = json.loads(audit_file.read_text(encoding="utf-8"))
    if (data.get("schema") != "t64-compiled-english-facts-eval-exact-subsequence-audit-v1" or
            data.get("corpus_manifest_sha256") != expected_compiled_manifest or
            data.get("tokenizer_sha256") != TOKENIZER_SHA or
            data.get("eval_fixture_sha256") != FIXTURE_SHA or
            data.get("prompt_count") != 48 or
            data.get("unique_encoded_variants") != 288 or
            data.get("full_semantic_or_paraphrase_disjointness_proven") is not False):
        raise RuntimeError("Audit does not match locked corpus/test protocol")
    scan = {(x["split"], x["family"]): x for x in data["scan_targets"]}
    if set(scan) != PAIRS or any(x["patterns_checked"] != 288 for x in scan.values()):
        raise RuntimeError("Both train/validation and both families must be fully screened")
    if sum(x["exact_hit_count"] for x in scan.values()) != data.get("total_exact_hits"):
        raise RuntimeError("Audit hit count inconsistent with independent scan")
    if data.get("total_exact_hits") != len(data.get("exact_hits", [])):
        raise RuntimeError("Audit hit rows incomplete")
    groups = {"train": {"general": set(), "reasoning": set()},
              "val": {"general": set(), "reasoning": set()}}
    counts = defaultdict(int)
    for hit in data["exact_hits"]:
        key = (hit["split"], hit["family"])
        if key not in PAIRS or hit["eval_id"] not in {
            f"EF128-{i:03d}" for i in range(1, 49)
        }:
            raise RuntimeError("Unexpected locked prompt/source family")
        if len(hit["doc_sha256"]) != 64:
            raise RuntimeError("Invalid document SHA")
        groups[hit["split"]][hit["family"]].add(hit["doc_sha256"])
        counts[key] += 1
    if any(counts[key] != scan[key]["exact_hit_count"] for key in PAIRS):
        raise RuntimeError("Audit family/split counters contradict the source hits")
    return groups


def exclusion_ranges(span_path: Path, wanted: set[str]):
    """Read a document-span index and find exact whole-doc exclusion ranges."""
    if not span_path.is_file() or span_path.is_symlink():
        raise RuntimeError("Missing trusted document-span index")
    if not wanted:
        return set(), set()
    found, bounds = set(), set()
    with span_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["sha256"] not in wanted:
                continue
            if row["sha256"] in found:
                raise RuntimeError("Repeated banned document SHA in source index")
            lo, hi = int(row["start"]), int(row["end"])
            if lo < 0 or hi <= lo:
                raise RuntimeError("Invalid banned document range")
            found.add(row["sha256"])
            bounds.add((lo, hi))
    if found != wanted:
        raise RuntimeError("Banned SHA not found in the pinned compiled family/split")
    return found, bounds


def filter_live_sampler(sampler, root: Path, split: str,
                        banned_by_family: dict[str, set[str]]) -> dict:
    """Mutates ONLY the newly constructed sampling view, never raw data/masks."""
    import numpy as np
    if split not in ("train", "val"):
        raise ValueError("Unknown sampler split")
    if set(banned_by_family) != set(sampler.names):
        raise RuntimeError("Exclusion certificate must cover all enabled families")
    stats = {}
    for family in sampler.names:
        wanted = set(banned_by_family[family])
        froot = getattr(sampler, "family_roots", {}).get(family, root)
        found, banned_ranges = exclusion_ranges(
            froot / f"{split}_{family}.doc_spans.jsonl", wanted)
        old = sampler.docs[family]
        allowed = [span for span in old if span not in banned_ranges]
        if not allowed:
            raise RuntimeError("Exclusions eliminated all eligible examples")
        removed_starts = sampler.total_starts[family] - sum(hi - lo - 1 for lo,hi in allowed)
        if found and removed_starts <= 0:
            raise RuntimeError("Banned documents did not remove any sample positions")
        sampler.docs[family] = allowed
        lengths = np.asarray([hi - lo - 1 for lo,hi in allowed], dtype=np.int64)
        sampler.cumulative_starts[family] = np.cumsum(lengths, dtype=np.int64)
        sampler.total_starts[family] = int(sampler.cumulative_starts[family][-1])
        stats[family] = {
            "documents_excluded": len(found),
            "eligible_start_positions_removed": int(removed_starts),
            "remaining_documents": len(allowed),
            "remaining_eligible_starts": sampler.total_starts[family],
        }
    return stats


def build_eval_disjoint_sampler(root: Path, split: str, seq_len: int,
                                mix: dict[str,float], eos_token_id: int,
                                vocab_size: int, seed: int,
                                exclusions: dict[str, dict[str, set[str]]],
                                family_roots: dict[str, Path] | None = None,
                                left_ctx_len: int = 2):
    """Build the existing document-aware sampler, then enforce pinned skips.

    Families in `family_roots` (separate extra corpora, e.g. knowledge_v1) are screened against the locked
    prompts at build time and carry no pinned exclusion list; the main-root families stay fail-closed."""
    from experiments.t64_quality.document_masked_sampler_v2 import DocumentMaskedSamplerV2
    sampler = DocumentMaskedSamplerV2(
        root, split, seq_len, mix,
        eos_token_id=eos_token_id, vocab_size=vocab_size, seed=seed,
        **({"family_roots": family_roots} if family_roots else {}),
        **({"left_ctx_len": left_ctx_len} if left_ctx_len != 2 else {}))  # kwarg only when used: stays compatible with already-loaded older sampler modules
    groups = {fam: (set() if fam in (family_roots or {}) else exclusions[split][fam]) for fam in sampler.names}
    stats = filter_live_sampler(sampler, root, split, groups)
    return sampler, stats


def merge_policy_exclusions(exclusions: dict, list_path: Path, expected_sha: str,
                            expected_corpus_manifest: str) -> dict:
    """Union a SHA-pinned whole-document POLICY exclusion list (no code / math / non-English; see
    build_refined_v3_policy_view_v1.py) into the locked-eval exclusion groups. Fail-closed on any mismatch.
    Only `general` train/val lists are accepted; the reasoning (FineMath) family is removed through the mix."""
    if not list_path.is_file() or list_path.is_symlink() or sha(list_path) != expected_sha:
        raise RuntimeError("Policy exclusion list SHA mismatch")
    data = json.loads(list_path.read_text(encoding="utf-8"))
    if (data.get("schema") != "t64-policy-exclusion-list-v1" or
            data.get("corpus_manifest_sha256") != expected_corpus_manifest or
            set(data.get("train", {})) != {"general"} or set(data.get("val", {})) != {"general"}):
        raise RuntimeError("Policy exclusion list does not match the pinned corpus/protocol")
    merged = {split: {fam: set(s) for fam, s in fams.items()} for split, fams in exclusions.items()}
    for split in ("train", "val"):
        add = data[split]["general"]
        if len(add) != len(set(add)) or any(len(h) != 64 for h in add):
            raise RuntimeError("Invalid policy exclusion SHAs")
        merged[split]["general"] |= set(add)
    return merged
