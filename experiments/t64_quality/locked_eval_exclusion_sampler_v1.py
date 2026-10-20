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
                            expected_compiled_manifest: str,
                            expected_tokenizer_sha256: str | None = None) -> dict[str, dict[str, set[str]]]:
    if (not audit_file.is_file() or audit_file.is_symlink() or
            sha(audit_file) != expected_sha):
        raise RuntimeError("Exact-subsequence audit SHA mismatch")
    data = json.loads(audit_file.read_text(encoding="utf-8"))
    if (data.get("schema") != "t64-compiled-english-facts-eval-exact-subsequence-audit-v1" or
            data.get("corpus_manifest_sha256") != expected_compiled_manifest or
            data.get("tokenizer_sha256") != (expected_tokenizer_sha256 or TOKENIZER_SHA) or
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
    if not wanted:
        return set(), set()
    prefix = str(span_path)
    if prefix.endswith(".jsonl"):
        prefix = prefix[:-6]
    starts_path = Path(prefix + ".start.npy")
    lengths_path = Path(prefix + ".length.npy")
    hashes_path = Path(prefix + ".sha256.bin")
    binary_present = (starts_path.exists() or starts_path.is_symlink() or
                      lengths_path.exists() or lengths_path.is_symlink())
    if binary_present and hashes_path.is_file() and not hashes_path.is_symlink():
        import numpy as np
        try:
            starts = np.load(starts_path, mmap_mode="r", allow_pickle=False)
            lengths = np.load(lengths_path, mmap_mode="r", allow_pickle=False)
        except Exception as exc:
            raise RuntimeError("Could not load binary document-span index") from exc
        if (starts.ndim != 1 or lengths.ndim != 1 or starts.shape != lengths.shape or
                starts.dtype != np.dtype(np.int64) or lengths.dtype != np.dtype(np.int64) or
                hashes_path.stat().st_size != len(starts) * 32):
            raise RuntimeError("Binary document-span index geometry is invalid")
        hashes = np.memmap(hashes_path, dtype="V32", mode="r", shape=(len(starts),))
        wanted_raw = np.asarray([bytes.fromhex(h) for h in sorted(wanted)], dtype="V32")
        found, bounds = set(), set()
        chunk_docs = 262144
        for first in range(0, len(starts), chunk_docs):
            end = min(len(starts), first + chunk_docs)
            block = hashes[first:end]
            matches = np.flatnonzero(np.isin(block, wanted_raw))
            for offset in matches:
                digest = bytes(block[int(offset)]).hex()
                if digest in found:
                    raise RuntimeError("Repeated banned document SHA in source index")
                found.add(digest)
                row = first + int(offset)
                lo, length = int(starts[row]), int(lengths[row])
                if lo < 0 or length <= 0:
                    raise RuntimeError("Invalid banned document range")
                bounds.add((lo, lo + length))
        if found != wanted:
            raise RuntimeError("Banned SHA not found in the pinned compiled family/split")
        return found, bounds
    if not span_path.is_file() or span_path.is_symlink():
        raise RuntimeError("Missing trusted document-span index")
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
        if family in getattr(sampler, "view_indices", {}):
            view_index = sampler.docs[family]
            receipt_path = sampler.view_indices[family].with_name(
                sampler.view_indices[family].name[:-len("_doc_ordinals.npy")] + "_receipt.json")
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            metadata_prefix = family if (froot / f"{family}.bin").is_file() else f"{split}_{family}"
            metadata_path = froot / f"{metadata_prefix}.doc_spans.metadata.npy"
            metadata = np.load(metadata_path, mmap_mode="r", allow_pickle=False)
            root_manifest_path = froot / "build_manifest.json"
            manifest = json.loads(root_manifest_path.read_text(encoding="utf-8"))
            locked = manifest.get("locked_eval", {})
            manifest_sha = sha(root_manifest_path)
            if receipt.get("root_manifest_sha256") != manifest_sha:
                raise RuntimeError("View receipt refers to a different root manifest")
            locked_count = locked.get("split_hit_counts", {}).get(split)
            if (locked.get("schema") != "t64-locked-eval-scan-v1" or
                    isinstance(locked_count, bool) or not isinstance(locked_count, int) or locked_count < 0 or
                    receipt.get("locked_eval_hit_count") != locked_count):
                raise RuntimeError("View holdout-bit count disagrees with its root manifest")
            hits_path = froot / locked.get("hits_file", "")
            hits = json.loads(hits_path.read_text(encoding="utf-8"))
            hit_ordinals = np.asarray(hits.get("doc_ordinals", []), dtype=np.int64)
            hit_flags = np.asarray(metadata["holdout_flag"][hit_ordinals], dtype=np.uint8)
            hit_in_split = ((hit_flags & np.uint8(1)) != 0) if split == "val" else ((hit_flags & np.uint8(1)) == 0)
            split_hit_ordinals = hit_ordinals[hit_in_split]
            sha_path = froot / f"{metadata_prefix}.doc_spans.sha256.bin"
            if sha_path.is_file() and not sha_path.is_symlink():
                if sha_path.stat().st_size != len(metadata) * 32:
                    raise RuntimeError("Locked-eval document SHA sidecar geometry is invalid")
                sha_rows = np.memmap(sha_path, dtype="V32", mode="r", shape=(len(metadata),))
                split_sha = {bytes(sha_rows[int(row)]).hex() for row in split_hit_ordinals}
                all_sha = {bytes(sha_rows[int(row)]).hex() for row in hit_ordinals}
                exclusion_sha = hashlib.sha256("\n".join(sorted(all_sha)).encode("utf-8")).hexdigest()
                # When trainer.py supplies a G1 general view, it explicitly clears
                # the V2 general SHA set: those SHAs name different documents.
                # The trainer verifies the G1 fixture SHA and this root's own
                # manifest bit/exclusion set certifies the G1 view instead.
                if (wanted and split_sha != wanted) or exclusion_sha != locked.get("exclusion_set_sha256"):
                    raise RuntimeError("G2 locked-eval hits disagree with the pinned SHA exclusions")
            ordinals = view_index.ordinals
            for first in range(0, len(ordinals), 262144):
                rows = np.asarray(ordinals[first:first + 262144], dtype=np.int64)
                if np.any(np.asarray(metadata["holdout_flag"][rows], dtype=np.uint8) & np.uint8(0b10)):
                    raise RuntimeError("View includes a mandatory locked-eval exclusion")
            stats[family] = {
                "documents_excluded": locked_count,
                "eligible_start_positions_removed": 0,
                "remaining_documents": sampler.trainable_docs[family],
                "remaining_eligible_starts": sampler.total_starts[family],
                "exclusion_source": "mandatory holdout_flag bit1 in binary view",
            }
            continue
        found, banned_ranges = exclusion_ranges(
            froot / f"{split}_{family}.doc_spans.jsonl", wanted)
        old = sampler.docs[family]
        if getattr(sampler, "binary_index", {}).get(family, False):
            starts, lengths = old.starts, old.lengths
            cumulative = sampler.cumulative_starts[family]
            rows = []
            for lo, hi in banned_ranges:
                row = int(np.searchsorted(starts, lo, side="left"))
                if (row >= len(starts) or int(starts[row]) != lo or
                        int(lengths[row]) != hi - lo):
                    raise RuntimeError("Banned range disagrees with binary span index")
                rows.append(row)
            if len(rows) != len(set(rows)):
                raise RuntimeError("Repeated banned document range in source index")
            removed_starts = 0
            removed_before = []
            removed_prefix = []
            excluded_eligible_docs = 0
            for row in sorted(rows):
                before = int(cumulative[row - 1]) if row else 0
                after = int(cumulative[row])
                count = after - before
                if count < 0:
                    raise RuntimeError("Binary cumulative span index is not monotonic")
                if count:
                    removed_before.append(before - removed_starts)
                    removed_starts += count
                    removed_prefix.append(removed_starts)
                    excluded_eligible_docs += 1
            if found and removed_starts <= 0:
                raise RuntimeError("Banned documents did not remove any sample positions")
            sampler.excluded_start_offsets[family] = (
                np.asarray(removed_before, dtype=np.int64),
                np.asarray(removed_prefix, dtype=np.int64))
            sampler.total_starts[family] -= removed_starts
            stats[family] = {
                "documents_excluded": len(found),
                "eligible_start_positions_removed": int(removed_starts),
                "remaining_documents": sampler.trainable_docs[family] - excluded_eligible_docs,
                "remaining_eligible_starts": sampler.total_starts[family],
            }
            continue
        allowed = [span for span in old if span not in banned_ranges]
        if not allowed:
            raise RuntimeError("Exclusions eliminated all eligible examples")
        removed_starts = sampler.total_starts[family] - sum(hi - lo - 1 for lo,hi in allowed)
        if found and removed_starts <= 0:
            raise RuntimeError("Banned documents did not remove any sample positions")
        sampler.docs[family] = allowed
        if hasattr(sampler, "trainable_docs"):
            sampler.trainable_docs[family] = len(allowed)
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
                                left_ctx_len: int = 2,
                                view_indices: dict[str, Path] | None = None):
    """Build the existing document-aware sampler, then enforce pinned skips.

    Extra family roots can lack a family entry in the V2 audit. Use an empty
    exclusion set only for those absent families; preserve every audit group
    that is present, including groups for families with separate roots."""
    from experiments.t64_quality.document_masked_sampler_v2 import DocumentMaskedSamplerV2
    sampler = DocumentMaskedSamplerV2(
        root, split, seq_len, mix,
        eos_token_id=eos_token_id, vocab_size=vocab_size, seed=seed,
        **({"family_roots": family_roots} if family_roots else {}),
        **({"left_ctx_len": left_ctx_len} if left_ctx_len != 2 else {}),
        **({"view_indices": view_indices} if view_indices else {}))  # kwarg only when used: stays compatible with already-loaded older sampler modules
    audit_groups = exclusions.get(split, {})
    missing = {fam for fam in sampler.names if fam not in audit_groups and fam not in (family_roots or {})}
    if missing:
        raise RuntimeError("Pinned locked-eval audit lacks enabled family groups: " + ", ".join(sorted(missing)))
    groups = {fam: set(audit_groups.get(fam, set())) for fam in sampler.names}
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
