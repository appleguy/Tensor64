#!/usr/bin/env python3
"""Join token provenance with global filtering and decontamination results."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

TOKENIZER_ID = "27ac228a"
TARGETS = {"6_5b": 6_500_000_000, "13b": 13_000_000_000}


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def decontam_results(directory: Path, materialized_path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    materialized = read_json(materialized_path)
    receipts = materialized.get("receipts")
    if not isinstance(receipts, list):
        raise ValueError("materialized summary lacks receipts")
    expected = {item["input"] for item in receipts if item.get("rows", 0) > 0}
    summaries = sorted(directory.glob("*.summary.json"))
    observed: set[str] = set()
    hits: dict[str, dict[str, Any]] = {}
    scanned = dropped = invalid = 0
    for path in summaries:
        result = read_json(path)
        input_path = result.get("input")
        if not isinstance(input_path, str) or input_path in observed:
            raise ValueError(f"missing or duplicate decontam input in {path}")
        observed.add(input_path)
        lines = result.get("lines")
        kept = result.get("rows_kept")
        overlaps = result.get("rows_dropped_overlap")
        bad = sum(result.get(key, 0) for key in ("malformed_dropped", "blank_lines_skipped", "no_text_dropped"))
        if not all(isinstance(n, int) for n in (lines, kept, overlaps, bad)):
            raise ValueError(f"invalid decontam counters in {path}")
        if lines != kept + overlaps or bad:
            raise ValueError(f"decontam failed closed with unscannable rows: {path}")
        scanned += lines
        dropped += overlaps
        invalid += bad
        drops_path = directory / result["drops_file"]
        unresolved: dict[int, dict[str, Any]] = {}
        with drops_path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                hit = json.loads(line)
                if hit.get("reason") != "eval_13gram_exact":
                    raise ValueError(f"unexpected decontam drop at {drops_path}:{line_no}")
                doc_id = hit.get("id")
                if isinstance(doc_id, str) and doc_id:
                    if doc_id in hits:
                        raise ValueError(f"duplicate decontam hit for {doc_id}")
                    hits[doc_id] = {key: value for key, value in hit.items() if key != "id"}
                    continue
                row_number = hit.get("line")
                if not isinstance(row_number, int) or row_number < 1 or row_number in unresolved:
                    raise ValueError(f"decontam hit lacks id and valid line number: {drops_path}:{line_no}")
                unresolved[row_number] = hit
        if unresolved:
            with Path(input_path).open("rb") as source_stream:
                for row_number, source_line in enumerate(source_stream, 1):
                    hit = unresolved.pop(row_number, None)
                    if hit is None:
                        continue
                    source_row = json.loads(source_line)
                    doc_id = source_row.get("doc_id") or source_row.get("id")
                    if not isinstance(doc_id, str) or not doc_id:
                        raise ValueError(f"cannot resolve decontam line id: {input_path}:{row_number}")
                    if doc_id in hits:
                        raise ValueError(f"duplicate decontam hit for {doc_id}")
                    hits[doc_id] = {key: value for key, value in hit.items() if key != "id"}
                    hits[doc_id]["id_from_input_line"] = row_number
                    if not unresolved:
                        break
            if unresolved:
                raise ValueError(f"decontam hit line exceeds input: {input_path}:{min(unresolved)}")
    if not summaries or observed != expected:
        raise ValueError(f"decontam input mismatch: expected={len(expected)} scanned={len(observed)}")
    if dropped != len(hits) or invalid:
        raise ValueError(f"decontam hit count mismatch: summaries={dropped} hits={len(hits)}")
    if scanned != materialized.get("fit_rows"):
        raise ValueError(f"decontam scanned {scanned}, materializer selected {materialized.get('fit_rows')}")
    return hits, scanned


def parse_reasons(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    if not isinstance(value, str):
        raise ValueError(f"invalid drop_reason type: {type(value).__name__}")
    return [item for item in value.split("+") if item]


def near_source_pairs(manifests: list[Path], near_path: Path,
                      losers: dict[str, collections.Counter[str]]) -> dict[str, int]:
    if not losers:
        return {}
    winners: dict[str, str] = {}
    with near_path.open(encoding="utf-8") as near_stream:
        for manifest_path in manifests:
            with manifest_path.open(encoding="utf-8") as manifest_stream:
                for line_no, line in enumerate(manifest_stream, 1):
                    row = json.loads(line)
                    near_line = near_stream.readline()
                    if not near_line:
                        raise ValueError(f"near result ended before {manifest_path}:{line_no}")
                    near = json.loads(near_line)
                    if near.get("doc_id") != row.get("doc_id"):
                        raise ValueError(f"near result order/id mismatch at {manifest_path}:{line_no}")
                    cluster = near.get("dedup_cluster")
                    if cluster in losers and near.get("keep") is True and cluster == "n" + row["doc_id"][:12]:
                        if cluster in winners:
                            raise ValueError(f"multiple near winners for {cluster}")
                        winners[cluster] = row["source"]
        if near_stream.readline():
            raise ValueError("near result contains rows beyond manifest list")
    pairs: collections.Counter[str] = collections.Counter()
    for cluster, source_counts in losers.items():
        winner = winners.get(cluster)
        if winner is None:
            raise ValueError(f"near cluster has no winning document: {cluster}")
        for source, count in source_counts.items():
            pairs[f"{source} -> {winner}"] += count
    return dict(sorted(pairs.items()))


def build(manifest_list: Path, status_path: Path, fit_root: Path, decontam_dir: Path,
          materialized_path: Path, output_path: Path, summary_path: Path,
          near_path: Path | None = None, exact_pairs_path: Path | None = None,
          tokenizer_id: str = TOKENIZER_ID, retro_sources: set[str] | None = None) -> dict[str, Any]:
    manifests = [Path(line).resolve() for line in manifest_list.read_text(encoding="utf-8").splitlines() if line]
    fit_root = fit_root.resolve()
    if not manifests:
        raise ValueError("manifest list is empty")
    if output_path.exists() or output_path.with_suffix(output_path.suffix + ".tmp").exists():
        raise FileExistsError(f"refusing to overwrite manifest or partial output: {output_path}")
    if summary_path.exists():
        raise FileExistsError(f"refusing to overwrite summary: {summary_path}")
    hits, scanned = decontam_results(decontam_dir, materialized_path)
    pending_hits = set(hits)
    source_stats: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    near_losers: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    quality_rules: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    input_rows = status_rows = fit_final_rows = 0
    input_tokens = final_tokens = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    digest = hashlib.sha256()
    try:
        with status_path.open(encoding="utf-8") as status_stream, tmp_path.open("x", encoding="utf-8") as out:
            near_stream = near_path.open(encoding="utf-8") if near_path else None
            try:
                for manifest_path in manifests:
                    fit = manifest_path.is_relative_to(fit_root)
                    with manifest_path.open(encoding="utf-8") as manifest_stream:
                        for line_no, line in enumerate(manifest_stream, 1):
                            if not line.strip():
                                raise ValueError(f"blank manifest row: {manifest_path}:{line_no}")
                            row = json.loads(line)
                            status_line = status_stream.readline()
                            if not status_line:
                                raise ValueError(f"status ended before {manifest_path}:{line_no}")
                            status = json.loads(status_line)
                            status_rows += 1
                            doc_id = row.get("doc_id")
                            source = row.get("source")
                            if not isinstance(doc_id, str) or not isinstance(source, str):
                                raise ValueError(f"manifest identity missing: {manifest_path}:{line_no}")
                            if "text" in row:
                                raise ValueError(f"text leaked into provenance manifest: {manifest_path}:{line_no}")
                            if status.get("doc_id") != doc_id:
                                raise ValueError(f"status order/id mismatch: {manifest_path}:{line_no}")
                            near = None
                            if near_stream:
                                near_line = near_stream.readline()
                                if not near_line:
                                    raise ValueError(f"near result ended before {manifest_path}:{line_no}")
                                near = json.loads(near_line)
                                if near.get("doc_id") != doc_id:
                                    raise ValueError(f"near order/id mismatch: {manifest_path}:{line_no}")
                                if near.get("drop_reason") == "near_dup":
                                    near_losers[near["dedup_cluster"]][source] += 1
                            token_counts = row.get("tok_counts", {})
                            tokens = token_counts.get(tokenizer_id) if isinstance(token_counts, dict) else None
                            if tokens is None:
                                tokens = row.get("d640_tokens")
                            if not isinstance(tokens, int) or tokens < 0:
                                raise ValueError(f"missing D640 tokens: {manifest_path}:{line_no}")
                            reasons = parse_reasons(status.get("drop_reason"))
                            keep = status.get("keep") is True
                            cluster = status.get("dedup_cluster") or row.get("dedup_cluster")
                            quality_score = status.get("quality_score", row.get("quality_score"))
                            stats = source_stats[source]
                            stats["documents"] += 1
                            stats["input_tokens"] += tokens
                            input_rows += 1
                            input_tokens += tokens
                            if fit:
                                stats["fit_eligible_documents"] += 1
                                stats["fit_eligible_tokens"] += tokens
                            if "exact_dup" in reasons:
                                stats["exact_dropped_documents"] += 1
                                stats["exact_dropped_tokens"] += tokens
                            if "near_dup" in reasons:
                                stats["near_dropped_documents"] += 1
                                stats["near_dropped_tokens"] += tokens
                            q_reasons = [reason for reason in reasons if reason.startswith("q_")]
                            if q_reasons:
                                stats["quality_dropped_documents"] += 1
                                stats["quality_dropped_tokens"] += tokens
                                for reason in q_reasons:
                                    quality_rules[source][reason] += 1
                            if keep:
                                stats["global_unique_documents"] += 1
                                stats["global_unique_tokens"] += tokens
                            overlap = fit and keep and doc_id in hits
                            if overlap:
                                pending_hits.discard(doc_id)
                                stats["decontam_dropped_documents"] += 1
                                stats["decontam_dropped_tokens"] += tokens
                            final_keep = fit and keep and not overlap
                            if fit and keep:
                                fit_final_rows += 1
                            if final_keep:
                                stats["final_documents"] += 1
                                stats["final_tokens"] += tokens
                                final_tokens += tokens
                            if not fit:
                                contam = "not_fit"
                            elif not keep:
                                contam = "not_scanned_pre_filter"
                            else:
                                contam = "overlap_drop" if overlap else "clean"
                            rights_note = row.get("rights_note")
                            license_name = row.get("license")
                            if fit and (not isinstance(license_name, str) or not license_name.strip()
                                        or not isinstance(rights_note, str) or not rights_note.strip()):
                                raise ValueError(f"fit-eligible row lacks per-document rights: {manifest_path}:{line_no}")
                            if not isinstance(rights_note, str) or not rights_note.strip():
                                rights_note = "No per-document rights evidence; excluded from fit"
                            origin = row.get("url_origin") or row.get("url") or row.get("origin")
                            shard_offset = row.get("shard_offset")
                            if not isinstance(shard_offset, str) or not shard_offset:
                                raise ValueError(f"missing shard_offset: {manifest_path}:{line_no}")
                            origin = origin or shard_offset
                            content_hash = row.get("content_hash")
                            if not isinstance(content_hash, str) or not content_hash:
                                raise ValueError(f"missing content_hash: {manifest_path}:{line_no}")
                            row.update({
                                "url_origin": origin,
                                "rights_note": rights_note,
                                "d640_tokens": tokens,
                                "dedup_cluster": cluster,
                                "quality_score": quality_score,
                                "dedup_status": "kept" if keep else "dropped",
                                "quality_status": "dropped" if q_reasons else "kept",
                                "decontam_status": contam,
                                "decontam_hit": hits.get(doc_id) if overlap else None,
                                "fit_eligible": fit,
                                "final_keep": final_keep,
                            })
                            encoded = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                            out.write(encoded.decode())
                            digest.update(encoded)
                if status_stream.readline():
                    raise ValueError("status contains rows beyond manifest list")
                if near_stream and near_stream.readline():
                    raise ValueError("near result contains rows beyond manifest list")
            finally:
                if near_stream:
                    near_stream.close()
        if pending_hits:
            raise ValueError(f"decontam hits not present in final-fit candidates: {len(pending_hits)}")
        if fit_final_rows != scanned:
            raise ValueError(f"fit/global keep count {fit_final_rows} differs from decontam scanned {scanned}")
        near_pairs = near_source_pairs(manifests, near_path, near_losers) if near_path else {}
        exact_pairs = read_json(exact_pairs_path).get("removed_by_source_pair", {}) if exact_pairs_path else {}
        exact_pair_total = sum(exact_pairs.values())
        if exact_pairs_path and exact_pair_total != sum(s["exact_dropped_documents"] for s in source_stats.values()):
            raise ValueError("exact source-pair counts do not match merged per-row exact drops")
        if near_path and sum(near_pairs.values()) != sum(s["near_dropped_documents"] for s in source_stats.values()):
            raise ValueError("near source-pair counts do not match merged per-row near drops")
        os.replace(tmp_path, output_path)
    except (OSError, ValueError, json.JSONDecodeError):
        raise

    total_final = final_tokens
    for source, stats in source_stats.items():
        stats["quality_drop_rate"] = (stats["quality_dropped_documents"] / stats["documents"]
                                      if stats["documents"] else 0.0)
        stats["final_share"] = stats["final_tokens"] / total_final if total_final else 0.0
    retro_sources = retro_sources or {"arcadertfm_machines", "pan_docs"}
    retro_tokens = sum(source_stats[name]["final_tokens"] for name in retro_sources if name in source_stats)
    retro_tier = {"sources": sorted(retro_sources), "unique_tokens": retro_tokens, "replay_cap": 4.0}
    exposures = {}
    for key, target in TARGETS.items():
        retro_exposure = min(4 * retro_tokens, target)
        nonretro_tokens = max(0, total_final - retro_tokens)
        nonretro_exposure = max(0, target - retro_exposure)
        for source, stats in source_stats.items():
            unique = stats["final_tokens"]
            if source in retro_sources:
                source_exposure = retro_exposure * unique / retro_tokens if retro_tokens else 0
            else:
                source_exposure = nonretro_exposure * unique / nonretro_tokens if nonretro_tokens else 0
            stats[f"training_tokens_at_{key}"] = int(round(source_exposure))
            stats[f"mix_share_at_{key}"] = source_exposure / target if target else 0.0
            stats[f"epochs_at_{key}"] = source_exposure / unique if unique else 0.0
        exposures[key] = {
            "target_tokens": target,
            "retro_unique_tokens": retro_tokens,
            "retro_training_tokens": int(round(retro_exposure)),
            "retro_share": retro_exposure / target if target else 0.0,
            "retro_replay_factor": retro_exposure / retro_tokens if retro_tokens else 0.0,
            "nonretro_unique_tokens": nonretro_tokens,
            "nonretro_training_tokens": int(round(nonretro_exposure)),
        }
        retro_tier[f"tokens_at_{key}"] = retro_exposure
        retro_tier[f"share_at_{key}"] = retro_exposure / target if target else 0.0
    summary = {
        "tokenizer_id8": tokenizer_id,
        "manifest_rows": input_rows,
        "status_rows": status_rows,
        "final_fit_rows_scanned": scanned,
        "final_rows": sum(stats["final_documents"] for stats in source_stats.values()),
        "input_tokens": input_tokens,
        "final_unique_tokens": total_final,
        "overall_epochs_at_6_5b": TARGETS["6_5b"] / total_final if total_final else 0.0,
        "overall_epochs_at_13b": TARGETS["13b"] / total_final if total_final else 0.0,
        "training_exposure": exposures,
        "sources": {source: dict(stats) for source, stats in sorted(source_stats.items())},
        "quality_rule_drops_by_source": {source: dict(counts) for source, counts in sorted(quality_rules.items())},
        "exact_removed_by_source_pair": exact_pairs,
        "near_removed_by_source_pair": near_pairs,
        "retro_tier": retro_tier,
        "manifest_sha256": digest.hexdigest(),
        "manifest_path": str(output_path),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_tmp = summary_path.with_suffix(summary_path.suffix + ".tmp")
    with summary_tmp.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    os.replace(summary_tmp, summary_path)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-list", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--fit-root", type=Path, required=True)
    parser.add_argument("--decontam-dir", type=Path, required=True)
    parser.add_argument("--materialized-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--near", type=Path)
    parser.add_argument("--exact-pairs", type=Path)
    parser.add_argument("--tokenizer-id", default=TOKENIZER_ID)
    parser.add_argument("--retro-sources", default="arcadertfm_machines,pan_docs")
    args = parser.parse_args(argv)
    try:
        result = build(args.manifest_list, args.status, args.fit_root, args.decontam_dir,
                       args.materialized_summary, args.output, args.summary,
                       args.near, args.exact_pairs, args.tokenizer_id,
                       set(filter(None, args.retro_sources.split(","))))
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"emit_standard_manifest: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({key: result[key] for key in ("manifest_rows", "final_rows", "final_unique_tokens",
                                                   "overall_epochs_at_6_5b", "overall_epochs_at_13b")},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
