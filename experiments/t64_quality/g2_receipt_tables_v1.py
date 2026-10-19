#!/usr/bin/env python3
"""Render a numbers-only markdown receipt from a G2/G3 dedup run.

The run directory must contain ``screened/*.counts.json``, ``final/`` and
``final/dedup_counts.json``. ``--root`` names the compiled corpus root whose
40-byte document metadata supplies token counts; ``--sha-list`` is recorded
verbatim as the root checksum-list path. Legacy G1 dedup receipts are also
accepted so their numbers can be compared with the G2/G3 run.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _format_number(value: Any) -> str:
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite receipt number: {value}")
        return f"{value:,.6g}"
    return str(value)


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> list[str]:
    header = list(headers)
    out = ["| " + " | ".join(_cell(x) for x in header) + " |",
           "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        cells = [_format_number(x) if isinstance(x, (int, float)) else _cell(x) for x in row]
        if len(cells) != len(header):
            raise ValueError("receipt table row has the wrong number of cells")
        out.append("| " + " | ".join(cells) + " |")
    return out


def _load_manifest_and_metadata(root: Path) -> tuple[dict[str, Any], np.ndarray]:
    manifest = _read_json(root / "build_manifest.json")
    family = manifest.get("family", "general")
    metadata_path = root / f"{family}.doc_spans.metadata.npy"
    try:
        metadata = np.load(metadata_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot load root metadata {metadata_path}: {exc}") from exc
    if metadata.dtype.names is None or not {"source_id", "token_count"}.issubset(metadata.dtype.names):
        raise ValueError(f"root metadata lacks source_id/token_count fields: {metadata_path}")
    if "docs" in manifest and int(manifest["docs"]) != len(metadata):
        raise ValueError("root manifest document count disagrees with metadata rows")
    return manifest, metadata


def _source_names(manifest: dict[str, Any]) -> dict[int, str]:
    registries = manifest.get("registries", {})
    sources = registries.get("sources", []) if isinstance(registries, dict) else []
    names: dict[int, str] = {}
    for index, item in enumerate(sources):
        if not isinstance(item, dict) or "name" not in item:
            raise ValueError("root manifest has an invalid source registry")
        source_id = int(item.get("source_id", index))
        if source_id in names:
            raise ValueError(f"duplicate source_id in root manifest: {source_id}")
        names[source_id] = str(item["name"])
    if not names:
        raise ValueError("root manifest has no source registry")
    return names


def _count_root(metadata: np.ndarray, names: dict[int, str]) -> tuple[dict[str, tuple[int, int]], int, int]:
    docs: Counter[str] = Counter()
    tokens: Counter[str] = Counter()
    # Work in bounded chunks; metadata is memory-mapped and corpus roots can be large.
    chunk_rows = 1 << 20
    for start in range(0, len(metadata), chunk_rows):
        block = metadata[start:start + chunk_rows]
        ids, counts = np.unique(block["source_id"], return_counts=True)
        for source_id, count in zip(ids, counts):
            source_id = int(source_id)
            if source_id not in names:
                raise ValueError(f"root metadata references unknown source_id {source_id}")
            docs[names[source_id]] += int(count)
        token_sums = np.zeros(len(names), dtype=np.uint64)
        ordered_ids = list(names)
        for i, source_id in enumerate(ordered_ids):
            token_sums[i] = np.sum(block["token_count"][block["source_id"] == source_id], dtype=np.uint64)
        for source_id, total in zip(ordered_ids, token_sums):
            tokens[names[source_id]] += int(total)
    per_source = {name: (docs[name], tokens[name]) for name in names.values()}
    return per_source, sum(docs.values()), sum(tokens.values())


def _per_file_root_counts(
    metadata: np.ndarray,
    manifest: dict[str, Any],
    source_names: dict[int, str],
    dedup_files: dict[str, Any],
) -> dict[str, tuple[str, int, int]]:
    input_files = manifest.get("input_files")
    file_names = list(dedup_files)
    if input_files is not None and list(input_files) != file_names:
        raise ValueError("root manifest input_files order disagrees with dedup_counts.json")
    if sum(int(v.get("kept", -1)) for v in dedup_files.values()) != len(metadata):
        raise ValueError("dedup per-file kept count disagrees with root metadata row count")

    result: dict[str, tuple[str, int, int]] = {}
    start = 0
    for filename, counts in dedup_files.items():
        kept = int(counts.get("kept", -1))
        if kept < 0:
            raise ValueError(f"dedup count for {filename} has no valid kept count")
        end = start + kept
        block = metadata[start:end]
        if kept:
            source_ids, source_counts = np.unique(block["source_id"], return_counts=True)
            if len(source_ids) != 1 or int(source_counts[0]) != kept:
                raise ValueError(f"root rows for {filename} contain mixed or missing sources")
            source_id = int(source_ids[0])
            if source_id not in source_names:
                raise ValueError(f"root metadata references unknown source_id {source_id}")
            tokens = int(np.sum(block["token_count"], dtype=np.uint64))
            source = source_names[source_id]
        else:
            source = _source_for_empty_file(filename, manifest, source_names)
            tokens = 0
        result[filename] = (source, kept, tokens)
        start = end
    if start != len(metadata):
        raise ValueError("root metadata rows were not fully assigned to dedup files")
    return result


def _source_for_empty_file(filename: str, manifest: dict[str, Any], source_names: dict[int, str]) -> str:
    stem = Path(filename).stem
    for suffix in ("_persona", "_existing"):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
    registries = manifest.get("registries", {})
    shards = registries.get("shards", []) if isinstance(registries, dict) else []
    matches = {int(s["source_id"]) for s in shards
               if isinstance(s, dict) and Path(str(s.get("filename", ""))).stem == stem}
    if len(matches) != 1 or next(iter(matches)) not in source_names:
        raise ValueError(f"cannot infer source for empty dedup file {filename}")
    return source_names[next(iter(matches))]


def _screen_counts(path: Path) -> dict[str, Any]:
    value = _read_json(path)
    counts = value.get("counts")
    if not isinstance(counts, dict):
        raise ValueError(f"screen counts file has no counts object: {path}")
    return value


def _locked_eval(log_path: Path) -> dict[str, Any]:
    try:
        lines = log_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read locked-eval log {log_path}: {exc}") from exc
    for line in reversed(lines):
        marker = "LOCKED_EVAL "
        if marker in line:
            payload = line.split(marker, 1)[1].strip()
            try:
                value = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid LOCKED_EVAL record in {log_path}: {exc}") from exc
            if isinstance(value, dict):
                return value
    raise ValueError(f"no LOCKED_EVAL summary found in {log_path}")


def _iter_ids(path: Path) -> Iterable[str]:
    """Read newline-delimited IDs or JSONL records containing an ``id`` field."""
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                value = line.strip()
                if not value:
                    continue
                if value.startswith("{"):
                    record = json.loads(value)
                    if not isinstance(record, dict) or "id" not in record:
                        raise ValueError(f"JSONL ID record in {path} lacks an id field")
                    yield str(record["id"])
                elif value.startswith('"'):
                    item = json.loads(value)
                    if not isinstance(item, str):
                        raise ValueError(f"JSON ID line in {path} is not a string")
                    yield item
                else:
                    yield value.split("\t", 1)[0]
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read ID list {path}: {exc}") from exc


def _count_old_drops_kept(old_ids_path: Path, final_dir: Path, files: dict[str, Any]) -> int:
    old_ids = set(_iter_ids(old_ids_path))
    matched = 0
    for filename in files:
        path = final_dir / filename
        try:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    try:
                        doc_id = json.loads(line).get("id")
                    except (json.JSONDecodeError, AttributeError) as exc:
                        raise ValueError(f"invalid dedup output row in {path}: {exc}") from exc
                    if doc_id is not None and str(doc_id) in old_ids:
                        old_ids.remove(str(doc_id))
                        matched += 1
        except OSError as exc:
            raise ValueError(f"cannot read dedup output {path}: {exc}") from exc
    return matched


def render_receipt(
    work_root: Path,
    root_path: Path,
    sha_list_path: Path,
    locked_eval_log: Path | None = None,
    peak_rss_gb: float | None = None,
    old_dropped_ids: Path | None = None,
) -> str:
    work_root = work_root.expanduser().resolve()
    root_path = root_path.expanduser().resolve()
    sha_list_path = sha_list_path.expanduser().resolve()
    final_dir = work_root / "final"
    screen_dir = work_root / "screened"
    dedup_path = final_dir / "dedup_counts.json"
    if not work_root.is_dir() or not final_dir.is_dir() or not screen_dir.is_dir():
        raise ValueError("work root must contain final/ and screened/ directories")
    if not sha_list_path.is_file():
        raise ValueError(f"SHA list does not exist: {sha_list_path}")
    dedup = _read_json(dedup_path)
    files = dedup.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"dedup counts have no per-file records: {dedup_path}")
    manifest, metadata = _load_manifest_and_metadata(root_path)
    names = _source_names(manifest)
    source_rows, root_docs, root_tokens = _count_root(metadata, names)
    file_rows = _per_file_root_counts(metadata, manifest, names, files)

    screen_rows = []
    group_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    group_files: Counter[tuple[str, str]] = Counter()
    all_reasons: set[str] = set()
    for filename, counts in files.items():
        source, kept, tokens = file_rows[filename]
        count_name = filename[:-len(".jsonl")] + ".counts.json" if filename.endswith(".jsonl") else filename + ".counts.json"
        counts_path = screen_dir / count_name
        screen_record = _screen_counts(counts_path)
        raw_counts = screen_record["counts"]
        screen_pass = "persona_only" if bool(screen_record.get("only_persona")) else "regular"
        group = (source, screen_pass)
        group_files[group] += 1
        for key, value in raw_counts.items():
            group_counts[group][key] += int(value)
            if str(key).startswith("reason:"):
                all_reasons.add(str(key))
        screen_kept = int(raw_counts.get("kept", 0))
        dropped = int(counts.get("dropped", counts.get("near_dup_dropped", -1)))
        if dropped < 0:
            raise ValueError(f"dedup count for {filename} has no dropped count")
        screen_rows.append((source, screen_pass, f"screened/{count_name}", f"final/{filename}",
                            screen_kept, kept, dropped, tokens))

    kept_total = int(dedup.get("kept", sum(int(v.get("kept", 0)) for v in files.values())))
    drop_total = int(dedup.get("exact_dropped", 0)) + int(
        dedup.get("minhash_dropped", sum(int(v.get("dropped", v.get("near_dup_dropped", 0))) for v in files.values()))
    )
    # G1's legacy counter calls every drop a near-duplicate; it did not have an exact-hash pass.
    if "exact_dropped" not in dedup and "minhash_dropped" not in dedup:
        drop_total = sum(int(v.get("dropped", v.get("near_dup_dropped", 0))) for v in files.values())
    total = int(dedup.get("total", kept_total + drop_total))
    exact_dropped = int(dedup.get("exact_dropped", 0))
    minhash_dropped = int(dedup.get("minhash_dropped", drop_total - exact_dropped))
    if exact_dropped + minhash_dropped != drop_total:
        raise ValueError("dedup stage drops disagree with per-file dropped total")
    if kept_total + drop_total != total:
        raise ValueError("dedup kept and dropped counts disagree with total")
    if sum(row[5] for row in screen_rows) != kept_total or sum(row[6] for row in screen_rows) != drop_total:
        raise ValueError("dedup per-file counts disagree with global kept/dropped counts")
    if root_docs != kept_total:
        raise ValueError("compiled root document count disagrees with dedup kept count")

    source_order = list(names.values())
    pass_order = ["regular", "persona_only"]
    filter_rows = []
    for source in source_order:
        for screen_pass in pass_order:
            group = (source, screen_pass)
            if not group_files[group]:
                continue
            values = group_counts[group]
            filter_rows.append((source, screen_pass, group_files[group], values["examined"], values["kept"],
                                values["below_edu_threshold"], values["policy_excluded"],
                                *(values[reason] for reason in sorted(all_reasons))))

    log_path = locked_eval_log or (work_root / "locked_eval_g1.log")
    locked = _locked_eval(log_path.expanduser().resolve())
    hit_count = int(locked.get("total_hit_count", locked.get("hit_docs_total", 0)))
    train_hits = int(locked.get("locked_eval_hit_count", locked.get("split_hit_counts", {})).get("train", 0))
    val_hits = int(locked.get("locked_eval_hit_count", locked.get("split_hit_counts", {})).get("val", 0))
    locked_row = (str(locked.get("result", "")), hit_count, train_hits, val_hits,
                  int(locked.get("exact_occurrences", 0)), int(locked.get("distinct_hit_sha256", hit_count)),
                  int(locked.get("prompt_count", 0)), int(locked.get("unique_encoded_variants", 0)))

    out = ["# Dedup receipt tables v1", "", "## Paths", ""]
    out += _table(["artifact", "path"], [("root", str(root_path)), ("SHA256SUMS", str(sha_list_path))])
    out += ["", "## Root counts", ""]
    out += _table(["documents", "tokens"], [(root_docs, root_tokens)])
    out += ["", "## Counts by source", ""]
    out += _table(["source", "documents", "tokens"],
                  [(source, *source_rows[source]) for source in source_order if source in source_rows])
    out += ["", "## Screened and deduped files", ""]
    dropped_label = "near_dup_dropped" if "exact_dropped" not in dedup else "dedup_dropped"
    out += _table(["source", "screen_pass", "screen_counts_file", "deduped_file", "screened_kept_docs",
                   "deduped_docs", dropped_label, "tokens"], screen_rows)
    out += ["", "## Dedup losses", ""]
    out += _table(["pre_dedup_docs", "exact_dropped", "minhash_dropped", "total_dropped", "kept_docs"],
                  [(total, exact_dropped, minhash_dropped, drop_total, kept_total)])
    out += ["", "## Dedup losses by file", ""]
    out += _table(["file", "kept", "dropped"],
                  [(filename, int(counts.get("kept", 0)), int(counts.get("dropped", counts.get("near_dup_dropped", 0))))
                   for filename, counts in files.items()])
    out += ["", "## Filter counts by source and pass", ""]
    out += _table(["source", "pass", "screened_file_count", "examined", "kept", "below_edu_threshold",
                   "policy_excluded", *sorted(all_reasons)], filter_rows)
    out += ["", "## Locked eval", ""]
    out += _table(["result", "documents_flagged", "train_documents_flagged", "val_documents_flagged",
                   "exact_occurrences", "distinct_hit_sha256", "prompt_count", "unique_encoded_variants"],
                  [locked_row])

    timings = dedup.get("timings")
    if isinstance(timings, dict):
        out += ["", "## Stage timings", ""]
        out += _table(["stage", "seconds"], [(stage, value) for stage, value in timings.items()])
    hist_bins = dedup.get("verify_hist_bins")
    hist_all = dedup.get("verify_hist_all")
    hist_unflagged = dedup.get("verify_hist_unflagged")
    if hist_bins is not None or hist_all is not None or hist_unflagged is not None:
        if isinstance(hist_bins, list) and isinstance(hist_all, list) and isinstance(hist_unflagged, list):
            if len(hist_all) == len(hist_unflagged) == 0 and len(hist_bins) > 1:
                hist_all = [0] * (len(hist_bins) - 1)
                hist_unflagged = [0] * (len(hist_bins) - 1)
        if not (isinstance(hist_bins, list) and isinstance(hist_all, list) and isinstance(hist_unflagged, list)
                and len(hist_bins) == len(hist_all) + 1 == len(hist_unflagged) + 1):
            raise ValueError("dedup verify histogram arrays have inconsistent lengths")
        out += ["", "## Verify-Jaccard histogram", ""]
        hist_rows = []
        for i, (all_count, unflagged_count) in enumerate(zip(hist_all, hist_unflagged)):
            right = "]" if i == len(hist_all) - 1 else ")"
            hist_rows.append((f"[{_format_number(hist_bins[i])}, {_format_number(hist_bins[i + 1])}{right}",
                              int(all_count), int(unflagged_count)))
        out += _table(["jaccard_bin", "all", "unflagged"], hist_rows)
    v2_metrics = []
    for key in ("scratch_bytes", "unflagged_by_verify"):
        if key in dedup:
            v2_metrics.append((key, dedup[key]))
    fp_sample = dedup.get("fp_sample")
    if isinstance(fp_sample, dict):
        if "n" in fp_sample:
            v2_metrics.append(("fp_sample_n", fp_sample["n"]))
        if "below_0.7" in fp_sample:
            v2_metrics.append(("fp_sample_below_0.7", fp_sample["below_0.7"]))
    if peak_rss_gb is not None:
        if not math.isfinite(peak_rss_gb) or peak_rss_gb < 0:
            raise ValueError("--peak-rss-gb must be a finite nonnegative number")
        v2_metrics.append(("peak_rss_gb", peak_rss_gb))
    if v2_metrics:
        out += ["", "## Dedup metrics", ""]
        out += _table(["metric", "value"], v2_metrics)
    if old_dropped_ids is not None:
        matched = _count_old_drops_kept(old_dropped_ids.expanduser().resolve(), final_dir, files)
        out += ["", "## Old G1 drops retained by v2", ""]
        out += _table(["matched_ids"], [(matched,)])
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_root", type=Path, help="directory containing screened/, final/, and locked_eval_g1.log")
    parser.add_argument("--root", type=Path, required=True, help="compiled corpus root with build_manifest.json and metadata")
    parser.add_argument("--sha-list", type=Path, required=True, help="checksum-list path to include in the receipt")
    parser.add_argument("--locked-eval-log", type=Path, help="locked-eval log (default: WORK_ROOT/locked_eval_g1.log)")
    parser.add_argument("--peak-rss-gb", type=float, help="measured peak RSS in GB; dedup_counts.json peak RSS is omitted as unreliable")
    parser.add_argument("--old-dropped-ids", type=Path,
                        help="optional newline-delimited old G1 drop IDs (plain IDs or JSONL objects with an id field)")
    parser.add_argument("--output", type=Path, help="write markdown to this path; default is stdout")
    args = parser.parse_args(argv)
    try:
        receipt = render_receipt(args.work_root, args.root, args.sha_list, args.locked_eval_log,
                                 args.peak_rss_gb, args.old_dropped_ids)
        if args.output:
            output = args.output.expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(receipt, encoding="utf-8")
        else:
            sys.stdout.write(receipt)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
