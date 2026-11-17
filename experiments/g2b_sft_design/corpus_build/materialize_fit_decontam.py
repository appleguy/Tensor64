#!/usr/bin/env python3
"""Materialize dedup/quality-kept, rights-cleared fit rows for decontam13."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

TOKENIZER_ID8 = "27ac228a"


def pointer(value: str) -> tuple[Path, int]:
    path, sep, row = value.rpartition("#row=")
    if not sep:
        raise ValueError(f"shard_offset lacks #row=: {value}")
    return Path(path), int(row)


def atomic_text(path: Path, content: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def materialize(manifests: list[Path], status_path: Path, fit_root: Path,
                output_dir: Path, receipt_dir: Path, text_column: str = "text") -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    receipt_dir.mkdir(parents=True, exist_ok=True)
    receipts: list[dict] = []
    totals: dict[str, dict[str, int]] = defaultdict(lambda: {"rows": 0, "tokens": 0})
    with status_path.open(encoding="utf-8") as status_file:
        for manifest_path in manifests:
            is_fit = manifest_path.is_relative_to(fit_root)
            grouped: dict[Path, dict[int, tuple[str, str, int]]] = defaultdict(dict)
            source_for_file = manifest_path.parent.name
            with manifest_path.open(encoding="utf-8") as manifest_file:
                for line_no, line in enumerate(manifest_file, 1):
                    status_line = status_file.readline()
                    if not status_line:
                        raise ValueError(f"status ended before {manifest_path}:{line_no}")
                    row = json.loads(line)
                    status = json.loads(status_line)
                    if row.get("doc_id") != status.get("doc_id"):
                        raise ValueError(f"status order/id mismatch at {manifest_path}:{line_no}")
                    if not is_fit:
                        continue
                    if "text" in row:
                        raise ValueError(f"manifest must not contain text: {manifest_path}:{line_no}")
                    if not row.get("license") or not row.get("rights_note", "").strip():
                        raise ValueError(f"fit row lacks provenance: {manifest_path}:{line_no}")
                    tokens = row.get("tok_counts", {}).get(TOKENIZER_ID8)
                    if not isinstance(tokens, int) or tokens < 0:
                        raise ValueError(f"fit row lacks D640 token count: {manifest_path}:{line_no}")
                    source_for_file = row["source"]
                    if status.get("keep") is not True:
                        continue
                    data_path, row_index = pointer(row["shard_offset"])
                    if row_index in grouped[data_path]:
                        pointer_value = row["shard_offset"]
                        raise ValueError(f"duplicate source row pointer: {pointer_value}")
                    grouped[data_path][row_index] = (row["doc_id"], row["source"], tokens)
            for group_index, (data_path, selected) in enumerate(sorted(grouped.items(), key=lambda x: str(x[0]))):
                parquet = pq.ParquetFile(data_path)
                if text_column not in parquet.schema_arrow.names:
                    raise ValueError(f"{data_path}: missing text column {text_column!r}")
                if selected and max(selected) >= parquet.metadata.num_rows:
                    raise ValueError(f"row pointer outside {data_path}: {max(selected)}")
                digest = hashlib.sha256(f"{manifest_path}\n{data_path}".encode()).hexdigest()[:12]
                out_path = output_dir / f"fit_{source_for_file}_{digest}_{group_index}.jsonl"
                wanted = iter(sorted(selected.items()))
                current = next(wanted, None)
                offset = 0
                written = 0
                with out_path.open("x", encoding="utf-8") as out:
                    for batch in parquet.iter_batches(batch_size=8192, columns=[text_column]):
                        column = batch.column(0)
                        end = offset + batch.num_rows
                        while current is not None and current[0] < end:
                            row_index, (doc_id, source, tokens) = current
                            if row_index < offset:
                                raise ValueError(f"non-monotonic row pointer in {manifest_path}")
                            text = column[row_index - offset].as_py()
                            if not isinstance(text, str) or not text.strip():
                                raise ValueError(f"empty/missing text: {data_path}#row={row_index}")
                            out.write(json.dumps({"doc_id": doc_id, "text": text}, ensure_ascii=False,
                                                 separators=(",", ":")) + "\n")
                            totals[source]["rows"] += 1
                            totals[source]["tokens"] += tokens
                            written += 1
                            current = next(wanted, None)
                        offset = end
                if current is not None:
                    raise ValueError(f"source row not found in {data_path}: {current[0]}")
                receipts.append({"manifest": str(manifest_path), "parquet": str(data_path),
                                 "input": str(out_path), "rows": written})
        if status_file.readline():
            raise ValueError("status contains rows beyond manifest list")
    inputs = [item["input"] for item in receipts if item["rows"]]
    path_list = receipt_dir / "decontam_input_paths.txt"
    atomic_text(path_list, "".join(f"{path}\n" for path in inputs))
    summary = {"manifests": len(manifests), "fit_inputs": len(inputs),
               "fit_rows": sum(v["rows"] for v in totals.values()),
               "fit_tokens": sum(v["tokens"] for v in totals.values()),
               "by_source": dict(totals), "inputs": str(path_list), "receipts": receipts}
    tmp = receipt_dir / "materialized_fit_summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, receipt_dir / "materialized_fit_summary.json")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-list", type=Path, required=True)
    ap.add_argument("--status", type=Path, required=True)
    ap.add_argument("--fit-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--receipt-dir", type=Path, required=True)
    ap.add_argument("--text-column", default="text")
    args = ap.parse_args(argv)
    try:
        manifests = [Path(line) for line in args.manifest_list.read_text(encoding="utf-8").splitlines()]
        result = materialize(manifests, args.status, args.fit_root,
                             args.output_dir, args.receipt_dir, args.text_column)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"materialize_fit_decontam: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({key: value for key, value in result.items() if key != "receipts"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
