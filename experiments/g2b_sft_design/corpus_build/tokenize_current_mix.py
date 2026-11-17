#!/usr/bin/env python3
"""Retokenize the current P2 text mix and materialize parquet row pointers."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from tokenize_parquet import (
    EXPECTED_SHA,
    MANIFEST_SCHEMA_VERSION,
    TOKENIZER_ID8,
    load_tokenizer,
    record_for,
)


def build_current_mix(
    text_jsonl: Path,
    provenance_jsonl: Path,
    parquet_out: Path,
    manifest_out: Path,
    batch_size: int = 1024,
) -> dict[str, Any]:
    """Strictly pair raw P2 text with its legacy provenance, then emit schema-v3 artifacts."""
    for path in (text_jsonl, provenance_jsonl):
        if not path.is_file():
            raise FileNotFoundError(path)
    if parquet_out.exists() or manifest_out.exists():
        raise FileExistsError('refusing to overwrite existing current-mix output')
    if parquet_out.resolve() == manifest_out.resolve():
        raise ValueError('parquet and manifest outputs must differ')

    parquet_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    tag = f'.staging-{os.getpid()}'
    parquet_tmp = parquet_out.with_name(parquet_out.name + tag)
    manifest_tmp = manifest_out.with_name(manifest_out.name + tag)
    tokenizer = load_tokenizer()
    schema = pa.schema([('doc_id', pa.string()), ('text', pa.string())])
    writer = pq.ParquetWriter(parquet_tmp, schema, compression='zstd')
    doc_ids: set[str] = set()
    tokens_by_source: dict[str, int] = defaultdict(int)
    docs_by_source: Counter[str] = Counter()
    row_count = 0
    try:
        with text_jsonl.open('rb') as raw_file, provenance_jsonl.open('rb') as meta_file, manifest_tmp.open('w', encoding='utf-8') as manifest:
            while True:
                pairs = []
                for index in range(batch_size):
                    raw_line = raw_file.readline()
                    meta_line = meta_file.readline()
                    if not raw_line and not meta_line:
                        break
                    if not raw_line or not meta_line:
                        raise ValueError('P2 text and provenance row counts differ')
                    raw_row = json.loads(raw_line)
                    meta = json.loads(meta_line)
                    if not isinstance(raw_row, dict) or not isinstance(meta, dict):
                        raise ValueError(f'non-object row at ordinal {row_count + index}')
                    text = raw_row.get('text')
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError(f'missing raw text at ordinal {row_count + index}')
                    original_sha = meta.get('source_original_sha256')
                    raw_sha = hashlib.sha256(text.encode('utf-8')).hexdigest()
                    if not isinstance(original_sha, str) or raw_sha != original_sha:
                        raise ValueError(f'P2 text/provenance SHA mismatch at ordinal {row_count + index}')
                    doc_id = meta.get('doc_id')
                    source = meta.get('source')
                    if not isinstance(doc_id, str) or not doc_id or not isinstance(source, str) or not source:
                        raise ValueError(f'missing P2 identity at ordinal {row_count + index}')
                    if doc_id in doc_ids:
                        raise ValueError(f'duplicate P2 doc_id {doc_id}')
                    doc_ids.add(doc_id)
                    pairs.append((text, meta, doc_id, source))
                if not pairs:
                    break

                encoded = tokenizer.encode_batch([item[0] for item in pairs], add_special_tokens=False)
                for offset, ((raw, meta, doc_id, source), encoding) in enumerate(zip(pairs, encoded)):
                    rownum = row_count + offset
                    record = record_for(
                        source,
                        parquet_out,
                        rownum,
                        {**meta, 'text': raw},
                        tokenizer,
                        token_counts={TOKENIZER_ID8: len(encoding.ids)},
                        raw_text=raw,
                    )
                    if record is None:
                        raise ValueError(f'empty normalized P2 text at ordinal {rownum}')
                    record['doc_id'] = doc_id
                    record['rights_note'] = meta.get('rights_note')
                    record['url_origin'] = meta.get('url_origin')
                    record['source_family'] = meta.get('source_family')
                    record['topic'] = meta.get('topic')
                    record['split'] = meta.get('split')
                    record['source_record_id'] = meta.get('source_record_id') or doc_id
                    manifest.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
                    tokens_by_source[source] += len(encoding.ids)
                    docs_by_source[source] += 1
                table = pa.Table.from_pylist(
                    [{'doc_id': doc_id, 'text': raw} for raw, _, doc_id, _ in pairs],
                    schema=schema,
                )
                writer.write_table(table, row_group_size=batch_size)
                row_count += len(pairs)
            manifest.flush()
            os.fsync(manifest.fileno())
    finally:
        writer.close()

    if row_count == 0:
        raise ValueError('current P2 source was empty')
    os.replace(parquet_tmp, parquet_out)
    os.replace(manifest_tmp, manifest_out)
    return {
        'rows': row_count,
        'manifest_schema_version': MANIFEST_SCHEMA_VERSION,
        'tokenizer_sha256': EXPECTED_SHA,
        'tokenizer_id8': TOKENIZER_ID8,
        'parquet': str(parquet_out.resolve()),
        'manifest': str(manifest_out.resolve()),
        'docs_by_source': dict(docs_by_source),
        'tok_counts_by_source': dict(tokens_by_source),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--text-jsonl', type=Path, default=Path('/Volumes/Vault/Tensor64/b-913l8-refresh/p2.jsonl'))
    ap.add_argument('--provenance-jsonl', type=Path, default=Path('/Volumes/NVM/Tensor64-Private/working/corpus-build-20261117/manifests/tokenized/current_p2.jsonl'))
    ap.add_argument('--parquet-out', type=Path, default=Path('/Volumes/Vault/Tensor64/corpus-build-20261117/current_mix/p2.parquet'))
    ap.add_argument('--manifest-out', type=Path, default=Path('/Volumes/NVM/Tensor64-Private/working/corpus-build-20261117/manifests/tokenized/current_p2.schema3.jsonl'))
    ap.add_argument('--batch-size', type=int, default=1024)
    args = ap.parse_args()
    print(json.dumps(build_current_mix(args.text_jsonl, args.provenance_jsonl,
                                       args.parquet_out, args.manifest_out, args.batch_size), sort_keys=True))


if __name__ == '__main__':
    main()
