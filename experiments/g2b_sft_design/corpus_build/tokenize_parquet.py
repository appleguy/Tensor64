#!/usr/bin/env python3
"""Stream parquet documents into a D640-tokenized, provenance-rich JSONL manifest.

The input parquet remains the training-text store: each record carries its exact
file and row location. Token counts exclude tokenizer special tokens.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from tokenizers import Tokenizer

TOKENIZER = Path('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json')
EXPECTED_SHA = '27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611'
TOKENIZER_ID8 = EXPECTED_SHA[:8]
MANIFEST_SCHEMA_VERSION = 4
TEXT_NORMALIZATION = 'unicode-nfc-canonical-line-endings-trim-v1'

def load_tokenizer() -> Tokenizer:
    data = TOKENIZER.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != EXPECTED_SHA:
        raise RuntimeError(f'frozen tokenizer SHA mismatch: {sha}')
    return Tokenizer.from_file(str(TOKENIZER))

def normalized(text: str) -> str:
    return unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n')).strip()

def pick(row: dict[str, Any], *names: str) -> str | None:
    for name in names:
        value = row.get(name)
        if isinstance(value, str) and value.strip():
            return value
    return None

def record_for(
    source: str,
    path: Path,
    rownum: int,
    row: dict[str, Any],
    tok: Tokenizer,
    token_counts: dict[str, int] | None = None,
    raw_text: str | None = None,
) -> dict[str, Any] | None:
    if source == 'common_corpus' and (
        row.get('language') != 'English'
        or row.get('language_type') != 'Written'
        or row.get('license') not in ('Public Domain', 'CC0')
    ):
        return None
    raw = raw_text if raw_text is not None else pick(row, 'text', 'answer', 'content')
    if not raw:
        return None
    text = normalized(raw)
    if not text:
        return None
    counts = token_counts or {TOKENIZER_ID8: len(tok.encode(text, add_special_tokens=False).ids)}
    lic = row.get('license')
    meta = row.get('metadata') if isinstance(row.get('metadata'), dict) else {}
    url = pick(row, 'url') or pick(meta, 'url') or pick(row, 'origin', 'seed_data')
    source_family = pick(row, 'source_family') or pick(meta, 'source_family')
    topic = pick(row, 'topic') or pick(meta, 'topic')
    split = pick(row, 'split') or pick(meta, 'split')
    rowkey = pick(row, 'identifier', 'id', 'doc_id') or str(rownum)
    origin = f'{path.resolve()}#row={rownum}'
    content_hash = hashlib.sha256(text.encode('utf-8')).hexdigest()
    doc_id = hashlib.sha256(f'{source}\0{path}\0{rowkey}\0{rownum}'.encode()).hexdigest()
    rights = (f'row license={lic}; exact allowlist' if source == 'common_corpus'
              else 'license is not asserted by this record; pending dataset-level rights validation')
    return {'doc_id': doc_id, 'source': source, 'license': lic, 'url_origin': url or origin,
            'rights_note': rights, 'tok_counts': counts, 'utf8_bytes': len(text.encode('utf-8')),
            'raw_sha256': hashlib.sha256(raw.encode('utf-8')).hexdigest(), 'content_hash': content_hash,
            'dedup_cluster': None, 'quality_score': None, 'decontam_status': 'pending',
            'shard_offset': origin, 'source_record_id': rowkey, 'text_normalization': TEXT_NORMALIZATION,
            'split': split, 'source_family': source_family, 'topic': topic, 'teacher_scored': False}

def tokenize_file(source: str, path: Path, output: Path, tok: Tokenizer, batch_size: int) -> dict[str, Any]:
    pf = pq.ParquetFile(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    total = selected = 0
    tokens_by_tokenizer: dict[str, int] = defaultdict(int)
    with output.open('w', encoding='utf-8') as out:
        for batch in pf.iter_batches(batch_size=batch_size):
            cols = batch.to_pylist()
            prepared = []
            for row in cols:
                idx = total
                total += 1
                if source == 'common_corpus' and (row.get('language') != 'English' or row.get('language_type') != 'Written' or row.get('license') not in ('Public Domain', 'CC0')):
                    continue
                raw = pick(row, 'text', 'answer', 'content')
                text = normalized(raw) if raw else ''
                if text:
                    prepared.append((idx, row, raw, text))
            encodings = tok.encode_batch([item[3] for item in prepared], add_special_tokens=False)
            for (idx, row, raw, text), encoding in zip(prepared, encodings):
                counts = {TOKENIZER_ID8: len(encoding.ids)}
                rec = record_for(source, path, idx, {**row, 'text': text}, tok,
                                 token_counts=counts, raw_text=raw)
                if rec is not None:
                    out.write(json.dumps(rec, ensure_ascii=False, separators=(',', ':')) + '\n')
                    selected += 1
                    for tokenizer_id8, count in rec['tok_counts'].items():
                        tokens_by_tokenizer[tokenizer_id8] += count
    return {'source': source, 'path': str(path), 'output': str(output), 'rows': total,
            'selected': selected, 'tok_counts': dict(tokens_by_tokenizer),
            'tokenizer_ids': sorted(tokens_by_tokenizer), 'manifest_schema_version': MANIFEST_SCHEMA_VERSION,
            'tokenizer_sha256': EXPECTED_SHA, 'bytes': path.stat().st_size}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=2048)
    args = ap.parse_args()
    tok = load_tokenizer()
    result = tokenize_file(args.source, args.input, args.output, tok, args.batch_size)
    result['tokenizer_sha256'] = EXPECTED_SHA
    print(json.dumps(result, sort_keys=True))

if __name__ == '__main__':
    main()
