#!/usr/bin/env python3
"""Stream parquet documents into a D640-tokenized, provenance-rich JSONL manifest.

The input parquet remains the training-text store: each record carries its exact
file and row location. Token counts exclude tokenizer special tokens.
"""
from __future__ import annotations
import argparse, hashlib, json, unicodedata
from pathlib import Path
from typing import Any
import pyarrow.parquet as pq
from tokenizers import Tokenizer

TOKENIZER = Path('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json')
EXPECTED_SHA = '27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611'
NORMALIZATION_VERSION = 'unicode-nfc-canonical-line-endings-trim-v1'

def normalized(text: str) -> str:
    return unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n')).strip()

def pick(row: dict[str, Any], *names: str) -> str | None:
    for name in names:
        value = row.get(name)
        if isinstance(value, str) and value.strip():
            return value
    return None

def record_for(source: str, path: Path, rownum: int, row: dict[str, Any], tok: Tokenizer, token_count: int | None = None) -> dict[str, Any] | None:
    if source == 'common_corpus':
        if row.get('language') != 'English' or row.get('language_type') != 'Written' or row.get('license') not in ('Public Domain', 'CC0'):
            return None
    text = pick(row, 'text', 'answer', 'content')
    if not text:
        return None
    text = normalized(text)
    if not text:
        return None
    count = token_count if token_count is not None else len(tok.encode(text, add_special_tokens=False).ids)
    lic = row.get('license')
    meta = row.get('metadata') if isinstance(row.get('metadata'), dict) else {}
    url = pick(row, 'url') or pick(meta, 'url') or pick(row, 'origin', 'seed_data')
    rowkey = pick(row, 'identifier', 'id', 'doc_id') or str(rownum)
    origin = f'{path.resolve()}#row={rownum}'
    content_hash = hashlib.sha256(text.encode('utf-8')).hexdigest()
    doc_id = hashlib.sha256(f'{source}\0{path}\0{rowkey}\0{rownum}'.encode()).hexdigest()
    rights = (f'row license={lic}; exact allowlist' if source == 'common_corpus'
              else 'license is not asserted by this record; pending dataset-level rights validation')
    return {'doc_id': doc_id, 'source': source, 'license': lic, 'url_origin': url or origin,
            'rights_note': rights, 'd640_tokens': count, 'content_hash': content_hash,
            'dedup_cluster': None, 'quality_score': None, 'decontam_status': 'pending',
            'shard_offset': origin, 'source_record_id': rowkey, 'text_normalization': NORMALIZATION_VERSION}

def tokenize_file(source: str, path: Path, output: Path, tok: Tokenizer, batch_size: int) -> dict[str, Any]:
    pf = pq.ParquetFile(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    total = selected = tokens = 0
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
                    prepared.append((idx, row, text))
            encodings = tok.encode_batch([item[2] for item in prepared], add_special_tokens=False)
            for (idx, row, text), encoding in zip(prepared, encodings):
                rec = record_for(source, path, idx, {**row, 'text': text}, tok, token_count=len(encoding.ids))
                if rec is not None:
                    out.write(json.dumps(rec, ensure_ascii=False, separators=(',', ':')) + '\n')
                    selected += 1
                    tokens += rec['d640_tokens']
    return {'source': source, 'path': str(path), 'output': str(output), 'rows': total,
            'selected': selected, 'd640_tokens': tokens, 'bytes': path.stat().st_size}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=2048)
    args = ap.parse_args()
    data = TOKENIZER.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != EXPECTED_SHA:
        raise SystemExit(f'frozen tokenizer SHA mismatch: {sha}')
    tok = Tokenizer.from_file(str(TOKENIZER))
    result = tokenize_file(args.source, args.input, args.output, tok, args.batch_size)
    result['tokenizer_sha256'] = sha
    print(json.dumps(result, sort_keys=True))

if __name__ == '__main__':
    main()
