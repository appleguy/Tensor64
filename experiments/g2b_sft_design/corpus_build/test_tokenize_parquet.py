import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from tokenize_current_mix import build_current_mix
from tokenize_parquet import (
    EXPECTED_SHA,
    MANIFEST_SCHEMA_VERSION,
    TOKENIZER,
    TOKENIZER_ID8,
    load_tokenizer,
    normalized,
    record_for,
    tokenize_file,
)


def test_normalization_is_stable_nfc_and_canonicalizes_line_endings():
    assert normalized('  Cafe\u0301\r\n\ttext\r ') == 'Café\n\ttext'


def test_common_corpus_filter_and_provenance():
    tok=Tokenizer.from_file(str(TOKENIZER))
    base={'language':'English','language_type':'Written','license':'CC0','text':' Example  document ', 'identifier':'id-1'}
    row=record_for('common_corpus',Path('/tmp/shard.parquet'),4,base,tok)
    assert row is not None and row['license']=='CC0'
    assert row['content_hash']==hashlib.sha256(b'Example  document').hexdigest()
    assert row['raw_sha256']==hashlib.sha256(b' Example  document ').hexdigest()
    assert row['utf8_bytes']==len('Example  document'.encode('utf-8'))
    assert row['tok_counts'][TOKENIZER_ID8]>0 and row['shard_offset'].endswith('#row=4')
    assert row['teacher_scored'] is False
    assert row['text_normalization'] == 'unicode-nfc-canonical-line-endings-trim-v1'
    assert record_for('common_corpus',Path('/tmp/shard.parquet'),4,{**base,'license':'CC-By'},tok) is None
    assert record_for('common_corpus',Path('/tmp/shard.parquet'),4,{**base,'language_type':'Spoken'},tok) is None


def test_frozen_tokenizer():
    assert hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()==EXPECTED_SHA
    assert load_tokenizer().get_vocab_size() > 0


def test_tokenize_file_writes_fit_corpus_schema(tmp_path):
    source = tmp_path / 'tiny.parquet'
    output = tmp_path / 'tiny.jsonl'
    pq.write_table(pa.Table.from_pylist([
        {'language': 'English', 'language_type': 'Written', 'license': 'CC0',
         'id': 'a', 'text': '  Cafe\u0301  text  ', 'split': 'train',
         'source_family': 'web', 'topic': 'education'},
        {'language': 'French', 'language_type': 'Written', 'license': 'CC0',
         'id': 'b', 'text': 'excluded document'},
    ]), source)

    receipt = tokenize_file('common_corpus', source, output, load_tokenizer(), batch_size=2)
    rows = [json.loads(line) for line in output.read_text().splitlines()]

    assert receipt['manifest_schema_version'] == MANIFEST_SCHEMA_VERSION
    assert receipt['tokenizer_ids'] == [TOKENIZER_ID8]
    assert receipt['tokenizer_sha256'] == EXPECTED_SHA
    assert receipt['rows'] == 2 and receipt['selected'] == 1
    assert rows[0]['tok_counts'][TOKENIZER_ID8] == receipt['tok_counts'][TOKENIZER_ID8]
    assert rows[0]['raw_sha256'] == hashlib.sha256('  Cafe\u0301  text  '.encode()).hexdigest()
    assert rows[0]['content_hash'] == hashlib.sha256('Café  text'.encode()).hexdigest()
    assert rows[0]['utf8_bytes'] == len('Café  text'.encode())
    assert set(rows[0]) >= {
        'doc_id', 'source', 'license', 'url_origin', 'rights_note', 'tok_counts',
        'utf8_bytes', 'raw_sha256', 'content_hash', 'dedup_cluster', 'quality_score',
        'decontam_status', 'shard_offset', 'source_record_id', 'text_normalization',
        'split', 'source_family', 'topic', 'teacher_scored',
    }
    assert rows[0]['split'] == 'train'
    assert rows[0]['source_family'] == 'web'
    assert rows[0]['topic'] == 'education'


def test_current_mix_retokenizes_and_builds_parquet_pointers(tmp_path):
    raw_rows = [{'text': '  P2  one  '}, {'text': 'unused raw row'}, {'text': 'P2 two'}]
    text_path = tmp_path / 'p2.jsonl'
    provenance_path = tmp_path / 'current_p2.jsonl'
    text_path.write_text(''.join(json.dumps(row) + '\n' for row in raw_rows))
    provenance = []
    for i, row in ((1, raw_rows[2]), (0, raw_rows[0])):
        provenance.append({
            'doc_id': f'p2-{i}',
            'source': 'current_p2:test',
            'license': None,
            'rights_note': 'legacy provenance unverified',
            'source_original_sha256': hashlib.sha256(row['text'].encode()).hexdigest(),
            'source_family': 'test-family',
            'topic': 'test-topic',
        })
    provenance_path.write_text(''.join(json.dumps(row) + '\n' for row in provenance))
    parquet_path = tmp_path / 'out' / 'p2.parquet'
    manifest_path = tmp_path / 'manifest' / 'current_p2.jsonl'

    receipt = build_current_mix(text_path, provenance_path, parquet_path, manifest_path, batch_size=1)
    rows = [json.loads(line) for line in manifest_path.read_text().splitlines()]
    parquet_rows = pq.read_table(parquet_path).to_pylist()

    assert receipt['rows'] == 2
    assert receipt['tokenizer_sha256'] == EXPECTED_SHA
    assert len(rows) == len(parquet_rows) == 2
    assert rows[0]['doc_id'] == 'p2-0'
    assert rows[0]['rights_note'] == 'legacy provenance unverified'
    p2_zero = next(item for item in provenance if item['doc_id'] == 'p2-0')
    assert rows[0]['raw_sha256'] == p2_zero['source_original_sha256']
    assert rows[0]['shard_offset'] == f'{parquet_path.resolve()}#row=0'
    assert rows[1]['shard_offset'].endswith('#row=1')
    assert parquet_rows[0]['text'] == raw_rows[0]['text']
    assert all('text' not in row for row in rows)
