import hashlib
from pathlib import Path
from tokenizers import Tokenizer
from tokenize_parquet import EXPECTED_SHA, TOKENIZER, normalized, record_for


def test_normalization_is_stable_nfc_and_whitespace():
    assert normalized('  Cafe\u0301\n\ttext ') == 'Café text'


def test_common_corpus_filter_and_provenance():
    tok=Tokenizer.from_file(str(TOKENIZER))
    base={'language':'English','language_type':'Written','license':'CC0','text':' Example  document ', 'identifier':'id-1'}
    row=record_for('common_corpus',Path('/tmp/shard.parquet'),4,base,tok)
    assert row is not None and row['license']=='CC0'
    assert row['text']=='Example document'
    assert row['content_hash']==hashlib.sha256(b'Example document').hexdigest()
    assert row['d640_tokens']>0 and row['shard_offset'].endswith('#row=4')
    assert record_for('common_corpus',Path('/tmp/shard.parquet'),4,{**base,'license':'CC-By'},tok) is None
    assert record_for('common_corpus',Path('/tmp/shard.parquet'),4,{**base,'language_type':'Spoken'},tok) is None


def test_frozen_tokenizer():
    assert hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()==EXPECTED_SHA
