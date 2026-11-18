"""Host verification of the SC64 asset, including every vocabulary entry."""
import json
import struct
from pathlib import Path

from benchmarks.n64.generate_tokenizer_asset import bytelevel_decoder
from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import (
    BLOCK, EMPTY, HEADER, MAGIC, RECORD, build, pair_hash,
)


def test_cart_layout():
    root = Path(__file__).resolve().parents[3]
    doc = json.loads((root / 'experiments/g2b_tokenizer/p1_v1/tokenizer.json').read_text())
    blob = build(doc)
    magic, count, nmerge, slots, byte_off, index_off, pool_off, hash_off = HEADER.unpack_from(blob)
    assert magic == MAGIC and count == len(doc['model']['vocab'])
    assert slots & (slots - 1) == 0 and hash_off % BLOCK == 0
    assert len(blob) == hash_off + slots * RECORD.size + 4 + 4 * len(doc['added_tokens'])
    vocab = doc['model']['vocab']
    decoder = bytelevel_decoder()
    special = {x['content'] for x in doc['added_tokens'] if x['special']}
    for token, token_id in vocab.items():
        offset, length = struct.unpack_from('>II', blob, index_off + 8 * token_id)
        expected = token.encode() if token in special else bytes(decoder[c] for c in token)
        assert blob[pool_off + offset:pool_off + offset + length] == expected
    for character, value in decoder.items():
        assert struct.unpack_from('>I', blob, byte_off + 4 * value)[0] == vocab[character]
    assert nmerge == len(doc['model']['merges'])
    for rank, merge in enumerate(doc['model']['merges']):
        a, b = merge.split(' ') if isinstance(merge, str) else merge
        slot = pair_hash(vocab[a], vocab[b]) & (slots - 1)
        for _ in range(slots):
            record = RECORD.unpack_from(blob, hash_off + slot * RECORD.size)
            assert record[0] != EMPTY
            if record[:2] == (vocab[a], vocab[b]):
                assert record[2:] == (vocab[a + b], rank)
                break
            slot = (slot + 1) & (slots - 1)
        else:
            raise AssertionError('hash table is full')


def test_falcon_fixture_only_allows_missing_invalid_utf8_bytes():
    import pytest

    decoder = bytelevel_decoder()
    for byte in (0xc0, 0xf5, 0x80, 0x00, 0xf4):
        vocab = {key: i for i, (key, v) in enumerate(
            (item for item in decoder.items() if item[1] != byte)
        )}
        doc = {'model': {'type': 'BPE', 'vocab': vocab, 'merges': []},
               'decoder': {'type': 'ByteLevel'}}
        with pytest.raises(ValueError, match='missing ByteLevel'):
            build(doc)
        if byte in (0xc0, 0xf5):
            blob = build(doc, falcon_utf8_fixture=True)
            assert struct.unpack_from('>I', blob, HEADER.size + byte * 4) == (EMPTY,)
        else:
            with pytest.raises(ValueError, match='missing ByteLevel'):
                build(doc, falcon_utf8_fixture=True)


def test_falcon_fixture_does_not_enable_added_literals_for_existing_visitors():
    import pytest

    vocab = {key: i for i, key in enumerate(bytelevel_decoder())}
    literal = r'\boxed'
    vocab[literal] = len(vocab)
    token = {'content': literal, 'id': vocab[literal], 'special': False}
    doc = {'model': {'type': 'BPE', 'vocab': vocab, 'merges': []},
           'decoder': {'type': 'ByteLevel'}, 'added_tokens': [token]}
    with pytest.raises(ValueError, match='unsupported added-token'):
        build(doc)
    blob = build(doc, falcon_utf8_fixture=True)
    assert struct.unpack_from('>2I', blob, len(blob) - 8) == (1, token['id'])
    token['lstrip'] = True
    with pytest.raises(ValueError, match='unsupported added-token'):
        build(doc, falcon_utf8_fixture=True)
