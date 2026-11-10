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
