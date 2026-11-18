"""Host parity against the exact LFM3 reference on valid bounded UTF-8."""
import argparse
import hashlib
import itertools
import json
import random
import tempfile
from pathlib import Path

import pytest

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from benchmarks.n64.g3_champ16k_runtime_v1.test_visitor_lfm3_cart import Encoder, load_encoder
from benchmarks.n64.g3_champ16k_runtime_v1.visitor_lfm3_cart_layout import SPLIT, build_lfm3

EDGES = (
    "¿Qué tal? Café café", "你好世界。東京\u3000서울", "مرحبا ١٢٣٤", "Ⅸ²१１4",
    "'ſtart 'LL'est", "\r\n\u2003\u00a0é\u2028🙂", "👩‍🚀🏳️‍🌈", "कैसे‍हैं?",
    "é" * 256, "a" * 508 + "𐐀",
)
INVALID = (b'\xc0\xaf', b'\xe0\x80\xaf', b'\xf0\x80\x80\xaf', b'\xed\xa0\x80',
           b'\xf4\x90\x80\x80', b'\x80', b'\xe2\x82', b'A\0B',
           b'\xc3(', 'é'.encode() * 256 + b'a')


def cases(doc):
    yield from EDGES
    alphabet = ("a", "'", "ſ", "漢", "é", "𐐀", "Ⅲ", "١", "🙂", "́", "\u00a0", "\u2003",
                " ", "\r", "\n")
    for size in (1, 2, 3):
        yield from map("".join, itertools.product(alphabet, repeat=size))
    controls = sorted(x['content'] for x in doc['added_tokens'])
    for control in controls:
        yield "你好" + control + "👩‍🚀 café"
    rng = random.Random(640)
    # Also cross boundaries with supplementary/unassigned scalars beyond
    # the hand-picked script and regex-branch examples.
    for _ in range(400):
        pool = alphabet + tuple(chr(c) for c in (rng.randrange(1, 0x110000) for _ in range(20))
                                if not 0xd800 <= c <= 0xdfff)
        yield "".join(rng.choices(pool, k=rng.randrange(1, 48)))


def audit(dll, raw):
    blob, _, exceptions = build_lfm3(raw)
    model = Tokenizer.from_str(raw.decode())
    encoder = Encoder(dll, blob, 'lfm3')
    for sample in INVALID:
        assert not encoder.encode(sample)
    mismatches = []
    calls = total = 0
    for text in cases(json.loads(raw)):
        want = model.encode(text, add_special_tokens=False).ids
        got = encoder.encode(text.encode())
        assert want, repr(text)
        total += 1
        calls += encoder.calls
        if want != got:
            mismatches.append({'utf8_hex': text.encode().hex(), 'expect': want, 'got': got})
    return {'tokenizer_sha256': hashlib.sha256(raw).hexdigest(),
            'asset_sha256': hashlib.sha256(blob).hexdigest(), 'vocab': model.get_vocab_size(),
            'tested': total, 'mismatches': len(mismatches), 'first_mismatches': mismatches[:3],
            'valid_non_ascii_exception_ids': sum(not raw.isascii() for raw in exceptions),
            'logical_callbacks': calls, 'invalid_or_too_long_rejected': len(INVALID)}


@pytest.mark.parametrize("page", [128, 512])
def test_unicode_piece_bypass_and_canonical_utf8(page):
    model = Tokenizer(models.BPE(ignore_merges=True))
    model.decoder, model.pre_tokenizer = decoders.ByteLevel(), SPLIT
    model.train_from_iterator(['éa éa éa 日本 Ⅲ\u2003', 'a🙂'],
                              trainers.BpeTrainer(initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                  special_tokens=['<|eos|>'], show_progress=False))
    doc = json.loads(model.to_str())
    # Make éa a legitimate non-ASCII whole-piece-only token.
    piece = SPLIT.pre_tokenize_str('éa')[0][0]
    assert piece in doc['model']['vocab']
    doc['model']['merges'] = [(a, b) for a, b in doc['model']['merges'] if a+b != piece]
    raw = json.dumps(doc).encode()
    blob, _, exceptions = build_lfm3(raw)
    assert exceptions['éa'.encode()] == doc['model']['vocab'][piece]
    with tempfile.TemporaryDirectory() as tmp:
        dll = load_encoder(tmp, ['-DVISITOR_LFM3_UTF8=1', f'-DVISITOR_CART_HASH_PAGE_BYTES={page}'])
        result = audit(dll, raw)
        assert not result['mismatches'], result['first_mismatches']
        enc = Encoder(dll, blob, 'lfm3')
        assert enc.encode('éa'.encode()) == [exceptions['éa'.encode()]]
        assert not enc.encode('éa'.encode(), capacity=0)
    with tempfile.TemporaryDirectory() as tmp:
        assert not Encoder(load_encoder(tmp), blob, 'lfm3').encode('éa'.encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizers', type=Path, nargs='+')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        dll = load_encoder(tmp, ['-DVISITOR_LFM3_UTF8=1'])
        results = [audit(dll, path.read_bytes()) for path in args.tokenizers]
    print(json.dumps({'evidence_class': 'HOST_CART_BOUNDED_UTF8_ID_PARITY',
                      'results': results}, indent=2, sort_keys=True))
    return int(any(r['mismatches'] for r in results))


if __name__ == '__main__':
    raise SystemExit(main())
