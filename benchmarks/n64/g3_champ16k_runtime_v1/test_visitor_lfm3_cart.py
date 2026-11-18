"""Bounded ASCII cart merge-path audit; never copies private sample text."""
import argparse
import ctypes as c
import hashlib
import itertools
import json
import random
import string
import struct
import subprocess
import tempfile
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from benchmarks.n64.g3_champ16k_runtime_v1.test_visitor_cart_reader import Cart, HERE, READ
from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import build

from benchmarks.n64.g3_champ16k_runtime_v1.visitor_lfm3_cart_layout import (
    MAGIC, SPLIT, build_lfm3, fingerprint,
)

EDGES = ["'RE'VE you'll", "abc!XYZ\r\n/def", "go\tup\n \r\n   right", "12 123 123456789",
         "a  \r\n b\v\f!\n\n", "[]\n///\r\nascii", 'a' * 512]


class Encoder:
    def __init__(self, dll, blob, mode='lfm3_merge_only'):
        self.dll = dll
        self.cart = Cart()
        dll.visitor_cart_init.argtypes = [c.POINTER(Cart), READ, c.c_void_p, c.c_uint32]
        self.encode_fn = getattr(dll, 'visitor_cart_encode_' + mode)
        self.calls = self.bytes = 0
        self.fail_at = None
        self.encode_fn.argtypes = [c.POINTER(Cart), c.c_char_p, c.c_size_t,
                                   c.POINTER(c.c_uint32), c.c_uint]
        self.encode_fn.restype = c.c_uint

        @READ
        def read(_, off, dst, n):
            self.calls += 1
            self.bytes += n
            if self.fail_at is not None and off >= self.fail_at:
                return 0
            if off + n > len(blob):
                return 0
            c.memmove(dst, blob[off:off + n], n)
            return 1

        self.read = read
        assert dll.visitor_cart_init(c.byref(self.cart), read, None, len(blob))
        self.out = (c.c_uint32 * 512)()

    def encode(self, raw, capacity=512):
        self.calls = self.bytes = 0
        n = self.encode_fn(c.byref(self.cart), raw, len(raw), self.out, capacity)
        return list(self.out[:n])


def audit(dll, raw_doc, lines):
    doc = json.loads(raw_doc)
    tokenizer = Tokenizer.from_str(raw_doc.decode())
    model = doc['model']
    if tokenizer.pre_tokenizer.__getstate__() != SPLIT.__getstate__():
        raise ValueError('not the exact tested LFM3 Split')
    if (model.get('ignore_merges') is not True or doc['normalizer'] is not None
            or any(model.get(k) is not None for k in
                   ('dropout', 'unk_token', 'continuing_subword_prefix', 'end_of_word_suffix'))
            or model.get('byte_fallback') or model.get('fuse_unk') or doc.get('truncation')
            or doc.get('padding')):
        raise ValueError('unsupported flags for the LFM3 cart audit')
    blob = build(doc)
    model['ignore_merges'] = False
    fallback = Tokenizer.from_str(json.dumps(doc))
    # Every BPE result for a non-vocabulary span is unchanged by ignore_merges.
    # A vocabulary span needs an exception only when ranked merges would not
    # emit its direct ID. Exclude control literals intercepted before BPE.
    controls = {x['content'] for x in doc['added_tokens']}
    exceptions = sum([t.id for t in fallback.model.tokenize(piece)] != [tid]
                     for piece, tid in model['vocab'].items() if piece not in controls)
    actual = Encoder(dll, blob)
    for raw, cap in ((b'\x00', 512), (b'\xff', 512), (b'a' * 513, 512),
                     (b'', 512), (b'a', 0)):
        assert not actual.encode(raw, cap)
    rng = random.Random(123)
    alph = string.ascii_letters + string.digits + string.punctuation + '    \r\n\t\v\f'
    samples = list(lines) + EDGES + sorted(controls)
    samples += ['pre' + x + ' post' + y for x in sorted(controls) for y in sorted(controls)]
    samples += [''.join(rng.choices(alph, k=rng.randrange(1, 144))) for _ in range(600)]
    result = {'tokenizer_sha256': hashlib.sha256(raw_doc).hexdigest(),
              'asset_sha256': hashlib.sha256(blob).hexdigest(), 'asset_bytes': len(blob),
              'vocab': len(model['vocab']), 'merge_bypass_exception_ids': exceptions,
              'tested': 0, 'skipped_outside_ascii_contract': 0,
              'c_vs_merge_only_mismatches': 0, 'c_vs_actual_tokenizer_mismatches': 0}
    for line in samples:
        if not line or not line.isascii() or '\0' in line or len(line) > 512:
            result['skipped_outside_ascii_contract'] += 1
            continue
        got = actual.encode(line.encode())
        result['tested'] += 1
        result['c_vs_merge_only_mismatches'] += got != fallback.encode(line, add_special_tokens=False).ids
        result['c_vs_actual_tokenizer_mismatches'] += got != tokenizer.encode(line, add_special_tokens=False).ids
    return result


def load_encoder(directory, flags=()):
    so = Path(directory) / 'encoder.so'
    subprocess.run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC', *flags,
                    str(HERE / 'visitor_cart_reader.c'), str(HERE / 'visitor_cart_encode.c'),
                    '-o', str(so)], check=True)
    return c.CDLL(str(so))


def synthetic():
    tokenizer = Tokenizer(models.BPE(ignore_merges=True))
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.pre_tokenizer = SPLIT
    tokenizer.train_from_iterator(['abc  abc!XYZ\n', "I'm I'LL"],
                                  trainers.BpeTrainer(initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                      special_tokens=['<|eos|>'], show_progress=False))
    doc = json.loads(tokenizer.to_str())
    # Existing vocabulary token, but deliberately remove its producing merge.
    assert 'abc' in doc['model']['vocab']
    doc['model']['merges'] = [(a, b) for a, b in doc['model']['merges'] if a + b != 'abc']
    return json.dumps(doc).encode()


def test_merge_path_and_a_missing_whole_piece_lookup():
    with tempfile.TemporaryDirectory() as tmp:
        result = audit(load_encoder(tmp), synthetic(), ['abc'])
    assert result['c_vs_merge_only_mismatches'] == 0
    assert result['c_vs_actual_tokenizer_mismatches'] > 0
    assert result['merge_bypass_exception_ids'] > 0


def parity(dll, raw_doc, lines):
    blob, fallback, exceptions = build_lfm3(raw_doc)
    assert build_lfm3(raw_doc)[0] == blob
    tokenizer = Tokenizer.from_str(raw_doc.decode())
    plain = build(json.loads(raw_doc))
    actual = Encoder(dll, blob, 'lfm3')
    plain_wrong = Encoder(dll, plain, 'lfm3')
    wrong_mode = Encoder(dll, blob)
    merges = Encoder(dll, plain)
    assert not plain_wrong.encode(b'abc') and not wrong_mode.encode(b'abc')
    for raw, cap in ((b'\x00', 512), (b'\xff', 512), (b'a' * 513, 512), (b'', 512), (b'a', 0)):
        assert not actual.encode(raw, cap)
    controls = sorted(x['content'] for x in json.loads(raw_doc)['added_tokens'])
    cases = list(lines) + EDGES + [x.decode() for x in sorted(exceptions)]
    cases += ['pre' + x + ' post' + y for x in controls for y in controls] + controls
    cases += [''.join(chars) for n in (1, 2, 3)
              for chars in itertools.product("aZ1/' \r\n\t\v\f", repeat=n)]
    rng = random.Random(123)
    alph = string.ascii_letters + string.digits + string.punctuation + '    \r\n\t\v\f'
    cases += [''.join(rng.choices(alph, k=rng.randrange(1, 144))) for _ in range(600)]
    result = {'tokenizer_sha256': hashlib.sha256(raw_doc).hexdigest(),
              'vocab': tokenizer.get_vocab_size(), 'asset_sha256': hashlib.sha256(blob).hexdigest(),
              'asset_bytes': len(blob), 'appendix_bytes': len(blob)-len(plain),
              'ascii_exception_records': len(exceptions), 'tested': 0,
              'skipped_outside_ascii_contract': 0, 'mismatches': 0,
              'standalone_exception_witnesses': 0, 'ext_callback_calls': 0,
              'ext_callback_bytes': 0, 'merge_only_callback_calls': 0,
              'merge_only_callback_bytes': 0}
    for raw, tid in exceptions.items():
        if tokenizer.encode(raw.decode(), add_special_tokens=False).ids == [tid]:
            assert fallback.encode(raw.decode(), add_special_tokens=False).ids != [tid]
            assert actual.encode(raw) == [tid]
            result['standalone_exception_witnesses'] += 1
    for text in cases:
        if not text or not text.isascii() or '\0' in text or len(text) > 512:
            result['skipped_outside_ascii_contract'] += 1
            continue
        raw = text.encode()
        got = actual.encode(raw)
        result['tested'] += 1
        result['mismatches'] += got != tokenizer.encode(text, add_special_tokens=False).ids
        result['ext_callback_calls'] += actual.calls
        result['ext_callback_bytes'] += actual.bytes
        merges.encode(raw)
        result['merge_only_callback_calls'] += merges.calls
        result['merge_only_callback_bytes'] += merges.bytes
    return result


def test_exact_bypass_collision_and_transport_failure():
    raw_doc = synthetic()
    blob, _, exceptions = build_lfm3(raw_doc)
    tid = exceptions[b'abc']
    wrong = json.loads(raw_doc)['model']['vocab']['a']
    pos = blob.rfind(MAGIC)
    with tempfile.TemporaryDirectory() as tmp:
        dll = load_encoder(tmp)
        assert parity(dll, raw_doc, ['abc'])['mismatches'] == 0
        # Inject an equal fingerprint with a different piece before the true one.
        rows = list(struct.iter_unpack('>II', blob[pos+12:]))
        rows.insert(rows.index((fingerprint(b'abc'), tid)), (fingerprint(b'abc'), wrong))
        prefix = blob[:pos+8] + struct.pack('>I', len(rows))
        colliding = prefix + b''.join(struct.pack('>II', *r) for r in rows)
        assert Encoder(dll, colliding, 'lfm3').encode(b'abc') == [tid]
        rows.remove((fingerprint(b'abc'), tid))
        only_wrong = blob[:pos+8] + struct.pack('>I', len(rows))
        only_wrong += b''.join(struct.pack('>II', *r) for r in rows)
        assert Encoder(dll, only_wrong, 'lfm3').encode(b'abc') == Encoder(dll, blob[:pos]).encode(b'abc')
        broken = Encoder(dll, blob, 'lfm3')
        broken.fail_at = pos + 12
        assert not broken.encode(b'abc')
        assert not Encoder(dll, blob[:-1], 'lfm3').encode(b'abc')


def main():
    from codesign.rdram_placer.tokenizer_cart_asset import heldout_lines

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--heldout-dir', type=Path, required=True)
    parser.add_argument('tokenizer', nargs='+', type=Path)
    parser.add_argument('--parity', action='store_true')
    args = parser.parse_args()
    lines = heldout_lines(args.heldout_dir, 1000)
    with tempfile.TemporaryDirectory() as tmp:
        dll = load_encoder(tmp)
        run = parity if args.parity else audit
        results = [run(dll, path.read_bytes(), lines) for path in args.tokenizer]
    if args.parity:
        print(json.dumps({'evidence_class': 'HOST_CART_ASCII_ID_PARITY', 'results': results},
                         indent=2, sort_keys=True))
        return int(any(r['mismatches'] for r in results))
    print(json.dumps({'evidence_class': 'HOST_CART_MERGE_DIAGNOSTIC_ONLY', 'results': results},
                     indent=2, sort_keys=True))
    return int(any(r['c_vs_merge_only_mismatches'] for r in results))


if __name__ == '__main__':
    raise SystemExit(main())
