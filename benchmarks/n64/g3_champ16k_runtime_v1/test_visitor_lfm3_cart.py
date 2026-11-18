"""Bounded ASCII cart merge-path audit; never copies private sample text."""
import argparse
import ctypes as c
import hashlib
import json
import random
import string
import subprocess
import tempfile
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from benchmarks.n64.g3_champ16k_runtime_v1.test_visitor_cart_reader import Cart, HERE, READ
from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import build

PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
           r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
SPLIT = pre_tokenizers.Sequence([
    pre_tokenizers.Split(Regex(PATTERN), behavior='isolated'),
    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
])
EDGES = ["'RE'VE you'll", "abc!XYZ\r\n/def", "go\tup\n \r\n   right", "12 123 123456789",
         "a  \r\n b\v\f!\n\n", "[]\n///\r\nascii", 'a' * 512]


class Encoder:
    def __init__(self, dll, blob):
        self.dll = dll
        self.cart = Cart()
        dll.visitor_cart_init.argtypes = [c.POINTER(Cart), READ, c.c_void_p, c.c_uint32]
        self.encode_fn = dll.visitor_cart_encode_lfm3_merge_only
        self.encode_fn.argtypes = [c.POINTER(Cart), c.c_char_p, c.c_size_t,
                                   c.POINTER(c.c_uint32), c.c_uint]
        self.encode_fn.restype = c.c_uint

        @READ
        def read(_, off, dst, n):
            if off + n > len(blob):
                return 0
            c.memmove(dst, blob[off:off + n], n)
            return 1

        self.read = read
        assert dll.visitor_cart_init(c.byref(self.cart), read, None, len(blob))
        self.out = (c.c_uint32 * 512)()

    def encode(self, raw, capacity=512):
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


def load_encoder(directory):
    so = Path(directory) / 'encoder.so'
    subprocess.run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC',
                    str(HERE / 'visitor_cart_reader.c'), str(HERE / 'visitor_cart_encode.c'),
                    '-o', str(so)], check=True)
    return c.CDLL(str(so))


def test_merge_path_and_a_missing_whole_piece_lookup():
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
    with tempfile.TemporaryDirectory() as tmp:
        result = audit(load_encoder(tmp), json.dumps(doc).encode(), ['abc'])
    assert result['c_vs_merge_only_mismatches'] == 0
    assert result['c_vs_actual_tokenizer_mismatches'] > 0
    assert result['merge_bypass_exception_ids'] > 0


def main():
    from codesign.rdram_placer.tokenizer_cart_asset import heldout_lines

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--heldout-dir', type=Path, required=True)
    parser.add_argument('tokenizer', nargs='+', type=Path)
    args = parser.parse_args()
    lines = heldout_lines(args.heldout_dir, 1000)
    with tempfile.TemporaryDirectory() as tmp:
        dll = load_encoder(tmp)
        results = [audit(dll, path.read_bytes(), lines) for path in args.tokenizer]
    print(json.dumps({'evidence_class': 'HOST_CART_MERGE_DIAGNOSTIC_ONLY', 'results': results},
                     indent=2, sort_keys=True))
    return int(any(r['c_vs_merge_only_mismatches'] for r in results))


if __name__ == '__main__':
    raise SystemExit(main())
