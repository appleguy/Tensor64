"""Build a SHA-bound LFM3 cart asset; appendix adds the whole-piece BPE bypass."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

from tokenizers import Regex, Tokenizer, pre_tokenizers

from benchmarks.n64.generate_tokenizer_asset import bytelevel_decoder
from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import build

MAGIC = b'T64LFM31'
PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
           r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
SPLIT = pre_tokenizers.Sequence([
    pre_tokenizers.Split(Regex(PATTERN), behavior='isolated'),
    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
])


def fingerprint(piece):
    h = 2166136261
    for x in piece:
        h = ((h ^ x) * 16777619) & 0xffffffff
    return h


def build_lfm3(raw_doc):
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
        raise ValueError('unsupported flags for LFM3 cart encoding')
    base = build(doc)
    model['ignore_merges'] = False
    fallback = Tokenizer.from_str(json.dumps(doc))
    # ignore_merges changes only a whole vocabulary piece submitted to BPE.
    # Added control literals are intercepted before reaching BPE.
    controls = {x['content'] for x in doc['added_tokens']}
    decoder = bytelevel_decoder()
    exceptions = {}
    for piece, tid in model['vocab'].items():
        if piece in controls or [t.id for t in fallback.model.tokenize(piece)] == [tid]:
            continue
        raw = bytes(decoder[c] for c in piece)
        try:
            raw.decode('utf-8')
        except UnicodeDecodeError:
            continue  # a whole Split span cannot be a partial scalar
        if 1 <= len(raw) <= 512 and b'\0' not in raw:
            exceptions[raw] = tid
    records = sorted((fingerprint(raw), tid) for raw, tid in exceptions.items())
    appendix = MAGIC + struct.pack('>I', len(records))
    appendix += b''.join(struct.pack('>II', key, tid) for key, tid in records)
    return base + appendix, fallback, exceptions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--tokenizer-sha256', required=True)
    args = parser.parse_args()
    raw = args.tokenizer.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.tokenizer_sha256:
        raise SystemExit('tokenizer SHA-256 mismatch')
    blob, _, _ = build_lfm3(raw)
    with args.out.open('xb') as f:
        f.write(blob)
    print(hashlib.sha256(blob).hexdigest())


if __name__ == '__main__':
    main()
