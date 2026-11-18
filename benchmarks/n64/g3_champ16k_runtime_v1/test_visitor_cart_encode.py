"""Differential-test cart BPE against the tokenizers library."""
import ctypes as c
import hashlib
import json
import os
import random
import string
import subprocess
import tempfile
from pathlib import Path
from tokenizers import Tokenizer
from benchmarks.n64.generate_tokenizer_asset import bytelevel_decoder
from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import build
from benchmarks.n64.g3_champ16k_runtime_v1.test_visitor_cart_reader import Cart, READ, ROOT, HERE


def audit_tables(dll, cart, doc):
    """Read every stored table entry via the same C reader as the encoder."""
    u32p = c.POINTER(c.c_uint32)
    dll.visitor_cart_byte_id.argtypes = [c.POINTER(Cart), c.c_uint8, u32p]
    dll.visitor_cart_special_id.argtypes = [c.POINTER(Cart), c.c_uint32, u32p]
    dll.visitor_cart_pair.argtypes = [c.POINTER(Cart), c.c_uint32, c.c_uint32, u32p, u32p]
    model = doc['model']
    vocab = model['vocab']
    specials = {row['content'] for row in doc['added_tokens']}
    decoder = bytelevel_decoder()
    value, rank = c.c_uint32(), c.c_uint32()
    piece, length = c.create_string_buffer(4096), c.c_size_t()
    for token, token_id in vocab.items():
        expected = token.encode() if token in specials else bytes(decoder[x] for x in token)
        assert dll.visitor_cart_piece(c.byref(cart), token_id, piece, len(piece), c.byref(length)) == 1
        assert piece.raw[:length.value] == expected, token_id
    for char, byte in decoder.items():
        assert dll.visitor_cart_byte_id(c.byref(cart), byte, c.byref(value)) == 1
        assert value.value == vocab[char], byte
    for index, row in enumerate(doc['added_tokens']):
        assert dll.visitor_cart_special_id(c.byref(cart), index, c.byref(value)) == 1
        assert value.value == row['id'], index
    for index, merge in enumerate(model['merges']):
        a, b = merge.split(' ') if isinstance(merge, str) else merge
        assert dll.visitor_cart_pair(c.byref(cart), vocab[a], vocab[b], c.byref(value), c.byref(rank)) == 1
        assert (value.value, rank.value) == (vocab[a + b], index), index
    print(f'visitor cart table PASS: {len(vocab)} pieces, 256 byte IDs, '
          f'{len(specials)} special IDs, {len(model["merges"])} merge IDs/ranks')


def main():
    path = Path(os.environ.get('T64_TEST_TOKENIZER', ROOT / 'experiments/g2b_tokenizer/p1_v1/tokenizer.json'))
    raw = path.read_bytes()
    tokenizer_sha = hashlib.sha256(raw).hexdigest()
    expected_sha = os.environ.get('T64_TEST_TOKENIZER_SHA256')
    if expected_sha is not None and tokenizer_sha != expected_sha:
        raise ValueError(f'tokenizer SHA-256 mismatch: {tokenizer_sha}')
    doc = json.loads(raw)
    blob = build(doc)
    assert blob == build(doc)
    print(f'tokenizer sha256={tokenizer_sha}; cart bytes={len(blob)} sha256={hashlib.sha256(blob).hexdigest()}')
    tokenizer = Tokenizer.from_str(raw.decode())
    with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as tmp:
        lib = str(Path(tmp) / 'encoder.dylib')
        subprocess.run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC',
                        *(['-DVISITOR_SUPERBPE_HEAP'] if os.environ.get('T64_TEST_SUPERBPE_HEAP') else []),
                        str(HERE/'visitor_cart_reader.c'), str(HERE/'visitor_cart_encode.c'),
                        '-o', lib], check=True)
        dll = c.CDLL(lib)
        dll.visitor_cart_init.argtypes = [c.POINTER(Cart), READ, c.c_void_p, c.c_uint32]
        encode = dll.visitor_cart_encode_superbpe if os.environ.get('T64_TEST_SUPERBPE') else dll.visitor_cart_encode
        encode.argtypes = [c.POINTER(Cart), c.c_char_p, c.c_size_t,
                                                c.POINTER(c.c_uint32), c.c_uint]
        dll.visitor_cart_piece.argtypes = [c.POINTER(Cart), c.c_uint32, c.c_void_p,
                                          c.c_size_t, c.POINTER(c.c_size_t)]
        @READ
        def read(_, off, dst, n):
            if off+n > len(blob): return 0
            c.memmove(dst, blob[off:off+n], n)
            return 1
        cart = Cart()
        assert dll.visitor_cart_init(c.byref(cart), read, None, len(blob))
        audit_tables(dll, cart, doc)
        lines = Path('/Volumes/NVM/Tensor64-Private/working/tokenizer_control_v1/ce-kept-v2/kept.jsonl')
        questions = [json.loads(line)['messages'][0]['content'] for line in lines.open()]
        rng = random.Random(123)
        samples = questions + [''.join(rng.choice(string.printable[:-6]+' \t\n\r')
                                       for _ in range(rng.randint(1,140))) for _ in range(300)]
        samples += [x['content'] for x in doc['added_tokens']]
        samples += ['prefix'+x['content']+' suffix' for x in doc['added_tokens']]
        samples += [x['content']+y['content'] for x in doc['added_tokens'] for y in doc['added_tokens']]
        samples += ["hello  world\n", "can't I're I'M 'll", ' \t\r\n abc', '  ! 123']
        tested=skipped=0
        ids = (c.c_uint32*512)()
        piece = c.create_string_buffer(4096)
        length = c.c_size_t()
        for text in samples:
            if not text.isascii() or not text or len(text)>512 or '\0' in text:
                skipped+=1
                continue
            raw=text.encode('ascii')
            count=encode(c.byref(cart),raw,len(raw),ids,len(ids))
            assert count, repr(text)
            expected=tokenizer.encode(text,add_special_tokens=False).ids
            assert list(ids)[:count]==expected, repr(text)
            result=bytearray()
            for token_id in ids[:count]:
                assert dll.visitor_cart_piece(c.byref(cart),token_id,piece,len(piece),c.byref(length))
                result.extend(piece.raw[:length.value])
            assert result==raw, repr(text)
            tested+=1
        assert encode(c.byref(cart),b'a',1,ids,0)==0
        assert encode(c.byref(cart),b'\xff',1,ids,len(ids))==0
        assert encode(c.byref(cart),b'\0',1,ids,len(ids))==0
        print(f'visitor cart encode/decode PASS: {tested} ASCII inputs, {skipped} skipped')


if __name__=='__main__':
    main()
