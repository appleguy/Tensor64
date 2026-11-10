"""Exercise the actual C reader against a generated tokenizer asset on the host."""
import ctypes as c
import json
import subprocess
import tempfile
from pathlib import Path

from benchmarks.n64.generate_tokenizer_asset import bytelevel_decoder
from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import build

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
READ = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_uint32, c.c_void_p, c.c_size_t)


class Cart(c.Structure):
    _fields_ = [('read', READ), ('opaque', c.c_void_p)] + [(x, c.c_uint32) for x in
        ('size', 'count', 'merges', 'slots', 'byte_off', 'index_off', 'pool_off',
         'hash_off', 'cached_block', 'special_off', 'special_count')] + [('block', c.c_uint8 * 512)]


def main():
    doc = json.loads((ROOT / 'experiments/g2b_tokenizer/p1_v1/tokenizer.json').read_text())
    blob = build(doc)
    with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as tmp:
        lib = str(Path(tmp) / 'reader.dylib')
        subprocess.run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC',
                        str(HERE / 'visitor_cart_reader.c'), '-o', lib], check=True)
        dll = c.CDLL(lib)
        dll.visitor_cart_init.argtypes = [c.POINTER(Cart), READ, c.c_void_p, c.c_uint32]
        dll.visitor_cart_byte_id.argtypes = [c.POINTER(Cart), c.c_uint8, c.POINTER(c.c_uint32)]
        dll.visitor_cart_pair.argtypes = [c.POINTER(Cart), c.c_uint32, c.c_uint32,
                                         c.POINTER(c.c_uint32), c.POINTER(c.c_uint32)]
        dll.visitor_cart_piece.argtypes = [c.POINTER(Cart), c.c_uint32, c.c_void_p,
                                          c.c_size_t, c.POINTER(c.c_size_t)]
        reads = []
        @READ
        def read(_, off, dst, n):
            reads.append((off, n))
            if off + n > len(blob): return 0
            c.memmove(dst, blob[off:off+n], n)
            return 1
        cart = Cart()
        assert dll.visitor_cart_init(c.byref(cart), read, None, len(blob)) == 1
        assert dll.visitor_cart_init(c.byref(Cart()), read, None, 32) == 0
        vocab = doc['model']['vocab']
        decoder = bytelevel_decoder()
        special = {x['content'] for x in doc['added_tokens'] if x['special']}
        out, rank = c.c_uint32(), c.c_uint32()
        for char, byte in decoder.items():
            assert dll.visitor_cart_byte_id(c.byref(cart), byte, c.byref(out)) == 1
            assert out.value == vocab[char]
        buf, length = c.create_string_buffer(4096), c.c_size_t()
        for token, token_id in vocab.items():
            expected = token.encode() if token in special else bytes(decoder[x] for x in token)
            assert dll.visitor_cart_piece(c.byref(cart), token_id, buf, len(buf), c.byref(length)) == 1
            assert buf.raw[:length.value] == expected
        assert not dll.visitor_cart_piece(c.byref(cart), len(vocab), buf, len(buf), c.byref(length))
        for r, merge in enumerate(doc['model']['merges']):
            a, b = merge.split(' ') if isinstance(merge, str) else merge
            assert dll.visitor_cart_pair(c.byref(cart), vocab[a], vocab[b], c.byref(out), c.byref(rank)) == 1
            assert (out.value, rank.value) == (vocab[a+b], r)
        assert dll.visitor_cart_pair(c.byref(cart), len(vocab), 0, c.byref(out), c.byref(rank)) == -1
        keys = {(vocab[a], vocab[b]) for a, b in doc['model']['merges']}
        absent = next((a, b) for a in range(10) for b in range(10) if (a, b) not in keys)
        assert dll.visitor_cart_pair(c.byref(cart), *absent, c.byref(out), c.byref(rank)) == 0
        @READ
        def fail(_, off, dst, n): return 0
        broken = Cart()
        assert not dll.visitor_cart_init(c.byref(broken), fail, None, len(blob))
        for offset, size in reads:
            if cart.hash_off <= offset < cart.special_off:
                assert size == 512 and (offset-cart.hash_off) % 512 == 0
    print('visitor cart C reader PASS (all byte IDs, pieces and merges)')


if __name__ == '__main__':
    main()
