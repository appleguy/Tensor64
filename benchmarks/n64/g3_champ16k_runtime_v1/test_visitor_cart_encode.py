"""Differential-test cart BPE against the tokenizers library."""
import ctypes as c
import json
import os
import random
import string
import subprocess
import tempfile
from pathlib import Path
from tokenizers import Tokenizer
from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import build
from benchmarks.n64.g3_champ16k_runtime_v1.test_visitor_cart_reader import Cart, READ, ROOT, HERE


def main():
    path = Path(os.environ.get('T64_TEST_TOKENIZER', ROOT / 'experiments/g2b_tokenizer/p1_v1/tokenizer.json'))
    doc = json.loads(path.read_text())
    blob = build(doc)
    tokenizer = Tokenizer.from_file(str(path))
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
