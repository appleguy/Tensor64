"""HOST: execute source-bound C prefetch and extracted decode against conversion."""
import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile
import unittest

from engram_expand_v2 import expand_rows

CORE = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/benchmarks/n64/e2e_decoder_v1/e2e_core.c')
HASH = '0e5b62bb4d8f867e289d1e265235869a2b76101d0ac207c27cbd95bd7ea37c0b'

class Reader(unittest.TestCase):
    def test_prefetch_and_decode(self):
        source = CORE.read_text()
        self.assertEqual(hashlib.sha256(CORE.read_bytes()).hexdigest(), HASH)
        start = source.index('                        uint16_t sc_u =')
        end = source.index('\n                    }', start)
        decode = source[start:end]
        wrapper = f'''#include "{CORE}"
void run(const unsigned char *table, float *out) {{
 e_model m = {{0}}; e_state state = {{0}}; e_state *s = &state; m.is_v2 = true;
 m.engram_tables[0] = table; e_engram_prefetch(&m, s, 42, NULL);
 for (int i = 0; i < 1; ++i) {{
 const uint8_t *row = s->engram_prefetch_buf + i * 80;
 {decode}
 }}
 memcpy(out, s->engram_mem, 64 * sizeof(float));
}}
uint32_t idx(void) {{ return e_hash_o2(0, E_VOCAB, 42); }}
'''
        with tempfile.TemporaryDirectory() as tmp:
            src, lib = Path(tmp)/'reader.c', Path(tmp)/'reader.dylib'
            src.write_text(wrapper)
            subprocess.run(['cc', '-std=c11', '-O2', '-ffp-contract=off', '-fno-fast-math', '-shared', str(src), '-lm', '-o', str(lib)], check=True)
            dll = ctypes.CDLL(str(lib)); dll.idx.restype = ctypes.c_uint32
            dll.run.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float)]
            index = dll.idx()
            table = (ctypes.c_uint8 * ((index + 1) * 66))()
            out = (ctypes.c_float * 64)()
            # Unique codes include negatives and zero, and a normal exact scale.
            packed = bytes(range(32)) + b'\x3c\x00'
            row = expand_rows(packed)
            ctypes.memmove(ctypes.addressof(table) + index*66, row, 66)
            dll.run(table, out)
            expected = [((b >> shift) & 15) - 8 for b in packed[:32] for shift in (0, 4)]
            self.assertEqual(list(out), expected)
            # Zero codes with a positive subnormal scale are allowed; C flushes it.
            row = expand_rows(bytes([0x88])*32 + b'\x00\x01')
            ctypes.memmove(ctypes.addressof(table) + index*66, row, 66)
            dll.run(table, out)
            self.assertEqual(bytes(out), bytes(64 * 4))
            # Negative code times flushed positive zero preserves negative zero.
            raw = bytes([255])*64 + b'\x00\x01'
            ctypes.memmove(ctypes.addressof(table) + index*66, raw, 66)
            dll.run(table, out)
            self.assertEqual(ctypes.cast(out, ctypes.POINTER(ctypes.c_uint32))[0], 0x80000000)
            with self.assertRaises(ValueError):
                expand_rows(bytes([0x77])*32 + b'\x00\x01')

if __name__ == '__main__':
    unittest.main()
