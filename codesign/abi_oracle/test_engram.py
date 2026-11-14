import unittest, numpy as np, engram as e
F = np.float32

class T(unittest.TestCase):
    def test_hash_range_and_wraparound(self):
        for j in range(8):
            for t in ((0, 0, 0), (16383, 16383, 16383), (16384, 16384, 6)):
                idx = e.row_index(j, *t); self.assertTrue(0 <= idx < (e.ROWS_O2 if j < 4 else e.ROWS_O3))
        # uint32 wrap: independent big-int evaluation, mask only at the end of each multiply
        m = e.MULT2[0]; h = ((5 * m[0]) % 2**32) ^ ((9 * m[1]) % 2**32); h ^= h >> 15; h = h * m[2] % 2**32; h ^= h >> 13
        self.assertEqual(e.row_index(0, 0, 5, 9), h % e.ROWS_O2)

    def test_bank_offsets_sector_layout(self):
        self.assertEqual(e.bank_offset(0, 0), 0); self.assertEqual(e.bank_offset(0, 15), 512); self.assertEqual(e.bank_offset(0, 16), 512 + 34)
        self.assertEqual(e.bank_offset(4, 0), 4 * e.SECT_O2 * 512)
        self.assertEqual((4 * e.SECT_O2 + 4 * e.SECT_O3) * 512, 838876 * 512)   # total = 429,504,512 bytes

    def test_fp16_exact_incl_subnormal_and_nibbles(self):
        self.assertEqual(float(e.fp16(0x3C00)), 1.0); self.assertEqual(float(e.fp16(0x0001)), 2.0 ** -24); self.assertEqual(float(e.fp16(0x8000)), 0.0)
        row = bytes([0x08, 0xF0] + [0x88] * 30) + b'\x3c\x00'    # hi nibble even element: 0->-8, 8->0 ; F->7, 0->-8
        d = e.decode_row(row); self.assertEqual(list(d[:4]), [-8, 0, 7, -8])

    def test_stage_zero_gate_path_is_finite_and_deterministic(self):
        class S: pass
        st = S(); st.bank = np.zeros(838876 * 512, np.uint8); st.bank[:] = 0x88
        for j in range(8): pass
        st.kv = (np.ones((1024, 512), np.int16), np.ones((128, 8), np.int64)); st.h_norm = np.ones(512, F); st.k_norm = np.ones(512, F)
        x = np.linspace(-1, 1, 512).astype(F)
        a = e.engram_stage(x, 3, (st, [1, 2, 3, 4])); b = e.engram_stage(x, 3, (st, [1, 2, 3, 4]))
        np.testing.assert_array_equal(a, b); self.assertTrue(np.isfinite(a).all())

if __name__ == '__main__': unittest.main()
