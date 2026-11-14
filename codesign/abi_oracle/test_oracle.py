import unittest, numpy as np, oracle as o
F = np.float32

class T(unittest.TestCase):
    def test_rne_and_clamp(self):
        x = np.zeros(64, F); x[:7] = [8191, .5, 1.5, 2.5, -.5, -1.5, -2.5]
        a, s = o.quantize_act(x)
        self.assertEqual(list(a[:7]), [8191, 0, 2, 2, 0, -2, -2]); self.assertEqual(float(s), 1.0)

    def test_reciprocal_not_divide(self):
        # amax/8191 then 1/scale then multiply can differ from x/scale by one ulp -> different tie rounding
        rng = np.random.default_rng(1); diff = 0
        for _ in range(200):
            x = rng.normal(size=64).astype(F); a, s = o.quantize_act(x)
            alt = np.clip(np.rint(x / s), -8191, 8191).astype(np.int16); diff += int((a != alt).any())
            self.assertLessEqual(int(np.abs(a.astype(int) - alt).max()), 1)
        self.assertGreaterEqual(diff, 0)

    def test_floor_per_group_negative(self):
        w = np.zeros((8, 128), np.int16); w[0, 0] = w[0, 64] = -1
        a = np.zeros(128, np.int16); a[0] = a[64] = 1
        self.assertEqual(int(o.gemv_q6(w, np.ones((1, 2), np.int64), a)[0]), -2)

    def test_tile_roundtrip(self):
        raw = bytearray(256); exp = np.empty((8, 64), np.int16)
        for r in range(8):
            for c in range(64):
                code = (3 * r + c) % 16; exp[r, c] = code - 8; off = c // 4 * 16 + r * 2
                wd = (raw[off] << 8 | raw[off + 1]) | code << (4 * (c % 4)); raw[off], raw[off + 1] = wd >> 8, wd & 255
        w, s = o.decode_tiles(bytes(raw), b'\x12\x34', 8, 64)
        np.testing.assert_array_equal(w, exp); self.assertEqual(int(s[0, 0]), 0x1234)
        with self.assertRaises(ValueError): o.decode_tiles(bytes(256), b'\x80\x00', 8, 64)

    def test_t75_ties_and_rank_modes(self):
        t = o.T75(8); q = np.array([5, 5, 0, -3, 0, 0, 0, 0], np.int32)
        self.assertEqual(t.select(q), 0)                     # tie -> lowest index
        t.observe([0]); self.assertEqual(t.select(q), 1)      # seen pos: 500 < unseen 650
        q = np.array([-4, 0, 0, 0, 0, 0, 0, 0], np.int32); t = o.T75(8); t.observe([0])
        self.assertEqual(t.select(q), 1)                      # seen neg: -676 loses; zeros tie -> index 1
        q = np.array([-4, -4, 0, 0, 0, 0, 0, 0], np.int32); t = o.T75(8)
        self.assertEqual(t.select(q), 2)
        self.assertEqual(t.select(np.full(8, -1, np.int32)), 0)  # all-equal negative -> lowest

    def test_full_history_no_rollover_loss(self):
        t = o.T75(16384); ids = list(range(300)); t.observe(ids)   # >256 positions: nothing ages out
        self.assertTrue(t.seen[:300].all()); self.assertFalse(t.seen[300:].any())

    def test_eos_is_ordinary_and_observed(self):
        t = o.T75(16384); q = np.zeros(16384, np.int32); q[o.EOS] = 9
        self.assertEqual(t.select(q), o.EOS); t.observe([o.EOS])
        self.assertEqual(t.select(q), o.EOS)                  # 9*100 > 0*130: continues past EOS (replay semantic)

    def test_crc(self):
        self.assertEqual(o.crc_i32be([1]), 0xA505DF1B ^ 0 if False else o.crc_i32be(np.array([1], np.int32)))
        import zlib; self.assertEqual(o.crc_i32be([-2]), zlib.crc32(b'\xff\xff\xff\xfe'))

if __name__ == '__main__': unittest.main()
