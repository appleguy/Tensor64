import unittest, numpy as np, fp32 as f, body_attn as b
F = np.float32

class T(unittest.TestCase):
    def test_expf_basics(self):
        e = f.expf(np.array([0, -90, 100, 1], F))
        self.assertEqual(float(e[0]), 1.0); self.assertEqual(float(e[1]), 0.0)
        self.assertEqual(float(e[2]), float(f.expf(np.array([87], F))[0])); self.assertAlmostEqual(float(e[3]), np.e, places=5)

    def test_seq_sum_is_left_to_right(self):
        x = np.array([1e8, 1, -1e8, 1] * 4, F)
        ref = F(0)
        for v in x: ref = F(ref + v)
        self.assertEqual(f.seq_sum(x), ref)

    def test_kv_layout_and_rollover(self):
        kv = b.KV(); rng = np.random.default_rng(3)
        data = {p: (rng.normal(size=128).astype(F), rng.normal(size=128).astype(F)) for p in (0, 7, 8, 127, 128, 255)}
        for p, (k, v) in data.items(): kv.store(k, v, p)
        for p, (k, v) in data.items():
            for h in range(2):
                kk = k[h * 64:(h + 1) * 64]; sc = F(max(np.abs(kk).max(), F(1e-8)) / F(127))
                want = np.clip(np.rint(kk * F(F(1) / sc)), -127, 127)
                self.assertTrue((kv.keys(h, 256)[p] == want).all()); self.assertEqual(kv.ks[h, p], sc)
        self.assertEqual(int(kv.kc[0, ((255 >> 3) * 64 + 5) * 8 + 7]), int(kv.keys(0, 256)[255, 5]))

    def test_rope_identity_at_zero_angle(self):
        cos = np.ones((4, 32), F); sin = np.zeros((4, 32), F); x = np.arange(512, dtype=F)
        np.testing.assert_array_equal(b.rope(x, 8, 2, cos, sin), x)
        sin[1] = 1; cos[1] = 0; y = b.rope(np.arange(64, dtype=F), 1, 1, cos, sin)   # 90 degrees: (a,b)->(-b,a)
        np.testing.assert_array_equal(y[:32], -np.arange(32, 64, dtype=F)); np.testing.assert_array_equal(y[32:], np.arange(32, dtype=F))

    def test_attention_single_key_returns_scaled_value(self):
        kv = b.KV(); k = np.ones(128, F); v = np.linspace(-1, 1, 128).astype(F); kv.store(k, v, 0)
        out = b.attend(np.ones(512, F), kv, 0)       # one key: softmax weight 1 -> weight quant 32767 -> ~V (int8 error only)
        self.assertLess(float(np.abs(out.reshape(8, 64)[0] - v[:64]).max()), 0.01)

    def test_weight_quant_rounding_half_even(self):
        c = np.clip(np.rint(np.array([0.5, 1.5, 2.5, -0.4], F)), 0, 32767)
        self.assertEqual(list(c), [0, 2, 2, 0])

if __name__ == '__main__': unittest.main()
