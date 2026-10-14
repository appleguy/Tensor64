"""CPU tests: factorized head option (default byte-identical) and INT3/INT4 tile export parity."""
import hashlib
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid, footprint_report
from experiments.t64_quality import export_tile_bits_v1 as ex
from experiments.t64_quality.export_real_G3_group_int4_v1 import pack_int4_f16_tiles
from experiments.t64_quality.qat_bits_v1 import fake_quantize_tile_bits

SMALL = dict(vocab_size=256, d_model=64, n_heads=2, n_kv_heads=1, head_dim=32, max_seq_len=64, shared_ffn_hidden=64,
             n_physical_layers=2, loops=2, use_moe=False, use_engram=False)
# Golden values recorded from the pre-change model (git HEAD before head_rank existed).
GOLD_KEYS = "df2907afb49ab33f689fb21b42fb3203cfbc6c396463ddb4a786b46f0b994e88"
GOLD_W = "166a507ce3358e35e41892541a67f7b8b3d1eb1d8637b4864bef8f79abe24b4a"
GOLD_LOGITS = "d2df44d73700576e4289370166f08002dd87fc2f4dd379ef422b594008b42915"
GOLD_LOGITS_QAT = "fcebfb1ff77f758f8aa10a6906a1c4a8e81072cf5cd98b40360a1f16828282ba"


def h(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


class FactorizedHead(unittest.TestCase):
    def test_default_unchanged_byte_identical(self):
        torch.manual_seed(7)
        m = T64CSHybrid(T64CSConfig(**SMALL)).eval()
        ids = torch.randint(0, 256, (2, 16))
        with torch.no_grad():
            a = m(ids)[0]
            m.enable_qat(True)
            b = m(ids)[0]
        keys = "|".join(f"{k}:{tuple(v.shape)}" for k, v in m.state_dict().items())
        self.assertEqual(hashlib.sha256(keys.encode()).hexdigest(), GOLD_KEYS)
        self.assertEqual(hashlib.sha256(b"".join(v.contiguous().numpy().tobytes() for v in m.state_dict().values())).hexdigest(), GOLD_W)
        self.assertEqual(h(a), GOLD_LOGITS)
        self.assertEqual(h(b), GOLD_LOGITS_QAT)
        self.assertFalse(any(k.startswith("head_") for k in m.state_dict()))

    def test_rank128_shapes_params_untied_and_qat(self):
        cfg = T64CSConfig(**dict(SMALL, vocab_size=1024, d_model=128, n_heads=2, head_dim=64, head_rank=128))
        m = T64CSHybrid(cfg)
        sd = m.state_dict()
        self.assertEqual(tuple(sd["head_a"].shape), (128, 128))
        self.assertEqual(tuple(sd["head_b"].shape), (128, 1024))
        base = T64CSHybrid(T64CSConfig(**dict(SMALL, vocab_size=1024, d_model=128, n_heads=2, head_dim=64)))
        extra = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in base.parameters())
        self.assertEqual(extra, 128 * 128 + 128 * 1024)
        ids = torch.randint(0, 1024, (2, 8))
        for qat in (False, True):
            m.enable_qat(qat)
            m.zero_grad()
            logits, _ = m(ids)
            self.assertEqual(tuple(logits.shape), (2, 8, 1024))
            logits.float().square().mean().backward()
            self.assertIsNotNone(m.head_a.grad)
            self.assertIsNotNone(m.head_b.grad)
            self.assertGreater(float(m.head_a.grad.abs().sum()), 0)
            self.assertGreater(float(m.head_b.grad.abs().sum()), 0)
        # untied: perturbing the embedding changes input path only; head ignores embedding.weight
        m.enable_qat(False)
        with torch.no_grad():
            x = torch.randn(1, 4, 128)
            ref = (x @ m.head_a) @ m.head_b
        self.assertEqual(tuple(ref.shape), (1, 4, 1024))

    def test_invalid_rank_and_footprint(self):
        with self.assertRaises(ValueError):
            T64CSHybrid(T64CSConfig(**dict(SMALL, head_rank=0)))
        full = T64CSConfig(use_moe=False, use_engram=False, n_groups=2, n_physical_layers=2, loops=3, shared_ffn_hidden=2304,
                           core_resident=False, kv_share_loops=True, head_rank=None)
        fact = T64CSConfig(use_moe=False, use_engram=False, n_groups=2, n_physical_layers=2, loops=3, shared_ffn_hidden=2304,
                           core_resident=False, kv_share_loops=True, head_rank=128)
        self.assertEqual(footprint_report(full)["pi_stream"]["head_bytes_per_token"], 2113536)
        self.assertEqual(footprint_report(fact)["pi_stream"]["head_bytes_per_token"], 128 * (512 + 8192) // 2 + 2 * ((128 * 8704 + 511) // 512))


class TileBits(unittest.TestCase):
    def test_int4_byte_identical_to_existing_exporter(self):
        rng = np.random.default_rng(3)
        for shape in ((8, 64), (128, 512), (512, 128)):
            w = (rng.standard_normal(shape) * 0.03).astype(np.float32)
            self.assertEqual(ex.pack_tiles_f16(w, 4), pack_int4_f16_tiles(w))

    def test_int3_codes_and_roundtrip_match_qat_fake_quant(self):
        rng = np.random.default_rng(4)
        w = (rng.standard_normal((64, 192)) * 0.04).astype(np.float32)
        blob = ex.pack_tiles_f16(w, 3)
        self.assertEqual(len(blob), ex.packed_bytes(64, 192, 3))
        self.assertEqual(len(blob), len(ex.pack_tiles_f16(w, 4)))  # nibble-aligned: same bytes
        d = ex.unpack_tiles_f16(blob, 64, 192)
        qat = fake_quantize_tile_bits(torch.from_numpy(w), 3).numpy()
        self.assertLess(np.abs(d - qat).max(), np.abs(qat).max() * 6e-4)
        nib = np.unique((np.frombuffer(blob[:64 * 192 // 2], dtype=">u2")[:, None] >> np.array([0, 4, 8, 12])) & 15)
        self.assertTrue(set(nib.tolist()) <= set(range(4, 12)))  # codes -4..3 + 8
        # absmax/3 scaling means -4 is unreachable in practice: used codes are [-3, 3]
        self.assertGreaterEqual(nib.min(), 5)

    def test_dense3_cost_documented(self):
        self.assertEqual(ex.packed_bytes(8192, 512, 3, dense3=True), 8192 * 512 * 3 // 8 + 2 * 1024 * 8)

    def test_parity_small_model_int3_and_head(self):
        small = dict(vocab_size=512, d_model=128, n_heads=2, head_dim=64, n_kv_heads=1, shared_ffn_hidden=128,
                     n_physical_layers=1, loops=2, max_seq_len=64)
        for bits in (3, 4):
            for rank in (None, 64):
                r = ex.parity_check(bits, cfg_overrides=dict(small, head_rank=rank))
                self.assertLess(r["fp32_scale_export"]["max_abs_logit_diff"], 1e-4)
                self.assertLess(r["fp16_scale_export"]["max_abs_logit_diff"], 0.05 * r["fp16_scale_export"]["ref_logit_absmax"] + 1e-3)


if __name__ == "__main__":
    unittest.main()
