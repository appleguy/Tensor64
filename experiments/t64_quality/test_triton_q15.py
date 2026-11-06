"""Numerical qualification; CUDA runs require an externally admitted lease.

CPU: python -m unittest experiments.t64_quality.test_triton_q15
GPU: python -m experiments.t64_quality.test_triton_q15 --device cuda:0 --fixture-state frozen.pt --out receipt.json
"""
import argparse
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from experiments.t64_quality.model import fake_quantize_tile_int4 as helper
from experiments.t64_quality.qat_scales import Q15ScaleStats
from experiments.t64_quality import triton_q15 as q15
from experiments.t64_quality.t64cs_hybrid import _fq_stacked

ROOT = Path(__file__).resolve().parents[2]


class Q15KernelTests(unittest.TestCase):
    device = torch.device("cpu")
    cases = []
    fixture_hash = None
    fixture_state = None
    write_fixture_state = None

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        if cls.device.type == "cuda" and not (q15.HAS_TRITON and torch.cuda.is_available()):
            raise RuntimeError("CUDA qualification requires actual Triton and CUDA")

    def compare(self, name, cpu, stacked=False):
        w = cpu.to(self.device).detach().requires_grad_()
        expected_input = w.detach().clone().requires_grad_()
        a_stats, b_stats = Q15ScaleStats(), Q15ScaleStats()
        operation = q15.triton_fq_stacked_q15 if stacked else q15.triton_fake_quant_tile_q15
        # On supported CUDA shapes a helper fallback must not masquerade as parity.
        guard = patch.object(q15, "fake_quantize_tile_int4", side_effect=AssertionError("CUDA helper fallback"))
        if self.device.type == "cuda":
            with guard:
                actual = operation(w, stats=a_stats)
        else:
            actual = operation(w, stats=a_stats)
        reference = (lambda x: helper(x, scale_mode="q15", stats=b_stats))
        expected = _fq_stacked(expected_input, reference) if stacked else reference(expected_input)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.equal(actual.contiguous().view(torch.int32), expected.contiguous().view(torch.int32)), name)
        self.assertEqual(a_stats.tiles, b_stats.tiles, name)
        self.assertEqual(int(a_stats.clamped), int(b_stats.clamped), name)
        torch.manual_seed(813)
        gradient = torch.randn_like(actual)
        actual.backward(gradient)
        expected.backward(gradient)
        self.assertTrue(torch.equal(w.grad, expected_input.grad), name)
        self.assertTrue(torch.equal(w.grad, gradient.to(w.dtype)), name)
        disabled = Q15ScaleStats()
        disabled.reset(False)
        self.assertTrue(torch.equal(operation(w.detach(), stats=disabled), expected.detach()), name)
        self.assertIsNone(disabled.clamped)
        self.assertEqual(disabled.tiles, 0)
        self.cases.append(dict(name=name, shape=list(w.shape), dtype=str(w.dtype), elements=w.numel(),
                               tiles=a_stats.tiles, clamped=int(a_stats.clamped), bit_exact=True, identity_ste=True))

    def test_random_tiles_layouts_and_dtypes(self):
        torch.manual_seed(1996)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for shape in ((8, 64), (16, 128), (24, 96), (32, 704)):
                self.compare(f"random-{dtype}-{shape}", (torch.randn(shape) * .02).to(dtype))
            self.compare(f"strided-{dtype}", (torch.randn(128, 16) * .02).to(dtype).t())
            self.compare(f"stacked-{dtype}", (torch.randn(3, 96, 16) * .02).to(dtype), True)
            self.compare(f"stacked-strided-{dtype}", (torch.randn(3, 24, 128) * .02).to(dtype).transpose(1, 2), True)

    def test_near_zero_clamps_scale_ties_and_code_ties(self):
        scales = [0.0, 1e-12, 1e-8, .5/32768, 1.5/32768, 2.5/32768,
                  32766.5/32768, 32767/32768, 32767.5/32768, 1.0, 1.5]
        tiles = []
        for scale in scales:
            tile = torch.zeros(8, 64)
            tile[0, 0] = 7 * scale
            values = torch.tensor([-7, -6.5, -5.5, -.5, -0.0, 0.0, .5, 1.5, 2.5, 6.5, 7]) * scale
            tile[1, :values.numel()] = values
            tile[2, :values.numel()] = torch.nextafter(values, torch.full_like(values, float("inf")))
            tile[3, :values.numel()] = torch.nextafter(values, torch.full_like(values, -float("inf")))
            tiles.append(tile)
        self.compare("scale-and-code-boundaries", torch.cat(tiles))
        self.compare("stacked-boundaries", torch.stack(tiles).transpose(1, 2).contiguous(), True)

    def test_t49_frozen_fixture_weights(self):
        from scripts import export_cdb3_x5v6_v1 as exporter
        from scripts.test_export_cdb3_x5v6_v1 import random_model
        fixture = json.loads((ROOT / "docs/research_notes/t64-training/proof/t49-qat-q15/fixture.json").read_text())
        model = random_model(1996)
        if self.fixture_state is not None:
            model.load_state_dict(torch.load(self.fixture_state, map_location="cpu", weights_only=True), strict=True)
        elif self.device.type == "cuda":
            self.fail("CUDA qualification requires the hash-verified frozen fixture state; cross-host RNG regeneration is not portable")
        source_hash = exporter.state_dict_sha256(model.state_dict())
        self.assertEqual(source_hash, fixture["fixture"]["source_state_dict_sha256"])
        type(self).fixture_hash = source_hash
        if self.write_fixture_state is not None:
            torch.save(model.state_dict(), self.write_fixture_state)
        for name, value in model.named_parameters():
            if value.ndim == 2 and value.shape[0] % 8 == 0:
                self.compare("T49-" + name, value.detach())
            elif value.ndim == 3 and value.shape[2] % 8 == 0:
                self.compare("T49-" + name, value.detach(), True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fixture-state", type=Path)
    parser.add_argument("--write-fixture-state", type=Path)
    args = parser.parse_args()
    Q15KernelTests.device = torch.device(args.device)
    Q15KernelTests.fixture_state = args.fixture_state
    Q15KernelTests.write_fixture_state = args.write_fixture_state
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Q15KernelTests))
    receipt = dict(success=result.wasSuccessful(), tests_run=result.testsRun, failures=len(result.failures),
                   errors=len(result.errors), device=str(Q15KernelTests.device), torch_version=torch.__version__,
                   cuda_version=torch.version.cuda, fixture_state_hash=Q15KernelTests.fixture_hash,
                   cases=Q15KernelTests.cases, evidence="HOST / UNCLEAN")
    if args.out:
        args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
