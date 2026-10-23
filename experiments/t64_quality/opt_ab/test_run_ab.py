"""CPU-only receipt gate tests. No CUDA availability probe or allocations."""
import unittest
from experiments.t64_quality.opt_ab import run_ab as R
from experiments.t64_quality.opt_ab.run_ab import compare_losses


class TestParityGate(unittest.TestCase):
    def row(self, step=1, nll=3.0, loss=3.1, finite=True):
        return dict(step=step, nll=nll, loss=loss, finite_grad=finite)

    def test_pass_and_fail_every_step_including_unlogged(self):
        reference = [self.row(1), self.row(2), self.row(3)]
        self.assertTrue(compare_losses(reference, reference, 1e-4, 1e-4)[0])
        changed = [self.row(1), self.row(2, nll=3.01), self.row(3)]
        passed, rows = compare_losses(reference, changed, 1e-4, 1e-4)
        self.assertFalse(passed)
        self.assertFalse(rows[1]["pass"])

    def test_nonfinite_missing_steps_aux_drift_and_gradients_fail(self):
        for altered in ([self.row(nll=float("nan"))], [], [self.row(step=2)],
                        [self.row(loss=3.11)], [self.row(finite=False)]):
            self.assertFalse(compare_losses([self.row()], altered, 1e-4, 1e-4)[0])

    def test_real_stack_defaults_and_relative_gate(self):
        import json
        from pathlib import Path
        conservative = json.loads(Path(R.__file__).with_name("conservative.json").read_text())
        aggressive = json.loads(Path(R.__file__).with_name("aggressive.json").read_text())
        self.assertEqual(conservative["compile"], "model")
        self.assertEqual(aggressive["compile"], "model")
        self.assertEqual(aggressive["batch"], [32, 256, 16])
        for excluded in ("engram_sparse_adam", "fused_ce_bf16", "engram_defer_scatter", "qat_fast", "qat_loop_cache"):
            self.assertNotIn(excluded, aggressive["flags"])
        for numeric in ("moe_grouped_mm", "sdpa_enable_gqa", "sdpa_flash"):
            self.assertNotIn(numeric, aggressive["flags"])
            self.assertIn(numeric, aggressive["pending_fixed_set_nll"])

    def test_fixed_set_nll_requires_tokens_and_zero_nonfinite(self):
        import copy
        proof = dict(baseline_preset="baseline", eval_data_hash="a" * 64,
                     baseline=dict(nll=2.8, tokens=200_000_000, nonfinite=0, flags=[], seed=1997,
                                   recipe=dict(arch="test", batch=[32, 16, 16]),
                                   data_hash="b" * 64, stack=dict(torch="2.14.1", triton="3.8.0", compile="model")),
                     candidate=dict(nll=2.801, tokens=200_000_000, nonfinite=0, flags=["moe_grouped_mm"], seed=1997,
                                    recipe=dict(arch="test", batch=[32, 16, 16]),
                                    data_hash="b" * 64, stack=dict(torch="2.14.1", triton="3.8.0", compile="model")))
        self.assertTrue(R.fixed_set_nll_gate(proof)["pass"])
        boundary = copy.deepcopy(proof); boundary["candidate"]["nll"] = 2.802
        self.assertTrue(R.fixed_set_nll_gate(boundary)["pass"])
        for key, value in (("tokens", 199_999_999), ("nonfinite", 1), ("nll", 2.803), ("data_hash", "c" * 64), ("seed", 1996)):
            bad = copy.deepcopy(proof); bad["candidate"][key] = value
            self.assertFalse(R.fixed_set_nll_gate(bad)["pass"], key)
        bad = copy.deepcopy(proof); bad["candidate"]["stack"]["compile"] = "off"
        self.assertFalse(R.fixed_set_nll_gate(bad)["pass"])
        bad = copy.deepcopy(proof); bad["candidate"]["recipe"]["batch"] = [2, 8, 2]
        self.assertFalse(R.fixed_set_nll_gate(bad)["pass"])
        bad = copy.deepcopy(proof); bad["baseline_preset"] = "conservative"
        self.assertFalse(R.fixed_set_nll_gate(bad)["pass"])

    def test_marginal_rates_only(self):
        rows = [dict(step=1, warmup=False, interval_tokens=100, seconds=2),
                dict(step=2, warmup=False, interval_tokens=100, seconds=1)]
        rates = R.marginal_intervals(rows, 1)
        self.assertEqual([row["interval_tok_s"] for row in rates], [50.0, 100.0])


if __name__ == "__main__":
    unittest.main()
