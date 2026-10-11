from pathlib import Path
import sys
import unittest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from experiments.t64_quality.scaling_diagnostics import fit_power_law_scaling


class TestScalingDiagnostics(unittest.TestCase):
    def test_power_law_fitting_synthetic(self):
        # Generate synthetic power-law trajectory: L(s) = 2.0 + 4.0 * s^(-0.5)
        steps = [1, 2, 4, 8, 16, 32, 64]
        losses = [2.0 + 4.0 * (s ** -0.5) for s in steps]

        fit = fit_power_law_scaling(steps, losses)
        self.assertIn("l_inf", fit)
        self.assertIn("alpha", fit)
        self.assertIn("r_squared", fit)
        # L_inf should be reasonably close to 2.0 (within 1.0)
        self.assertLess(fit["l_inf"], 3.0)
        self.assertGreater(fit["alpha"], 0.1)
        self.assertGreater(fit["r_squared"], 0.8)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for centroid clustering tests")
    def test_cluster_warm_centroids(self):
        from experiments.t64_quality.scaling_diagnostics import cluster_warm_centroids

        torch.manual_seed(42)
        embeddings = torch.randn(100, 32)
        centroids = cluster_warm_centroids(embeddings, n_clusters=8, iterations=5)

        self.assertEqual(centroids.shape, (8, 32))
        # Centroids should be unit-normalized
        norms = centroids.norm(dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones(8), atol=1e-4))

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for gradient SNR tests")
    def test_gradient_snr(self):
        from experiments.t64_quality.scaling_diagnostics import compute_gradient_snr
        from experiments.t64_quality.pretraining_quality_eval import DenseCandidateModel
        from experiments.t64_quality.model import T64Q1Config

        cfg = T64Q1Config(vocab_size=128, d_model=32, n_layers=2, max_seq_len=32)
        model = DenseCandidateModel(cfg)
        train_tokens = torch.randint(0, 128, (8, 33))

        snr_dict = compute_gradient_snr(model, train_tokens, n_batches=2, batch_size=2, seq_len=16)
        self.assertIn("gradient_snr", snr_dict)
        self.assertGreater(snr_dict["gradient_snr"], 0.0)
        self.assertIn("coherent_layers_pct", snr_dict)


if __name__ == "__main__":
    unittest.main()
