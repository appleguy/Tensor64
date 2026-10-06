from __future__ import annotations

import unittest

from train_f2 import NUMERIC_MODE_PROVENANCE, numeric_mode_provenance


class TrainF2ProvenanceTests(unittest.TestCase):
    def test_partial_modes_remain_topology_faithful(self):
        for mode in ("float", "recurrent_contract", "dense_contract"):
            with self.subTest(mode=mode):
                provenance = numeric_mode_provenance(mode)
                self.assertEqual(
                    provenance["experiment_fidelity"], "topology_faithful"
                )
                self.assertNotEqual(
                    provenance["numeric_fidelity"], "candidate_exact"
                )

    def test_integration_contract_is_candidate_exact(self):
        provenance = numeric_mode_provenance("integration_contract")
        self.assertEqual(provenance["numeric_fidelity"], "candidate_exact")
        self.assertEqual(provenance["experiment_fidelity"], "candidate_faithful")
        self.assertEqual(
            provenance["implementation_name"], "mlx-f2-integration-contract-v1"
        )

    def test_all_cli_modes_have_explicit_provenance(self):
        self.assertEqual(
            set(NUMERIC_MODE_PROVENANCE),
            {"float", "recurrent_contract", "dense_contract", "integration_contract"},
        )

    def test_unknown_mode_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "unsupported F2 numeric mode"):
            numeric_mode_provenance("invented")


if __name__ == "__main__":
    unittest.main()
