import hashlib
from pathlib import Path
import unittest

from experiments.neural_composer import neural_events
from experiments.neural_composer.fixedpoint import (
    FixedPointModel,
    build_export,
    export_c_source,
    export_checkpoint,
    parse_export,
    round_shift,
)


class FixedPointExportTests(unittest.TestCase):
    def test_round_shift_is_symmetric_nearest_ties_away(self):
        self.assertEqual(round_shift(3, -1), 2)
        self.assertEqual(round_shift(-3, -1), -2)
        self.assertEqual(round_shift(1, -1), 1)
        self.assertEqual(round_shift(-1, -1), -1)
        self.assertEqual(round_shift(7, 2), 28)

    def test_export_is_deterministic_and_roundtrips(self):
        net = neural_events.build(hidden=64)
        state = net.state_dict()
        checkpoint_digest = hashlib.sha256(b"synthetic in-memory fixture").hexdigest()
        one = build_export(state, checkpoint_digest)
        two = build_export(state, checkpoint_digest)
        self.assertEqual(one, two)
        header, payload = parse_export(one)
        self.assertEqual(header["schema"], "t64-neural-composer-fixedpoint-v1")
        self.assertEqual(header["rights_status"], "research-only-unverified")
        self.assertEqual(header["source_checkpoint_sha256"], checkpoint_digest)
        self.assertEqual(header["geometry"]["voice_order"], ["P1", "P2", "TR", "NO"])
        self.assertEqual(header["gru_gate_order"], ["reset", "update", "new"])
        self.assertGreater(len(payload), 90000)
        generated = export_c_source(one)
        self.assertIn("nc_pitch_embedding_q", generated)
        self.assertIn("nc_gru_w_ih0", generated)
        self.assertIn("nc_tanh_lut_q15", generated)

    def test_reference_step_has_fixed_shapes_and_deterministic_outputs(self):
        net = neural_events.build(hidden=64)
        raw = build_export(net.state_dict(), hashlib.sha256(b"fixture").hexdigest())
        model = FixedPointModel(raw)
        notes = [0, 60, 64, 36]
        runs = [24, 4, 1, 12]
        first = model.step(notes, runs)
        second = model.step(notes, runs)
        self.assertEqual(first, second)
        self.assertEqual(len(first["hidden"]), 2)
        self.assertTrue(all(len(layer) == 64 for layer in first["hidden"]))
        self.assertEqual(len(first["change_q12"]), 4)
        self.assertEqual([len(row) for row in first["pitch_q12"]], [128] * 4)
        self.assertTrue(all(-128 <= x <= 127 for layer in first["hidden"] for x in layer))

    def test_bad_or_truncated_export_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "magic"):
            parse_export(b"bad")
        net = neural_events.build(hidden=64)
        raw = build_export(net.state_dict(), hashlib.sha256(b"fixture").hexdigest())
        with self.assertRaisesRegex(ValueError, "truncated"):
            parse_export(raw[:-32])

    def test_checkpoint_export_rejects_non_private_output(self):
        with self.assertRaisesRegex(ValueError, "must be under"):
            export_checkpoint(Path("missing-checkpoint.pt"),
                              Path("/Volumes/NVM/AI_Agent_Runtime/tmp/not-private"))


if __name__ == "__main__":
    unittest.main()
