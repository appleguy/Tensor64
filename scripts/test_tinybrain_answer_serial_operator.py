"""Offline checks for the serialized guest's operator admission."""
import os
import unittest
from unittest.mock import patch

from scripts import run_q8_capture as runner


class SerialOperatorTests(unittest.TestCase):
    def test_returning_guest_uses_drain_deadline(self):
        self.assertEqual(runner.serial_timeout("tinybrain-answer-serial"), 20)
        self.assertEqual(runner.serial_timeout("idle"), 10)

    def test_operator_requires_named_reservation_and_canonical_hold(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                runner.overlap_operator()
        with patch.dict(os.environ, {"T64_SC64_HOLD_PATH": "/Users/tech/T64-build/scan32-v4/state/cdb3-hold.json", "T64_SC64_RESERVATION_NAME": "synthetic"}, clear=True):
            runner.overlap_operator()

    def test_scratch_configuration_blocks_aliases(self):
        class Wire:
            def __init__(self, values):
                self.values = values

            def exchange(self, command, key):
                self.assert_command = command
                return self.values[key].to_bytes(4, "big")

        self.assertEqual(runner.overlap_admission(Wire({0: 0, 3: 0, 4: 0})), {0: 0, 3: 0, 4: 0})
        for values in ({0: 1, 3: 0, 4: 0}, {0: 0, 3: 1, 4: 0}, {0: 0, 3: 0, 4: 1}):
            with self.assertRaises(ValueError):
                runner.overlap_admission(Wire(values))


if __name__ == "__main__":
    unittest.main()
