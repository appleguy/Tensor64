"""Exercise the physical overlap admission without opening a device."""
import unittest
from unittest.mock import patch

from scripts import run_q8_capture as runner


class Wire:
    def __init__(self, values):
        self.values = values

    def exchange(self, command, key):
        if command != b"c":
            raise AssertionError("admission must only read configuration")
        return self.values[key].to_bytes(4, "big")


class Admission(unittest.TestCase):
    def test_returning_overlap_has_both_drain_budgets(self):
        self.assertGreater(runner.serial_timeout("tinybrain-answer-overlap"), 13)
        self.assertEqual(runner.serial_timeout("idle"), 10)

    def test_pins_r3_image(self):
        self.assertEqual(runner.IMAGES["tinybrain-answer-overlap"],
                         (409600, "06b2e5da1cbbb1baef9bc79c907d848095f5600d868ab4d9fb7b234bfa90bd93"))

    def test_requires_disabled_aliases(self):
        self.assertEqual(runner.overlap_admission(Wire({0: 0, 3: 0, 4: 0})),
                         {0: 0, 3: 0, 4: 0})
        for key in (0, 3, 4):
            values = {0: 0, 3: 0, 4: 0}
            values[key] = 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner.overlap_admission(Wire(values))

    def test_requires_operator_path_and_reservation(self):
        env = {"T64_SC64_HOLD_PATH": "/Users/tech/T64-build/scan32-v4/state/cdb3-hold.json",
               "T64_SC64_RESERVATION_NAME": "fixture"}
        with patch.dict(runner.os.environ, env, clear=True):
            runner.overlap_operator()
        for key in env:
            incomplete = {k: v for k, v in env.items() if k != key}
            with self.subTest(key=key), patch.dict(runner.os.environ, incomplete, clear=True):
                with self.assertRaises(ValueError):
                    runner.overlap_operator()

    def test_conflicting_config_stops_before_halt_or_stage(self):
        class Link:
            calls = []

            def exchange(self, command, arg=0, *args, **kwargs):
                self.calls.append((command, arg))
                if command == b"v":
                    return b"SCv2"
                if command == b"V":
                    return bytes(8)
                if command == b"c":
                    return (1 if arg == 4 else 0).to_bytes(4, "big")
                raise AssertionError("unexpected hardware command")

            def read_range(self, start, length):
                return b"a"

        link = Link()
        with patch.dict(runner.IMAGES, {"idle": (1, "expected")}), \
                patch.object(runner, "digest", return_value="expected"):
            with self.assertRaisesRegex(ValueError, "IS-Viewer"):
                runner.transition(link, "idle", "tinybrain-answer-overlap", b"image",
                                  {}, lambda phase: None, 1)
        self.assertNotIn(b"X", [command for command, _ in link.calls])
        self.assertNotIn(b"M", [command for command, _ in link.calls])


if __name__ == "__main__":
    unittest.main()


# Author · tensor64-hw · Codex GPT-6 · codex-01a2b8a5-0c9c-7ba2-bf14-55eac02f9eb0 · trial-dlq.12.45.24.379
