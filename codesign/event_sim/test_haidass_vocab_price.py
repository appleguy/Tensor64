import unittest

from scripts.test_haidass_vocab_window import TARGET, runner, receipt
from .v6_stream_price import PINS, score


def read(physical=True):
    wire = runner.Wire(None, None, TARGET)
    wire.text.extend(receipt(physical, origin=2**32-2000))
    return dict(target=TARGET, state=TARGET, status="complete", evidence="physical-capture",
                result=wire.result(TARGET, 0), readback_verified=True, sram_before="ok",
                sram_after="ok", rom_zhash=PINS[TARGET])


class Price(unittest.TestCase):
    def test_steady_only(self):
        data = read()
        data["result"]["cases"][0]["wall"] += 3
        data["result"]["cases"][0]["clear"] += 3
        result = score(data)
        self.assertEqual(result["metrics"]["o_minus_g_wall"], 0)
        self.assertEqual(result["clocks"]["g"]["f1"], 50)
        self.assertEqual(result["metrics"]["o_pi0_busy"], 3)
        self.assertEqual([r["ids"] for r in result["pairs"]["d_minus_g"]], [[4,3],[7,8],[10,9]])

    def test_closure(self):
        data = read()
        data["result"]["cases"][5]["f"][1]["total"] += 1
        with self.assertRaisesRegex(ValueError, "omitted"):
            score(data)
        data = read()
        data["result"]["cases"][9]["pi"][0]["turn"] += 20
        with self.assertRaisesRegex(ValueError, "close"):
            score(data)

    def test_no_fallback(self):
        with self.assertRaises(ValueError):
            score(read(False))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.236
