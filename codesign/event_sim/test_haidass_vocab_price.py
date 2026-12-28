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

class PipelinePrice(unittest.TestCase):
    def read(self, physical=True):
        from scripts.test_haidass_vocab_pipeline import TARGET as hvp, receipt as raw
        self.assertEqual(runner.IMAGES[hvp][1], PINS[hvp])
        result = runner.logs.verify(hvp, raw(physical, origin=2**32-2000))
        return dict(target=hvp, state=hvp, status="complete", evidence="physical-capture",
                    result=result, readback_verified=True, sram_before="ok", sram_after="ok",
                    rom_zhash=PINS[hvp])

    def test_nine_band_matched(self):
        data = self.read()
        s = score(data)
        self.assertEqual([r["ids"] for r in s["pairs"]], [[3,2],[4,5],[7,6]])
        self.assertEqual(s["metrics"]["bytes"], 594432)
        for r in s["samples"]:
            self.assertEqual(r["wall"], sum(r[k] for k in ("ready","enqueue","flush_ticks",
                             "wait_ticks","invalidate","fold","tail","clear","other")))
            self.assertLess(r["last_fold"],r["fold"])

    def test_reject_old_and_corrupt(self):
        with self.assertRaises(ValueError):
            score(self.read(False))
        for field, key, value in (("audit","ok",0),("audit_restore","armed",1),
                                  ("boot","schema",1),("audit","winner",1137)):
            d = self.read()
            d["result"][field][key] = value
            with self.assertRaises(ValueError):
                score(d)
        d = self.read()
        d["result"]["cases"][3]["bands"][7]["fold"] += 1
        with self.assertRaisesRegex(ValueError,"segment"):
            score(d)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.242
