"""Nested wall and SD-read attribution on synthetic native V8 captures."""
import unittest

from scripts.test_tinybrain_answer import receipt
from scripts.tinybrain_answer_log import verify
from .v6_stream_price import HZ, PINS, score


def panel(*args, **kwargs):
    target = "tinybrain-answer"
    return dict(target=target, state=target, status="complete", evidence="physical-capture",
                readback_verified=True, sram_before="a", sram_after="a", rom_zhash=PINS[target],
                result=verify(receipt(*args, **kwargs)))


class NativeAnswer(unittest.TestCase):
    def test_phases_close_after_wrap(self):
        data = score(panel())
        m = data["metrics"]
        self.assertEqual(m["prompt_to_first_id_s"], (2**33+17)/HZ)
        self.assertEqual(m["read_bytes"], (350000+27+3+32)*512)
        self.assertEqual(m["read_s"], (2**32+6+39+12+80)/HZ)
        self.assertEqual(m["read_calls"], 2016)
        self.assertEqual((m["natural_stop"], m["later_decisions"]), (1,3))
        self.assertEqual(m["terminal_decision_s"], 17/HZ)
        self.assertEqual(data["choices"][-1]["piece"]["ticks"], 0)
        self.assertEqual(data["choices"][0]["decision"]["ticks"], 2**33+17)
        for p in data["phases"].values():
            self.assertEqual(p["read_ticks"]+p["other_ticks"],p["ticks"])
        self.assertEqual(data["total_ticks"],sum(p["ticks"] for p in data["phases"].values())
                         +m["outer_gap_ticks"]+m["inference_gap_ticks"])

    def test_untaught_and_cap(self):
        one = score(panel((1,), (b"",)))["metrics"]
        self.assertEqual((one["matching_ids"], one["later_decisions"],one["natural_stop"]), (0,0,1))
        censored = score(panel((23,)*105, (b"x",)*105, reason="cap"))["metrics"]
        self.assertEqual((censored["positions"],censored["natural_stop"]), (128,0))

    def test_reject_nonphysical_and_misaccounted(self):
        off = panel(mode="host")
        bad = panel()
        bad["result"]["phases"]["prefill"]["sd"] += 1
        wrong = panel()
        wrong["rom_zhash"] = PINS["v6-qkv-context"]
        for case in (off, bad, wrong):
            with self.assertRaises(ValueError):
                score(case)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.282
