import unittest

from experiments.g2b_sft_design.replay_ledger import ReplayLedger
from experiments.g2b_sft_design.templates import ASSISTANT, BOS, EOS, EOT, IGNORE, SYSTEM, USER

SHA = "a" * 64


class ReplayLedgerTest(unittest.TestCase):
    def ledger(self):
        ledger = ReplayLedger(SHA)
        for phase in ("stable", "decay", "sft"):
            ledger.bind_phase(phase, SHA)
        return ledger

    def test_chat_exposures_unique_labels_and_resume(self):
        ledger = self.ledger()
        kw = dict(record_id="r1", source_id="source", role="TRAIN", inputs=[0, 6, 20, 21], labels=[IGNORE, 20, 21, EOS])
        with self.assertRaises(ValueError):
            ReplayLedger(SHA).consume_chat(phase="stable", **kw)
        ledger.consume_chat(phase="stable", **kw)
        saved = ledger.state()
        resumed = ReplayLedger.from_state(saved, SHA)
        for phase in ("stable", "decay", "sft"):
            ledger.consume_chat(phase=phase, **kw)
            resumed.consume_chat(phase=phase, **kw)
        self.assertEqual(ledger.state(), resumed.state())
        self.assertEqual(ledger.unique_chat_labels, 3)
        self.assertEqual(ledger.chat_exposures, 4)
        with self.assertRaisesRegex(ValueError, "cap"):
            ledger.consume_chat(phase="sft", **kw)
        with self.assertRaisesRegex(ValueError, "changed"):
            ReplayLedger.from_state(saved, "b" * 64)
        with self.assertRaisesRegex(ValueError, "changed"):
            resumed.bind_phase("stable", "b" * 64)
        with self.assertRaises(ValueError):
            ledger.consume_chat(phase="decay", **{**kw, "record_id": "bad", "role": "DEV"})
        with self.assertRaises(ValueError):
            ledger.consume_chat(phase="decay", **{**kw, "record_id": "bad", "labels": [20, IGNORE]})
        with self.assertRaisesRegex(ValueError, "aligned"):
            ledger.consume_chat(phase="decay", **{**kw, "record_id": "bad", "inputs": [0, 6, 22, 21]})

    def test_general_overlap_cap_and_qualification(self):
        ledger = self.ledger()
        kw = dict(phase="stable", record_id="g", source_id="s", role="TRAIN",
                  record_length=30, content_sha256=SHA, slots=20)
        for _ in range(4):
            ledger.consume_general(start=0, stop=20, **kw)
        with self.assertRaisesRegex(ValueError, "cap"):
            ledger.consume_general(start=10, stop=30, **kw)
        self.assertEqual(ledger.counts["stable"]["general"], 80)
        with self.assertRaisesRegex(ValueError, "95%"):
            ledger.consume_general(start=0, stop=18, **{**kw, "record_id": "g2"})
        with self.assertRaisesRegex(ValueError, "changed"):
            ledger.consume_general(start=0, stop=20, **{**kw, "source_id": "other"})

    def test_mask_audit_rejects_aligned_user_or_missing_assistant_labels(self):
        ledger = self.ledger()
        inputs = [BOS, SYSTEM, 30, EOT, USER, 31, EOT, ASSISTANT, 40, 41]
        labels = [IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, 40, 41, EOS]
        kw = dict(phase="stable", source_id="s", role="TRAIN", inputs=inputs)
        ledger.consume_chat(record_id="good", labels=labels, **kw)
        for index, value in ((1, 30), (4, 31), (7, IGNORE), (8, IGNORE)):
            bad = labels.copy()
            bad[index] = value
            with self.assertRaisesRegex(ValueError, "mask"):
                ledger.consume_chat(record_id=f"bad-{index}", labels=bad, **kw)
        with self.assertRaisesRegex(ValueError, "final EOS"):
            ledger.consume_chat(record_id="early-eos", labels=labels[:-2] + [EOS, IGNORE], **kw)

    def test_mix_uses_valid_positions_and_eos_blocks_are_phase_specific(self):
        ledger = self.ledger()
        self.assertEqual(ledger.next_kind("stable"), "general")
        ledger.consume_general(phase="stable", record_id="g", source_id="s", role="TRAIN",
                               start=0, stop=100, record_length=100, content_sha256=SHA, slots=100)
        self.assertEqual(ledger.next_kind("stable"), "chat")
        labels = [IGNORE] * 7 + [9] * 99 + [EOS]
        for i in range(2500):
            inputs = [BOS, USER] + [9] * 5 + [ASSISTANT] + [9] * 99
            ledger.consume_chat(phase="stable", record_id=f"r{i}", source_id="s", role="TRAIN", inputs=inputs, labels=labels)
        self.assertEqual(ledger.blocks["stable"]["completed"], [{"labels": 250000, "eos": 2500}])
        self.assertEqual(ledger.blocks["decay"]["completed"], [])
        self.assertEqual(ledger.unique_chat_labels, 250000)
        self.assertEqual(ledger.counts["stable"]["masked"], 17500)
        ledger.require_eos_floor("stable")
        ledger.blocks["stable"]["completed"][0]["eos"] -= 1
        with self.assertRaisesRegex(ValueError, "below 1%"):
            ledger.require_eos_floor("stable")


if __name__ == "__main__":
    unittest.main()
