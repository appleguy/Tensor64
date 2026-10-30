from __future__ import annotations

import unittest

from experiments.teacher_transfer_v1 import lfm25_vocab16k_heal_train_v2 as trainer


class FakeEncoding:
    def __init__(self, ids, offsets):
        self.ids = ids
        self.offsets = offsets


class CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return FakeEncoding(list(range(len(text))), [(i, i + 1) for i in range(len(text))])


class HealV2TrainTests(unittest.TestCase):
    def test_overlapping_blocks_cover_each_transition_once_and_end_with_eos(self):
        blocks, stats = trainer.build_token_blocks([{"text": "abcdef"}], CharTokenizer(), 4, 99)
        self.assertEqual([b["input_ids"] for b in blocks], [[0, 1, 2, 3], [3, 4, 5, 99]])
        self.assertEqual(sum(b["target_tokens"] for b in blocks), 6)
        self.assertEqual(sum(b["eos_target_tokens"] for b in blocks), 1)
        self.assertEqual(stats["target_tokens_per_epoch"], 6)
        self.assertEqual(stats["eos_target_tokens_per_epoch"], 1)
        self.assertEqual(stats["block_stride"], 3)

    def test_multibyte_context_exposure_counts_repeated_boundary_and_excludes_eos(self):
        blocks, stats = trainer.build_token_blocks([{"text": "aβc"}], CharTokenizer(), 3, 99)
        self.assertEqual(sum(b["source_span_utf8_bytes"] for b in blocks), 5)
        self.assertEqual(stats["context_span_utf8_bytes_per_epoch"], 5)
        self.assertEqual(stats["eos_target_tokens_per_epoch"], 1)

    def test_existing_eos_is_not_appended_twice(self):
        class ExistingEOS:
            def encode(self, text, add_special_tokens=False):
                return FakeEncoding([4, 99], [(0, 1), (1, 1)])
        blocks, stats = trainer.build_token_blocks([{"text": "x"}], ExistingEOS(), 4, 99)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(stats["eos_target_tokens_per_epoch"], 1)

    def test_rejects_out_of_range_ids_and_invalid_eos(self):
        class Bad:
            def encode(self, text, add_special_tokens=False):
                return FakeEncoding([16_384], [(0, 1)])
        with self.assertRaisesRegex(ValueError, "outside the resized vocabulary"):
            trainer.build_token_blocks([{"text": "x"}], Bad(), 4)
        with self.assertRaisesRegex(ValueError, "EOS ID"):
            trainer.build_token_blocks([{"text": "x"}], CharTokenizer(), 4, 16_384)

    def test_trust_region_caps_rows_individually_with_safety_margin(self):
        scales = trainer.rowwise_trust_scales([0.001, 1.0, 0.0], [1.0, 2.0, 3.0], 0.01)
        self.assertEqual(scales[0], 1.0)
        self.assertAlmostEqual(scales[1], 0.018)
        self.assertEqual(scales[2], 1.0)

    def test_rejects_bad_trust_region_inputs(self):
        with self.assertRaises(ValueError):
            trainer.rowwise_trust_scales([1.0], [], 0.01)
        with self.assertRaises(ValueError):
            trainer.rowwise_trust_scales([-1.0], [1.0], 0.01)


if __name__ == "__main__":
    unittest.main()
