import unittest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.paired_schedule import updates


def tok(merges):
    vocab = {f"<|t64_{i}|>": i for i in range(9)}
    vocab.update({"a": 9, "b": 10, "ab": 11})
    t = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    return t


class TestPairedSchedule(unittest.TestCase):
    def test_bytes_boundaries_padding_and_no_loss(self):
        result = list(updates(["abab", "ababab", "ab", "ab"], tok([]), tok([("a", "b")]),
                              byte_budget=10, batch_size=4, grad_accum=1, seq_len=4))
        self.assertEqual([r["bytes"] for r in result], [10, 4])
        self.assertEqual([r["documents"] for r in result], [2, 2])
        for r in result:
            a, b = r["arms"]["p16"], r["arms"]["c16"]
            self.assertEqual(a["padded_positions"], b["padded_positions"])
            self.assertEqual(int((a["y"] != 65535).sum()), a["real_tokens"] + r["documents"])
            self.assertEqual(int((b["y"] != 65535).sum()), b["real_tokens"] + r["documents"])
            self.assertGreater(a["real_tokens"], b["real_tokens"])
        with self.assertRaisesRegex(ValueError, "exceeds"):
            list(updates(["ababab"], tok([]), tok([]), byte_budget=5, batch_size=4, grad_accum=1, seq_len=4))

    def test_exclude_panel_and_microbatches_have_labels(self):
        import hashlib
        excluded = {hashlib.sha256(b"ab").hexdigest()}
        result = list(updates(["ab", "abab", "abab"], tok([]), tok([("a", "b")]),
                              byte_budget=20, batch_size=2, grad_accum=2, seq_len=4, excluded=excluded))
        self.assertEqual(result[0]["bytes"], 8)
        for a in result[0]["arms"].values():
            self.assertTrue((a["y"] != 65535).any(axis=(1, 2)).all())


if __name__ == "__main__":
    unittest.main()
