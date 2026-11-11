import tempfile
import unittest
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders

from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.stream_documents import documents, paired, split_for, paired_windows


class TestStreamDocuments(unittest.TestCase):
    def test_boundaries_recovery_and_shared_split(self):
        t = Tokenizer(models.BPE(vocab={"<|endoftext|>": 0, "a": 1, "b": 2}, merges=[]))
        t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        t.decoder = decoders.ByteLevel()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "train.bin"
            np.array([1, 2, 0, 1, 0], dtype="<u2").tofile(path)
            self.assertEqual(list(documents(path, t, block_tokens=2)), ["ab", "a"])
            item = paired("ab", t, t)
            self.assertEqual((item["bytes"], item["p16"], item["c16"]), (2, [1, 2], [1, 2]))
            self.assertEqual(split_for("ab"), split_for("ab"))
            np.array([1, 0, 2], dtype="<u2").tofile(path)
            with self.assertRaisesRegex(ValueError, "unterminated"):
                list(documents(path, t, block_tokens=2))


    def test_paired_windows_preserve_all_labels_and_left_context(self):
        vocab = {f"<|t64_{i}|>": i for i in range(9)}
        vocab.update({"a": 9, "b": 10, "ab": 11})
        def make(merges):
            t = Tokenizer(models.BPE(vocab=vocab, merges=merges))
            t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            t.decoder = decoders.ByteLevel()
            return t
        result = paired_windows("ababab", make([]), make([("a", "b")]), seq_len=2)
        self.assertEqual(result["bytes"], 6)
        self.assertEqual(result["windows"], 4)
        self.assertEqual(result["arms"]["p16"]["y"][result["arms"]["p16"]["y"] != 65535].tolist(), [9, 10, 9, 10, 9, 10, 1])
        self.assertEqual(result["arms"]["c16"]["y"][result["arms"]["c16"]["y"] != 65535].tolist(), [11, 11, 11, 1])
        self.assertEqual(result["arms"]["p16"]["left"][1].tolist(), [0, 9])
        self.assertEqual(result["arms"]["c16"]["content_tokens"], 3)


if __name__ == "__main__":
    unittest.main()
