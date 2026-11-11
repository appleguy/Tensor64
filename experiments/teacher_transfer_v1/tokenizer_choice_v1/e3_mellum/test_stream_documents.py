import tempfile
import unittest
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders

from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.stream_documents import documents, paired, split_for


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


if __name__ == "__main__":
    unittest.main()
