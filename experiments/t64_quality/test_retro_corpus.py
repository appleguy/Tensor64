from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.t64_quality.retro_corpus import (
    sample_retro_dialogue_corpus,
    sample_retro_hardware_corpus,
    sample_retro_lore_corpus,
)
from experiments.t64_quality.tokenizer_data import RetroMemmapDataset


class TestRetroCorpusAndDataset(unittest.TestCase):
    def test_retro_hardware_corpus_sampling(self):
        docs = list(sample_retro_hardware_corpus(10))
        self.assertEqual(len(docs), 10)
        self.assertTrue(any("RSP" in d or "MIPS" in d or "6502" in d for d in docs))

    def test_retro_lore_corpus_sampling(self):
        docs = list(sample_retro_lore_corpus(10))
        self.assertEqual(len(docs), 10)
        self.assertTrue(any("Mario" in d or "Zelda" in d or "Doom" in d for d in docs))

    def test_retro_dialogue_corpus_sampling(self):
        docs = list(sample_retro_dialogue_corpus(10))
        self.assertEqual(len(docs), 10)
        self.assertTrue(any("User:" in d and "Assistant:" in d for d in docs))

    def test_retro_memmap_dataset_sampling(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tdir = Path(tmpdir)
            # Create mock binary files with 2,000 uint16 tokens each
            tokens = np.arange(2000, dtype=np.uint16)
            for name in [
                "train_retro_hw.bin",
                "train_retro_lore.bin",
                "train_science.bin",
                "train_narrative.bin",
                "train_retro_dialogue.bin",
            ]:
                (tdir / name).write_bytes(tokens.tobytes())

            dataset = RetroMemmapDataset(tdir, seq_len=128, epoch_length=50)
            self.assertEqual(len(dataset), 50)

            x, y = dataset[0]
            self.assertEqual(len(x), 128)
            self.assertEqual(len(y), 128)
            # y should be shifted by 1 from x
            if hasattr(x, "numpy"):
                x = x.numpy()
                y = y.numpy()
            np.testing.assert_array_equal(y[:-1], x[1:])


if __name__ == "__main__":
    unittest.main()
