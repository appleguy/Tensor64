#!/usr/bin/env python3
"""CPU-only: exercise the repository's canonical replay plan_window with toy BPEs.
One expected failure deliberately documents the missing semantic EOS-ID validator.
Run: /Volumes/NVM/AI_Coding_Projects/Tensor64/.venv/bin/python -B test_bos_eos_canonical.py
"""
import sys, unittest
from pathlib import Path
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

ROOT = Path("/Volumes/NVM/AI_Coding_Projects/Tensor64")
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments/teacher_transfer_v1"))
from teacher_cache_packet import plan_window

def make_bpe(specials):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(["alpha beta café ✓", "alpha beta", "café", "gamma delta"] * 10,
        trainers.BpeTrainer(vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                            special_tokens=specials, show_progress=False))
    return tok

class CanonicalReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = make_bpe(["<|endoftext|>", "<|pad|>"])
        cls.t = make_bpe(["<unk>", "<s>", "</s>", "<think>"])
        cls.bos, cls.eos = cls.t.token_to_id("<s>"), cls.t.token_to_id("</s>")

    def test_eos_translates_and_bos_does_not_score_as_text(self):
        left = self.s.encode("alpha", add_special_tokens=False).ids
        right = self.s.encode(" beta", add_special_tokens=False).ids
        ids = left + [self.s.token_to_id("<|endoftext|>")] + right
        prompt, row = plan_window(ids, self.s, self.t, self.bos, self.eos)
        self.assertEqual(prompt[0], self.bos)
        self.assertEqual(prompt.count(self.eos), 1)
        self.assertEqual(len(row), len(ids))
        eos_pos = len(left)
        self.assertGreaterEqual(row[eos_pos], 0)
        self.assertEqual(prompt[row[eos_pos]], self.eos)
        self.assertTrue(all(x == -1 or 0 <= x < len(prompt) for x in row))

    def test_unexpected_student_special_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "unsupported_student_special"):
            plan_window([self.s.token_to_id("<|pad|>")], self.s, self.t, self.bos, self.eos)

    @unittest.expectedFailure
    def test_wrong_eos_id_rejected_by_semantic_contract(self):
        # Known gap: plan_window accepts any eos_t int; BOS passed as EOS is silently accepted.
        # Expected failure is intentional, not a claim this protocol is already safe.
        ids = self.s.encode("alpha", add_special_tokens=False).ids + [self.s.token_to_id("<|endoftext|>")]
        with self.assertRaises(ValueError):
            plan_window(ids, self.s, self.t, self.bos, self.bos)

if __name__ == "__main__":
    unittest.main(verbosity=2)
