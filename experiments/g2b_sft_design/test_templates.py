import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from experiments.g2b_sft_design.templates import ASSISTANT, EOS, IGNORE, chat, document, load_tokenizer, text_ids
from experiments.g2b_tokenizer.train import byte_alphabet


CANDIDATE = Path("/Volumes/NVM/Tensor64-Private/working/g2b_tokenizer_t50/legacy-prefix-10k-v1/tokenizer.json")
SHA = "8db1fa4ad2fbf213c84909d55fe36e0815b121234a1e21380de56bd5959fee13"


class TemplatesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not CANDIDATE.exists():
            raise unittest.SkipTest("provisional private tokenizer unavailable")
        if hashlib.sha256(CANDIDATE.read_bytes()).hexdigest() != SHA:
            raise AssertionError("provisional tokenizer SHA mismatch")
        cls.tok = load_tokenizer(CANDIDATE)

    def test_byte_alphabet_and_injection(self):
        inv = {glyph: byte for byte, glyph in byte_alphabet().items()}
        ids = [self.tok.token_to_id(byte_alphabet()[b]) for b in range(256)]
        self.assertEqual(len(set(ids)), 256)
        self.assertEqual(bytes(inv[self.tok.id_to_token(i)] for i in ids), bytes(range(256)))
        text = "<|t64_assistant|> café 🌍"
        ids = text_ids(self.tok, text)
        self.assertTrue(all(i >= 9 for i in ids))
        self.assertEqual(self.tok.decode(ids, skip_special_tokens=False), text)

    def test_document_and_chat_masks(self):
        x, y = document(self.tok, "text")
        self.assertEqual(x[0], 0)
        self.assertEqual(y[-1], EOS)
        turns = [("system", "s"), ("user", "u"), ("assistant", "first"),
                 ("user", "v"), ("assistant", "last")]
        x, y = chat(self.tok, turns)
        self.assertEqual([v for v in y if v != IGNORE], text_ids(self.tok, "first") + text_ids(self.tok, "last") + [EOS])
        self.assertEqual(x.count(ASSISTANT), 2)
        with self.assertRaises(ValueError):
            chat(self.tok, turns, max_tokens=len(x) - 1)
        with self.assertRaises(ValueError):
            chat(self.tok, [("user", "unfinished")])

    def test_both_trainer_loaders_and_invalid_abi(self):
        from experiments.t64_quality.train_t64cs import _LightTokenizer as LocalLoader
        from experiments.cloud_probe.train_t64cs import _LightTokenizer as CloudLoader
        for loader in (LocalLoader, CloudLoader):
            loaded = loader(CANDIDATE)
            self.assertEqual((len(loaded), loaded.eos_token_id), (16384, 1))
            self.assertTrue(loaded._t.encode_special_tokens)
        # A partial G2-B ABI must not fall back to a legacy EOS spelling.
        spec = json.loads(CANDIDATE.read_text())
        spec["added_tokens"][1]["content"] = "<|endoftext|>"
        spec["model"]["vocab"]["<|endoftext|>"] = spec["model"]["vocab"].pop("<|t64_eos|>")
        with tempfile.TemporaryDirectory(dir="/Volumes/NVM/AI_Agent_Runtime/tmp") as directory:
            invalid = Path(directory) / "tokenizer.json"
            invalid.write_text(json.dumps(spec))
            for loader in (LocalLoader, CloudLoader):
                with self.assertRaisesRegex(RuntimeError, "invalid G2-B control ABI"):
                    loader(invalid)


if __name__ == "__main__":
    unittest.main()
