import hashlib
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer
from train import CONTROLS, build, byte_alphabet


def row(text, role="TRAIN"):
    return json.dumps({"role": role, "text": text,
                       "sha256": hashlib.sha256(text.encode()).hexdigest()}) + "\n"


class PipelineTest(unittest.TestCase):
    def test_build_and_byte_roundtrip(self):
        with tempfile.TemporaryDirectory(dir="/Volumes/NVM/AI_Agent_Runtime/tmp") as d:
            root = Path(d)
            rng = random.Random(1996)
            # Repeated distinct English-shaped words supply more than 512 merges.
            words = ["".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=9)) for _ in range(40000)]
            data = " ".join(words * 2)
            (root / "train.jsonl").write_text(row(data))
            build(root / "train.jsonl", root / "out")
            tok = Tokenizer.from_file(str(root / "out/tokenizer.json"))
            tok.encode_special_tokens = True
            self.assertEqual(tok.get_vocab_size(), 16384)
            ids = json.loads((root / "out/id_map.json").read_text())["byte_ids_by_value"]
            self.assertEqual(len(set(ids)), 256)
            self.assertEqual([tok.token_to_id(byte_alphabet()[b]) for b in range(256)], ids)
            fixtures = ["", "ASCII\x00\r\n\t", "café 你好 🌍", "# md\n```x```", *CONTROLS]
            for text in fixtures:
                result = tok.encode(text, add_special_tokens=False).ids
                self.assertEqual(tok.decode(result, skip_special_tokens=False), text)
                self.assertFalse(any(i < len(CONTROLS) for i in result))
            # The complete byte alphabet allows lossless reconstruction of every
            # raw byte, including values that cannot be decoded alone as UTF-8.
            inverse = {v: k for k, v in byte_alphabet().items()}
            self.assertEqual(bytes(inverse[tok.id_to_token(i)] for i in ids), bytes(range(256)))
            self.assertEqual([tok.token_to_id(s) for s in CONTROLS], list(range(9)))
            (root / "dev.jsonl").write_text(row("# café 🌍 <|t64_user|>", "DEV"))
            subprocess.run([sys.executable, str(Path(__file__).with_name("verify.py")),
                            "--input", str(root / "dev.jsonl"), "--role", "DEV",
                            "--tokenizer", str(root / "out/tokenizer.json"),
                            "--output", str(root / "dev-result.json")], check=True)
            result = json.loads((root / "dev-result.json").read_text())["results"]["candidate"]
            self.assertEqual(result["roundtrip_failures"], 0)
            self.assertEqual(result["unknown_ids"], 0)
            (root / "bad.jsonl").write_text(row("held out", "EVAL"))
            with self.assertRaises(ValueError):
                build(root / "bad.jsonl", root / "bad", vocab_size=512)
            (root / "bad.jsonl").write_text('{"role":"TRAIN","text":"x","sha256":"wrong"}\n')
            with self.assertRaises(ValueError):
                build(root / "bad.jsonl", root / "bad", vocab_size=512)


if __name__ == "__main__":
    unittest.main()
