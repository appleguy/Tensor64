"""CPU tests: opt-in --accum-ramp A0:R in train_t64cs (default off, step-indexed)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.t64_quality import train_t64cs as trainer

ARCH = {"d_model": 16, "n_heads": 2, "n_kv_heads": 1, "head_dim": 8,
        "n_physical_layers": 1, "loops": 1, "shared_ffn_hidden": 16,
        "num_experts": 2, "expert_ffn_hidden": 8, "top_k": 1,
        "use_moe": False, "use_engram": False}
BATCH, SEQ = 1, 8


def run(root: Path, name: str, extra, *, arch_file=None):
    data_dir = root / "data"
    if not data_dir.exists():
        data_dir.mkdir()
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        vocab = {"<|endoftext|>": 0, **{f"w{i}": i for i in range(1, 64)}}
        tok_dir = data_dir / "tokenizer"
        tok_dir.mkdir()
        Tokenizer(WordLevel(vocab, unk_token="w1")).save(str(tok_dir / "tokenizer.json"))
        data = np.tile(np.arange(1, 32, dtype=np.uint16), 16)
        for train_name, val_name in trainer.SOURCES.values():
            data.tofile(data_dir / train_name)
            data.tofile(data_dir / val_name)
    save = root / name
    arch_args = ["--arch-file", str(arch_file)] if arch_file is not None else ["--arch", json.dumps(ARCH)]
    argv = ["train_t64cs.py", "--data-dir", str(data_dir), "--save-dir", str(save),
            "--batch-size", str(BATCH), "--seq-len", str(SEQ), "--mix", "fineweb=1.0",
            "--device", "cpu", "--no-persona-eval", "--log-every", "1", "--val-every", "100",
            "--val-seqs", "1", "--ckpt-every", "100", "--warmup", "0", "--qat-start-frac", "1.0",
            "--seed", "7", *arch_args, *extra]
    old = sys.argv
    sys.argv = argv
    try:
        trainer.main()
    finally:
        sys.argv = old
    return [json.loads(l) for l in (save / "progress.jsonl").read_text().splitlines()]


class Tests(unittest.TestCase):
    def test_flag_absent_is_deterministic_and_has_no_accum_key(self):
        with tempfile.TemporaryDirectory() as d:
            a = run(Path(d), "a", ["--steps", "6", "--grad-accum", "2"])
            b = run(Path(d), "b", ["--steps", "6", "--grad-accum", "2"])
            self.assertEqual([r["loss"] for r in a], [r["loss"] for r in b])
            self.assertTrue(all("accum" not in r for r in a))

    def test_ramp_tokens_and_accum(self):
        with tempfile.TemporaryDirectory() as d:
            rows = run(Path(d), "r", ["--steps", "6", "--grad-accum", "4", "--accum-ramp", "1:3"])
            unit = BATCH * SEQ
            self.assertEqual([r["accum"] for r in rows], [1, 1, 1, 4, 4, 4])
            self.assertEqual(rows[2]["tokens_seen"], 3 * unit)
            self.assertEqual(rows[5]["tokens_seen"], 3 * unit + 3 * 4 * unit)

    def test_validation(self):
        with tempfile.TemporaryDirectory() as d:
            for bad in ("4:3", "0:3", "1:6", "1:0", "x"):
                with self.assertRaises(SystemExit):
                    run(Path(d), "v", ["--steps", "6", "--grad-accum", "4", "--accum-ramp", bad])


if __name__ == "__main__":
    unittest.main()
