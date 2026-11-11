"""CPU-only adversarial tests for the order-independent held-out selector."""
import hashlib
import unittest
from pathlib import Path
from unittest import mock

from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum import build_stream_panel as panel
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.stream_documents import FAMILIES


class TestPanelSelection(unittest.TestCase):
    def test_bottom_hash_over_whole_family_independent_of_shard_order(self):
        corpus = {f: [f"{f}:document:{i}" for i in range(35)] for f in FAMILIES}
        quotas = {"fineweb": 3, "tinystories": 2, "instruct": 2}
        calls = []

        def read(path, _tokenizer):
            family = path.stem.removeprefix("train_")
            calls.append((family, len(corpus[family])))
            yield from corpus[family]

        def rank(text):
            h = panel.digest(text)
            return int.from_bytes(
                hashlib.sha256(f"1996:{h}".encode("ascii")).digest()[:8], "big"
            )

        with mock.patch.object(panel, "documents", side_effect=read):
            result = panel.select(Path("unused"), None, quotas, modulus=1)
            for family in FAMILIES:
                corpus[family].reverse()
            reversed_result = panel.select(Path("unused"), None, quotas, modulus=1)

        self.assertEqual(result, reversed_result)
        self.assertEqual(len(calls), len(FAMILIES) * 2)
        for family in FAMILIES:
            actual = [r["text"] for r in result if r["family"] == family]
            expected = sorted(corpus[family], key=rank)[:quotas[family]]
            self.assertEqual(actual, expected)
        self.assertEqual(len({r["sha256"] for r in result}), len(result))

    def test_quota_enforced_after_full_scan(self):
        with mock.patch.object(panel, "documents", return_value=iter(["only one"])):
            with self.assertRaisesRegex(ValueError, "not enough unique documents"):
                panel.select(Path("unused"), None, {f: 2 for f in FAMILIES}, modulus=1)


if __name__ == "__main__":
    unittest.main()
