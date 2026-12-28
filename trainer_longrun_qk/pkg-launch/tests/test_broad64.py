"""Small deterministic checks of the base completion interface."""
import unittest
from types import SimpleNamespace
import torch
try:
    from experiments.native_lm_eval import NativeLM, broad_requests, broad_answers
except ModuleNotFoundError as exc:
    if exc.name not in {"lm_eval", "tokenizers"}:
        raise
    raise unittest.SkipTest("Requires the native evaluation runtime") from exc


class Scripted:
    vocab = SimpleNamespace(eos=2)
    eot_token_id = 2
    max_length = 512
    batch_size = 4
    first_line = NativeLM.first_line

    def __init__(self):
        self.tokenizer = self
        self.seen = []

    def tok_encode(self, s):
        return [int(s[0])] * len(s)

    def decode(self, ids, **kwargs):
        return "".join({201: "\n", 917: ".\n", 10: " ", 11: "word"}[t] for t in ids)

    def _logits(self, batch):
        planned = {3: [201, 10, 11, 917], 4: [201, 2], 5: [11, 11], 6: [2]}
        result = torch.zeros((len(batch), max(map(len, batch)), 918))
        for i, seq in enumerate(batch):
            self.seen.append((seq[0], len(seq)))
            n = sum(t != seq[0] for t in seq)
            result[i, len(seq)-1, planned[seq[0]][n]] = 1.
        return result


class BroadTests(unittest.TestCase):
    def test_leading_lf_merged_stop_eos_and_exact_limits(self):
        lm = Scripted()
        docs = {str(i): str(i)*length for i, length in zip([3, 4, 5, 6], [124, 96, 126, 127])}
        a, b, c, d = broad_answers(lm, docs)["records"]
        self.assertEqual((a["text"], a["ids"], a["end"], a["first_lf"]), ("\n word.", [201, 10, 11, 917], "lf", 1))
        self.assertEqual((b["text"], b["ids"], b["end"]), ("\n", [201, 2], "eos"))
        self.assertEqual((c["text"], c["ids"], c["end"]), ("wordword", [11, 11], "cap"))
        self.assertEqual((d["text"], d["ids"], d["end"]), ("", [2], "eos"))
        self.assertEqual(max(n for _, n in lm.seen), 127)
        with self.assertRaises(ValueError):
            lm.first_line(["3"*128], total=128)

    def test_compass_content_id_201_and_merged_line_break(self):
        lm = Scripted()
        lm.vocab = SimpleNamespace(eos=0)
        lm.first_line = lambda *a, **kw: [dict(tokens=[201, 917], stop=649, reason="lf", text="test")]
        [row] = broad_answers(lm, {"b01": "3"})["records"]
        self.assertEqual((row["first_lf"], row["terminal_id"], row["ids"]), (3, 649, [201, 917, 649]))

    def test_historical_first_line_behavior_still_stops_at_blank(self):
        a = Scripted().first_line(["3"], cap=40)[0]
        self.assertEqual((a["text"], a["stop"], a["tokens"]), ("", 201, []))

    def test_no_rubrics_or_truncation(self):
        payload = "".join(f"b{i:02d}\tPlease write {i}.\n" for i in range(1, 65)).encode()
        self.assertEqual(broad_requests(payload)["b02"], "Question: Please write 2.\nAnswer:")
        self.assertEqual(broad_requests(payload, bare=True)["b02"], "Please write 2.\n")
        for bad in [payload + b"b65\tMore\n", payload.replace(b"b01", b"b02"),
                    payload.replace(b"write", b"write\tlabel")]:
            with self.assertRaises(ValueError):
                broad_requests(bad)
