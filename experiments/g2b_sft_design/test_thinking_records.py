"""CPU tests for short-thinking spans: tokenizer round-trip, supervised masks, and the record builder.

The teacher is a tiny fake: one token per byte plus <|im_end|>, so no GPU or Nemotron weights are needed.
The student tokenizer is the frozen D640 8K ABI; tests skip when the private artifact is absent.
"""
import gzip
import hashlib
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path

from experiments.g2b_sft_design.templates import (ASSISTANT, EOS, IGNORE, THINK_END, THINK_START, chat, load_tokenizer,
                                                  text_ids)
from experiments.g2b_tokenizer.train import byte_alphabet
from experiments.g2b_sft_design.posttrain.nemotron_short_think import (answer_prompt, close_think, load_ids,
                                                                       short_think, strip_opener)

TOKENIZER = Path("/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json")
SHA = "27ac228a"  # plan-pinned d640-8k-frozen prefix (full sha checked by size/ABI below)
BUILD = Path(__file__).resolve().parent / "posttrain" / "build_records.py"


def fake_teacher_tokenizer(vocab, extra=()):
    """One token per byte plus <|im_end|> as id 256, and `extra` (id, content, special) added tokens."""
    return {"model": {"vocab": vocab},
            "added_tokens": [{"id": 256, "content": "<|im_end|>", "special": True}]
                            + [{"id": i, "content": c, "special": s} for i, c, s in extra]}


def teacher_rows(vocab, alphabet, text, eot=None):
    ids = [vocab[alphabet[b]] for b in text.encode()]
    top = ([([x]) for x in ids], [[-0.01] for _ in ids])
    if eot is not None:
        ids = ids + [eot]
        top[0].append([eot])
        top[1].append([-0.01])
    return ids, top


class ThinkingTemplatesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not TOKENIZER.exists():
            raise unittest.SkipTest("frozen D640 8K tokenizer unavailable")
        if hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()[:8] != SHA:
            raise AssertionError("frozen D640 8K tokenizer SHA mismatch")
        cls.tok = load_tokenizer(TOKENIZER)

    def test_delimiters_round_trip_through_tokenizer(self):
        turns = [("user", "hi"), ("assistant", {"think": " short thought ", "text": "answer"})]
        ids, y = chat(self.tok, turns)
        text = self.tok.decode(ids, skip_special_tokens=False)
        self.assertIn("<|t64_think_start|>", text)
        self.assertIn("<|t64_think_end|>", text)
        self.assertEqual((ids.count(THINK_START), ids.count(THINK_END)), (1, 1))
        self.assertLess(ids.index(THINK_START), ids.index(THINK_END))

    def test_thinking_mask_positions(self):
        turns = [("user", "hi"), ("assistant", {"think": "thought", "text": "answer"})]
        ids, y = chat(self.tok, turns)
        a = len(ids) - 1 - ids[::-1].index(ASSISTANT)
        t_start, t_end = a + 1, ids.index(THINK_END, a + 2)
        think_n = t_end - t_start - 1
        self.assertEqual(ids[a + 1], THINK_START)
        self.assertEqual(ids[t_end], THINK_END)
        # y index i is the target for input ids[i]: THINK_START at a, think tokens then, answer after THINK_END.
        self.assertEqual(y[a], THINK_START)
        self.assertTrue(all(v != IGNORE for v in y[a + 1:a + 1 + think_n]))
        self.assertEqual(y[t_end - 1], THINK_END)
        answer = text_ids(self.tok, "answer")
        self.assertEqual(y[t_end:t_end + len(answer)], answer)
        self.assertEqual(y[-1], EOS)
        self.assertTrue(all(v == IGNORE for v in y[:a]))  # BOS, USER, user text, EOT masked

    def test_plain_assistant_turn_unchanged(self):
        turns = [("user", "hi"), ("assistant", "answer")]
        ids, y = chat(self.tok, turns)
        a = ids.index(ASSISTANT)
        self.assertNotIn(THINK_START, ids)
        answer = text_ids(self.tok, "answer")
        self.assertEqual(y[a:a + len(answer)], answer)
        self.assertEqual(y[a + len(answer)], EOS)
        self.assertEqual(y[-1], EOS)
        self.assertTrue(all(v == IGNORE for v in y[:a]))
        with self.assertRaises(ValueError):
            chat(self.tok, [("user", "hi"), ("assistant", {"think": "  ", "text": "a"})])


class BuildRecordsThinkingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not TOKENIZER.exists():
            raise unittest.SkipTest("frozen D640 8K tokenizer unavailable")
        cls.tok = load_tokenizer(TOKENIZER)
        alphabet = byte_alphabet()
        vocab = {g: i for i, (_, g) in enumerate(alphabet.items())}
        cls.tmp = tempfile.TemporaryDirectory(dir="/Volumes/NVM/AI_Agent_Runtime/tmp")
        cls.dir = Path(cls.tmp.name)
        cls.alphabet, cls.vocab = alphabet, vocab
        (cls.dir / "teacher.json").write_text(json.dumps(fake_teacher_tokenizer(vocab)))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def build(self, items, extra=()):
        self.dir.joinpath("items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
        self.dir.joinpath("supply.jsonl").write_text("")
        self.dir.joinpath("teacher.json").write_text(json.dumps(fake_teacher_tokenizer(self.vocab, extra)))
        out = self.dir / "out"
        argv = sys.argv
        sys.argv = ["build_records.py", "--teacher", str(self.dir / "items.jsonl"), "--supply", str(self.dir / "supply.jsonl"),
                    "--tokenizer", str(TOKENIZER), "--teacher-tokenizer", str(self.dir / "teacher.json"), "--out", str(out)]
        try:
            runpy.run_path(str(BUILD), run_name="__main__")
        finally:
            sys.argv = argv
        records = [json.loads(l) for l in (out / "records.jsonl").read_text().splitlines() if l.strip()]
        info = json.loads((out / "build.json").read_text())
        kd_path = out / "kd.jsonl.gz"
        kd = [json.loads(l) for l in gzip.open(kd_path, "rt").read().splitlines() if l.strip()] if kd_path.exists() else []
        return records, info, kd

    def item(self, ident, think, answer, close=None):
        rows = []
        th = teacher_rows(self.vocab, self.alphabet, think) if think else None
        an, top = teacher_rows(self.vocab, self.alphabet, answer, eot=256)
        r = {"id": ident, "prompt": "hi", "answer": answer, "ids": an, "top": top, "finish": "eos"}
        if th:
            r["think"] = {"ids": th[0], "top": th[1], "natural": True,
                          "close": close or {"top": [[256], [-0.01]]}}
        rows.append(r)
        return r

    def test_thinking_record_keeps_delimiters_and_masks_kd(self):
        records, info, kd = self.build([self.item("p1", "Think. Done.", "Answer is two.")])
        self.assertEqual(len(records), 1)
        turns = records[0]["turns"]
        self.assertIsInstance(turns[1][1], dict)
        self.assertEqual(turns[1][1]["think"], "Think. Done.")
        self.assertEqual(turns[1][1]["text"], "Answer is two.")
        ids, y = chat(self.tok, [(r, t) for r, t in turns])
        a = ids.index(ASSISTANT)
        t_end = ids.index(THINK_END, a + 2)
        self.assertEqual(ids[a + 1], THINK_START)
        self.assertEqual(y[a], THINK_START)  # CE-only transition
        rows = {row[0] for row in kd[0]["kd"]}
        self.assertTrue(rows, "aligned thinking positions expected")
        self.assertNotIn(a, rows)  # THINK_START never takes soft KD
        think_rows = {r for r in rows if r < t_end - 1}
        answer_rows = rows - think_rows
        self.assertTrue(think_rows, "aligned thinking positions expected")
        self.assertTrue(all(r >= t_end for r in answer_rows))  # no KD on the THINK_END transition
        self.assertIn(len(ids) - 1, answer_rows)  # final answer position predicts EOS from the teacher's EOT
        self.assertGreater(info["t_think_kept"], 0)
        self.assertEqual(info["kd_think_pos"], len(think_rows))

    def test_records_without_thinking_build_unchanged(self):
        records, info, _ = self.build([self.item("p2", None, "Answer is two.")])
        self.assertEqual(records[0]["turns"][1][1], "Answer is two.")
        ids, _ = chat(self.tok, [(r, t) for r, t in records[0]["turns"]])
        self.assertNotIn(THINK_START, ids)
        self.assertEqual(info["t_think_kept"], 0)

    def test_span_filters(self):
        short = "x y z"  # < 5 student tokens
        long = " ".join(f"word{i}" for i in range(60))
        records, info, _ = self.build([self.item("p3", short, "Answer is two."), self.item("p4", long, "Answer is two.")])
        self.assertEqual(records, [])
        self.assertEqual(info["t_drop_think_short"], 1)
        self.assertEqual(info["t_drop_think_long"], 1)

    def test_natural_close_maps_added_close_token_to_think_end(self):
        # Nemotron carries </think> as a non-special added token: it must still become THINK_END, not "</think>" text.
        extra = ((257, "</think>", False),)
        records, _, kd = self.build([self.item("p5", "A short thought here about it.", "Answer is two.",
                                               close={"top": [[257], [-0.01]]})], extra=extra)
        self.assertEqual(len(records), 1)
        ids, _ = chat(self.tok, [(r, t) for r, t in records[0]["turns"]])
        a = ids.index(ASSISTANT)
        t_end = ids.index(THINK_END, a + 2)
        rows = {row[0]: row[1] for row in kd[0]["kd"]}
        self.assertIn(t_end - 1, rows, "THINK_END needs soft KD from the natural close")
        self.assertIn(THINK_END, rows[t_end - 1])
        self.assertNotIn(text_ids(self.tok, "</think>")[0], rows[t_end - 1])

    def test_thinking_span_keeps_markup_candidates(self):
        # A thinking span keeps its own punctuation, so a `*` candidate is a real target (the answer strips markdown).
        records, _, kd = self.build([self.item("p6", "Score *5* of ten here.", "Answer is two.")])
        self.assertEqual(len(records), 1)
        ids, _ = chat(self.tok, [(r, t) for r, t in records[0]["turns"]])
        a = ids.index(ASSISTANT)
        t_end = ids.index(THINK_END, a + 2)
        stars = [k for k, t in enumerate(ids[a + 2:t_end]) if self.tok.decode([t]) == "*"]
        if not stars:
            self.skipTest("student tokenizer has no single '*' token")
        rows = {row[0]: row[1] for row in kd[0]["kd"]}
        y = a + 1 + stars[0]
        self.assertIn(y, rows, "markup inside a thinking span must not drop the aligned KD row")
        self.assertIn(ids[a + 2 + stars[0]], rows[y])


class ShortThinkDriverTest(unittest.TestCase):
    def test_natural_close_kept_and_close_row_recorded(self):
        tops = ([[7], [8], [99]], [[-0.1], [-0.2], [-0.3]])
        th = short_think([7, 8, 99], tops, lambda i: chr(97 + i), 99, max_tokens=36)
        self.assertTrue(th['natural'])
        self.assertEqual((th['ids'], th['text'] if 'text' in th else None), ([7, 8], None))
        self.assertEqual(th['close']['top'], [[99], [-0.3]])

    def test_capped_span_truncates_to_complete_sentence(self):
        ids = list(range(40))
        tops = ([ids], [[-0.1] for _ in ids])
        pieces = [f'w{i}. ' for i in range(40)]
        th = short_think(ids, tops, lambda i: pieces[i], 99, max_tokens=36)
        self.assertFalse(th['natural'])
        self.assertEqual(len(th['ids']), 35)
        kept = ''.join(pieces[:35]).strip()
        self.assertTrue(kept.endswith('.'))
        self.assertEqual(kept, ' '.join(f'w{i}.' for i in range(35)))

    def test_thirty_tokens_without_boundary_drops(self):
        ids = list(range(40))
        tops = ([ids], [[-0.1] for _ in ids])
        pieces = ['w. '] * 10 + ['x'] * 26  # only one complete boundary at 10 tokens
        self.assertIsNone(short_think(ids, tops, lambda i: pieces[i], 99, max_tokens=36))
        self.assertIsNone(close_think(['word '] * 40, 36))

    def test_comma_fallback_needs_fifteen_tokens(self):
        pieces = ['x, '] * 16 + ['y'] * 20
        self.assertEqual(close_think(pieces, 36)['tokens'], 15)
        self.assertIsNone(close_think(['x, '] * 14 + ['y'], 36))

    def test_answer_prefix_closes_span(self):
        self.assertEqual(answer_prompt('P', 'think'), 'P<think>think</think>\n')

    def test_close_think_takes_latest_first_tier_boundary(self):
        # '.'/';'/newline are one tier: the newline at token 20 wins over the earlier period at token 12.
        pieces = ['a. '] * 13 + ['b'] * 7 + ['\n'] + ['c']
        self.assertEqual(close_think(pieces, 36)['tokens'], 20)

    def test_strip_opener_drops_a_generated_think_opener(self):
        tops = ([[12], [7], [8]], [[-0.1], [-0.2], [-0.3]])
        ids, (tids, tlps) = strip_opener([12, 7, 8], tops, lambda i: {12: '<think>', 7: 'a', 8: 'b'}[i])
        self.assertEqual((ids, tids, tlps), ([7, 8], [[7], [8]], [[-0.2], [-0.3]]))

    def test_load_ids_reads_non_special_close_and_eot(self):
        tj = {"model": {"vocab": {}}, "added_tokens": [
            {"id": 11, "content": "<|im_end|>", "special": True},
            {"id": 13, "content": "</think>", "special": False}]}
        with tempfile.TemporaryDirectory(dir="/Volumes/NVM/AI_Agent_Runtime/tmp") as d:
            p = Path(d) / "tokenizer.json"
            p.write_text(json.dumps(tj))
            self.assertEqual(load_ids(p), (11, 13))  # phase 2 can stop on the EOT and phase 1 on the close


if __name__ == "__main__":
    unittest.main()
