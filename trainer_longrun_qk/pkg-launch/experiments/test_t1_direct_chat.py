"""Check the direct-answer input change against T1 fit 1563. No model scoring."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments import lean_reply, t1_arc_free as reply


def check_replacements(control, candidate):
    """Compare source coordinates before the trainer sorts complete turns by length."""
    def positions(rows):
        return reply.swap_positions([row[4] for row in rows], *reply.SWAP_QA)

    qa = positions(control)
    if positions(candidate) != qa:
        raise ValueError("QA2 slots moved")
    excluded = set(qa)
    used = {tuple(row[:2]) for row in control}
    donors = set()
    targets = 0
    for i, (old, new) in enumerate(zip(control, candidate, strict=True)):
        if i in excluded or old[2] not in (
                "smollm-rewrite-30k", "smol-summarize-5k", "smol-summarize-20k"):
            if old != new:
                raise ValueError(f"Changed retained slot {i}")
            continue
        key = tuple(new[:2])
        if key in used or key in donors or new[2] != "smol-magpie-ultra-short":
            raise ValueError(f"Expected fresh Magpie donor at {i}")
        donors.add(key)
        targets += new[4]
    if (len(donors), targets) != (2394, 394125):
        raise ValueError("Changed replacement budget")
    return qa


class TestDirectChat(unittest.TestCase):
    def test_stronger_prefix(self):
        def memory(raw):
            return SimpleNamespace(read_bytes=lambda: raw)

        def turns(count, targets):
            width, extra = divmod(targets, count)
            rows = [[0, i, "test", 5, width + (i < extra)] for i in range(count)]
            raw = b"".join(json.dumps(dict(prompt="start", reply="b"*(r-1))).encode()
                           + b"\n" for _, _, _, _, r in rows)
            return rows, raw

        rows, chat = turns(3500, 647597)
        _, qa = turns(7636, 352403)
        qa += b'{"prompt":"unused","reply":"unused"}\n'
        public = dict(rows=rows, targets=647597, stream_zhash=reply.digest(chat))
        manifest = dict(arm=reply.STRONG_ARM, parent_step=15872, chat=public)
        args = SimpleNamespace(fit=reply.STRONG_ARM, step=15872, reply_input_pin=None,
                               window512_manifest=memory(json.dumps(manifest).encode()),
                               chat=memory(chat), qa=memory(qa))
        tok = SimpleNamespace(encode=lambda text, add_special_tokens: SimpleNamespace(ids=[2]*len(text)))
        with patch.object(reply, "QA2", reply.digest(qa)):
            batches, recipe = reply.window512_training_data(args, lean_reply, tok)
            self.assertEqual((len(batches), recipe["batch_size"], lean_reply.BATCH), (928, 12, 8))
            self.assertTrue(all(len(x) == 12 for x, _ in batches))
            self.assertEqual(sum(recipe["update_targets"]), 1000000)
            self.assertEqual(recipe["input_binding"]["shared"], [7636, 352403])
            self.assertEqual(recipe["input_binding"]["chat"], [3500, 647597])
            self.assertFalse(reply.paired_endpoint(12288, args.fit, None))
            self.assertTrue(reply.paired_endpoint(15872, args.fit, None))
            with self.assertRaises(ValueError):
                reply.window512_identity(reply.SWAP_ARM, recipe["input_binding"])
            args.reply_input_pin = "0"*64
            with self.assertRaisesRegex(ValueError, "expected pairing"):
                reply.window512_training_data(args, lean_reply, tok)
            self.assertEqual(lean_reply.BATCH, 8)

            def concise(extra_prompt):
                short, _ = turns(7212, 647597)
                short[0][3] += extra_prompt
                data = b"".join(json.dumps(dict(prompt="a"*p, reply="b"*(r-1))).encode()
                                + b"\n" for _, _, _, p, r in short)
                public.update(rows=short, stream_zhash=reply.digest(data))
                args.fit = manifest["arm"] = reply.CONCISE_ARM
                args.window512_manifest = memory(json.dumps(manifest).encode())
                args.chat = memory(data)
                args.reply_input_pin = None
                return reply.window512_training_data(args, lean_reply, tok)

            batches, compact = concise(0)
            self.assertTrue(all(len(x) == 16 for x, _ in batches))
            self.assertEqual((len(batches), compact["turns"], compact["targets"]), (928, 14848, 1000000))
            self.assertEqual(compact["qa2_targets"], recipe["qa2_targets"])
            self.assertNotEqual(compact["input_binding"]["pairing"], recipe["input_binding"]["pairing"])
            with self.assertRaises(ValueError):
                reply.window512_identity(reply.STRONG_ARM, compact["input_binding"])
            with self.assertRaisesRegex(ValueError, "concise"):
                concise(100)

    def test_matched_fit(self):
        # Synthetic lengths with the real counts. Exercise the unmodified
        # loader, substitution, answer masking, batching and input identity.
        def memory(raw):
            return SimpleNamespace(read_bytes=lambda: raw)

        def stream(rows):
            return b"".join(json.dumps(dict(prompt="a"*p, reply=" b"+"c"*(r-3))).encode()
                            + b"\n" for _, _, _, p, r, *_ in rows)

        slots = [[0, i, "smol-summarize-5k", 4, 45 + (i < 1274)] for i in range(2638)]
        keep = [[1, i, "smol-contraints", 4, 203 + (i < 315)] for i in range(2392)]
        old = [[2, i, "smollm-rewrite-30k", 9, 164 + (i < 1509)] for i in range(2394)]
        new = [[3, i, "smol-magpie-ultra-short", 5, 164 + (i < 1509)] for i in range(2394)]
        control, direct = slots + keep + old, slots + keep + new
        expected = check_replacements(control, direct)
        qa = stream(slots)
        tok = SimpleNamespace(encode=lambda text, add_special_tokens: SimpleNamespace(ids=[2]*len(text)))

        def prepare(rows):
            raw = stream(rows)
            chat = dict(rows=rows, targets=1000000, stream_zhash=reply.digest(raw))
            manifest = dict(arm=reply.CHAT1M_ARM, parent_step=15872, chat=chat)
            args = SimpleNamespace(fit=reply.SWAP_ARM, step=15872, reply_input_pin=None,
                                   window512_manifest=memory(json.dumps(manifest).encode()),
                                   chat=memory(raw), qa=memory(qa))
            with patch.object(reply, "QA2", reply.digest(qa)):
                return reply.window512_training_data(args, lean_reply, tok)[1]

        a, b = prepare(control), prepare(direct)
        for recipe in (a, b):
            binding = recipe["input_binding"]
            self.assertEqual(binding["positions"], expected)
            self.assertEqual(binding["chat"], [4786, 880016])
            self.assertEqual(binding["shared"], [2638, 119984])
            self.assertEqual(recipe["updates"], 928)
            self.assertEqual(sum(recipe["update_targets"]), 1000000)
            self.assertNotIn("ul_weight", recipe)
        self.assertNotEqual(a["input_binding"]["pairing"], b["input_binding"]["pairing"])
        with self.assertRaisesRegex(ValueError, "retained"):
            check_replacements(control, slots + keep[::-1] + new)
        with self.assertRaisesRegex(ValueError, "fresh"):
            check_replacements(control, direct[:-1] + [new[-2]])
