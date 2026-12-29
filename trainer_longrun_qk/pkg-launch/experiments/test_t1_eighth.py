"""CPU checks for the complementary one-in-eight paired reply fits."""
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from experiments import t1_arc_free as reply


def digest(data):
    return subprocess.check_output(["zhash", "-"], input=data).decode().split()[0]


def pack(data):
    return json.dumps(data, separators=(",", ":")).encode()


class Eighth(unittest.TestCase):
    def setUp(self):
        self.arms = ("qa2-public-eighth-a", "qa2-public-eighth-b")
        self.slots = [4 * i + i % 4 for i in range(166)]
        self.a = [self.slots[2 * i + int(i in (30, 46, 75))] for i in range(83)]
        self.b = [i for i in self.slots if i not in self.a]
        remaining = [i for i in range(666) if i not in self.slots]
        long = set(self.a[:70] + self.b[:71] + remaining[:342])
        lengths = [41 if i in long else 40 for i in range(666)]
        chat = [dict(prompt=[10, i + 32], reply=[20] * (n - 1) + [1]) for i, n in enumerate(lengths)]
        self.qa2 = [dict(prompt=[11, i + 32], reply=[21] * (n - 1) + [1]) for i, n in enumerate(lengths)]
        self.qa2 += [dict(prompt=[11, 800], reply=[21, 1])] * (reply.QA2_ROWS - len(self.qa2))
        self.public = [dict(slot=i, prompt=[12, i + 32, 11], reply=[22] * (lengths[i] - 1) + [1])
                       for i in self.slots]
        self.raw = {name: b"\n".join(map(pack, rows))
                    for name, rows in (("chat", chat), ("qa", self.qa2), ("quarter", self.public))}
        self.stream_pin = digest(self.raw["quarter"])
        self.update_targets = [sum(lengths[i:i + 8]) for i in range(0, 666, 8)]
        self.baseline_pin = digest(pack(dict(qa2_rows=list(range(666)), update_targets=self.update_targets)))
        self.groups = []
        self.trainer = SimpleNamespace(BATCH=8, SEED=181218, PEAK_LR=.00016, digest=digest,
                                       encode_turn=lambda tok, prompt, reply: (prompt, reply),
                                       collate=self.collate)

    def collate(self, batch):
        self.groups.append(batch)
        labels = sum(len(target) for _, target in batch)
        width = max(len(prompt) + len(target) - 1 for prompt, target in batch)
        return (SimpleNamespace(numel=lambda: width * len(batch)),
                SimpleNamespace(ne=lambda _: SimpleNamespace(sum=lambda: labels)))

    def fit(self, arm):
        self.groups.clear()
        pins = {"chat": reply.PUBLIC_CHAT, "qa": reply.QA2, "quarter": self.stream_pin}

        def checked(path, pin):
            self.assertEqual(pin, pins[path])
            return self.raw[path]

        args = SimpleNamespace(fit=arm, chat="chat", qa="qa", quarter="quarter", quarter_stream_pin=self.stream_pin,
                               reply_input_pin=None)
        with (patch.object(reply, "checked", side_effect=checked),
              patch.object(reply, "CHAT_ARC_PAIRING", self.baseline_pin)):
            _, recipe = reply.chat_training_data(args, self.trainer, None)
        return recipe

    def test_both_arms_are_complementary_and_keep_all_84_update_counts(self):
        for arm, slots, public_targets in zip(self.arms, (self.a, self.b), (3390, 3391), strict=True):
            with self.subTest(arm=arm):
                recipe = self.fit(arm)
                self.assertEqual(recipe["replacement_slots"], slots)
                self.assertEqual(recipe["update_targets"], self.update_targets)
                self.assertEqual(sum(self.update_targets), 27123)
                self.assertEqual(recipe["public_targets"], public_targets)
                self.assertEqual(recipe["qa2_targets"], 27123 - public_targets)
                self.assertEqual([len(batch) for batch in self.groups], [8] * 83 + [2])
                self.assertEqual([sum(p[0] == 12 for p, _ in batch) for batch in self.groups], [1] * 83 + [0])
                expected = self.qa2[:666]
                public = {row["slot"]: row for row in self.public}
                for slot in slots:
                    expected[slot] = public[slot]
                self.assertEqual([turn for batch in self.groups for turn in batch],
                                 [(row["prompt"], row["reply"]) for row in expected])
                pairing = dict(base_pairing=self.baseline_pin, quarter_stream=self.stream_pin,
                               replacement_slots=slots, update_targets=self.update_targets)
                self.assertEqual(recipe["input_binding"]["pairing"], digest(pack(pairing)))
        self.assertEqual(sorted(self.a + self.b), self.slots)

    def test_quarter_still_uses_all_donors_and_eighth_target_budget_is_checked(self):
        quarter = self.fit(reply.QUARTER_ARM)
        self.assertEqual(quarter["replacement_slots"], self.slots)
        self.assertEqual(quarter["public_targets"], 6781)
        # Toggle a pair with different reply lengths, preserving quarter totals.
        other = next(i for i in range(83)
                     if len(self.public[2 * i]["reply"]) != len(self.public[2 * i + 1]["reply"]))
        with patch.object(reply, "EIGHTH_SWAPS", tuple(set(reply.EIGHTH_SWAPS) ^ {other})):
            with self.assertRaisesRegex(ValueError, "supervised public targets"):
                self.fit(self.arms[0])

    def test_score_checks_exact_1454_stream_arm_and_pairing(self):
        for arm, other in (self.arms, self.arms[::-1]):
            pair_pin = "a" * 64
            checkpoint = Path("parent/step-012288.pt")
            args = SimpleNamespace(step=12288, checkpoint=checkpoint, reply_arm=arm,
                                   reply_input=reply.EIGHTH_PLAN, reply_input_pin=pair_pin,
                                   quarter_stream_pin=reply.EIGHTH_STREAM)
            state = dict(revision="revision", source_sha256="source")
            parent = dict(step=args.step, revision=state["revision"], source=state["source_sha256"],
                          engine=reply.ENGINE, tokenizer=reply.PYRA, checkpoint=str(checkpoint))
            recipe = reply.quarter_identity(reply.EIGHTH_STREAM, pair_pin, arm)
            child = dict(parent=parent, adaptation=recipe, optimizer={"state": {0: {"step": 84}}},
                         model={"weight": "child"})
            tied = object()
            model = SimpleNamespace(parameters=lambda: [tied], load_state_dict=Mock(),
                                    lm_head=SimpleNamespace(weight=tied),
                                    model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=tied)))
            lm = SimpleNamespace(model=model)
            with patch.object(reply.torch, "load", return_value=child):
                self.assertEqual(reply.load_child(args, state, lm, {}, Path("child/reply.pt")), recipe)
                for field, value in (("reply_arm", other), ("reply_input_pin", "b" * 64),
                                     ("quarter_stream_pin", "b" * 64)):
                    with self.subTest(arm=arm, field=field), patch.object(args, field, value):
                        with self.assertRaises(ValueError):
                            reply.load_child(args, state, lm, {}, Path("child/reply.pt"))
                model.load_state_dict.assert_called_once_with(child["model"], strict=True)


if __name__ == "__main__":
    unittest.main()
