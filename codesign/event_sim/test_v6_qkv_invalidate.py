"""Adversarial clean-tag tests for ordered read-only V6QT landings."""
import unittest
from pathlib import Path

from . import v6_qkv_invalidate as inv


def challenge(arm, plan, *, lifted=False, preload=True, skip=None):
    """Independent direct-map replay. Seed every index with the stale *first*
    line it will read. This maximizes possible initial stale hits. Each band
    is a fresh PI generation. Non-payload traffic is omitted deliberately.
    """
    sequence = list(inv.reads(arm, lifted))
    occupied = {}
    if preload:
        for _, _, lines in sequence:
            for addr in lines:
                occupied.setdefault(addr & 8191, (addr, "stale"))
    opened = set()
    for name, base, lines in sequence:
        if name not in opened:
            opened.add(name)
            for offset, size in plan[name]["ranges"]:
                for addr in range(base+offset, base+offset+size, 16):
                    if skip == (name, addr):
                        continue
                    i = addr & 8191
                    if i in occupied and occupied[i][0] == addr:
                        del occupied[i]
        for addr in lines:
            i = addr & 8191
            if i in occupied and occupied[i][0] == addr and occupied[i][1] != name:
                return name, addr
            occupied[i] = (addr, name)
    return None


class InvalidateTest(unittest.TestCase):
    def test_guest_order(self):
        src = (Path(__file__).resolve().parents[2] / "benchmarks/n64/v6_qkv_train/plan.h")
        if not src.exists():
            self.skipTest("sparse checkout omits guests")
        source = src.read_text()
        inv.validate_plan(source)
        for altered in (source.replace("0x477f00", "0x477e00"),
                        source.replace("20,1,2", "20,2,1"),
                        source.replace("TRAIN_GUARD=64", "TRAIN_GUARD=16")):
            with self.assertRaises(ValueError):
                inv.validate_plan(altered)

    def test_unknown_or_dirty(self):
        with self.assertRaises(ValueError):
            inv.Tags("dirty")
        with self.assertRaises(ValueError):
            inv.lines(17, "v")
        self.assertEqual(inv.overlap("unknown_clean", "v"), list(range(0, 8192, 16)))
        self.assertEqual(inv.overlap("unknown_clean", "q4"), list(inv.lines(0, "q4")))

    def test_same_slot(self):
        q = inv.lines(0, "q4")
        self.assertEqual((len(q), q[:2], q[-1]), (48, (1152, 1168), 28400))
        self.assertEqual(inv.overlap("q4", "q4"), list(q))
        self.assertEqual(inv.overlap("q4", "v"), list(q[:12]))
        self.assertEqual(inv.overlap("v", "q4"), [])
        self.assertEqual(inv.overlap("v", "v"), [])
        # Reading the tail first invalidates the forward-order proof.
        tags = inv.Tags()
        tags.consume(inv.lines(0, "v"))
        self.assertEqual(len(tags.consume(range(44032, 52224, 16))), 512)

    def test_address_and_fragment_order(self):
        stages = sorted((addr - 64, addr + (28416 if not i else 52224) + 64)
                        for i, addr in enumerate(inv.SLOTS))
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(stages, stages[1:])))
        self.assertEqual([x % 8192 for x in inv.SLOTS], [0xb80] + [0x1f00]*4)
        for arm in ("l", "t"):
            events = list(inv.reads(arm))
            self.assertEqual([n for n, _, _ in events if n[0] in "QK"], list(inv.QK))
            for band in range(4):
                base = inv.SLOTS[band or 4]
                v = [lines for n, _, lines in events if n == f"V{band}"]
                self.assertEqual([a for segment in v for a in segment],
                                 list(range(base, base + 52224, 16)))
                for segment in v:
                    self.assertEqual(len({inv.index(a) for a in segment}), 512)

    def test_full_stale_and_omissions(self):
        for arm in ("l", "t"):
            for lifted in (False, True):
                for preload in (False, True):
                    tags = inv.Tags("unknown_clean" if preload else "clean")
                    plan = inv.layer(tags, arm, lifted)["plan"]
                    self.assertIsNone(challenge(arm, plan, lifted=lifted, preload=preload))
        # An adversary exercising each class of required hit defeats omission.
        for arm, owner in (("l", "Q0"), ("l", "Q1"), ("l", "Q4"),
                           ("l", "K0"), ("l", "V0"), ("t", "V0"), ("t", "O4")):
            plan = inv.layer(inv.Tags("unknown_clean"), arm)["plan"]
            hit = plan[owner]
            lost = owner, hit["base"] + hit["ranges"][0][0]
            self.assertEqual(challenge(arm, plan, skip=lost), lost)

    def test_plans_and_reclaim(self):
        score = inv.score()
        self.assertEqual(score["metrics"]["timed_reference_lines"], 10560)
        self.assertEqual(score["metrics"]["timed_qk_and_v_only_lines"], 10512)
        self.assertEqual(score["metrics"]["once_guarded_claim_lines"], 14872)
        cases = score["cases"]
        self.assertEqual(cases["clean"]["l"]["totals"]["timed"], 144)
        self.assertEqual(cases["unknown_clean"]["l"]["totals"]["timed"], 192)
        for entry in cases.values():
            self.assertEqual(entry["t"]["totals"]["timed"], 0)
            for arm in entry.values():
                self.assertEqual(arm["totals"]["post_o"], 96)
                self.assertEqual(arm["totals"]["timed_v"], 0)
        self.assertEqual(cases["after_o"]["l"]["totals"]["pre"], 48)
        self.assertEqual(cases["after_o"]["t"]["totals"]["pre"], 0)

    def test_segment_must_cover_all_indices(self):
        tags = inv.Tags()
        q4 = inv.lines(inv.SLOTS[0], "q4")
        tags.consume(q4)
        tags.consume(range(inv.SLOTS[4], inv.SLOTS[4] + 7 * 1088, 16))
        self.assertTrue(tags.consume(q4))


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.217
