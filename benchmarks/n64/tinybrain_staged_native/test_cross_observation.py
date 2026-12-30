"""Ordinary b18 split KEEP with one carried down descriptor per live fill."""
import re
import unittest

import plan_observation as observe
from test_op6_observe import op6_wire


def cross_wire(tokens=(31928, 21661, 25, 7)):
    raw = op6_wire(tokens)
    # The donor fills 18 HALF and 14 Q4 slots in prefill, then keeps them.
    raw = raw.replace("expert=1,sd=896,early=832", "expert=1,sd=896,early=864")
    raw = re.sub(r"(,src=1,release=(\d+),[^\n]*?,tail=)\d+", r"\g<1>\g<2>", raw)
    # Move five synthetic SD ticks from gate to down, preserving the phase.
    raw = raw.replace("op=5,wall=3000030,reader=3000016,copy=0,rail=3000015,sd=10,",
                      "op=5,wall=3000025,reader=3000011,copy=0,rail=3000010,sd=5,", 1)
    raw = raw.replace("op=7,wall=1,reader=1,copy=0,rail=0,sd=0,",
                      "op=7,wall=6,reader=6,copy=0,rail=5,sd=5,", 1)
    rows = ["TBDS,CROSS,i=1,post=32,claim=32,sectors=1472,issue=50,wait=5,span=200"]
    rows.extend(f"TBDS,CROSS,i={i},post=0,claim=0,sectors=0,issue=0,wait=0,span=0"
                for i in range(2, len(tokens)+1))
    return raw.replace("TBDS,IDS,", "\n".join(rows)+"\nTBDS,IDS,")


def check(raw):
    return observe.validate(raw, fixture=observe.CROSS_FIXTURE, rom_zhash=observe.CROSS_ROM)


def cross_off_wire(tokens=(31928, 21661, 25, 7)):
    raw = op6_wire(tokens)
    raw = re.sub(r"(,src=1,[^\n]*?,tail=)\d+(,[^\n]*?,enter=(\d+),)",
                 r"\g<1>\g<3>\g<2>", raw)
    rows = [f"TBDS,CROSS,i={i},post=0,claim=0,sectors=0,issue=0,wait=0,span=0"
            for i in range(1, len(tokens)+1)]
    return raw.replace("TBDS,IDS,", "\n".join(rows)+"\nTBDS,IDS,")


class Cross(unittest.TestCase):
    def test_carry_through_stop_or_cap(self):
        for tokens in ((7,), (12, 1), (12, 9, 7), (12, 9, 8, 7), (12, 9, 8, 6)):
            result = check(cross_wire(tokens))
            self.assertEqual([r["post"] for r in result["cross"]], [32]+[0]*(len(tokens)-1))
            issued = result["phases"][1]["issued"]
            self.assertEqual((issued["expert"]["early"], issued["dense"]["early"]), (864, 618))

    def test_bad_carry(self):
        raw = cross_wire()
        for old, new in (
                ("early=864,", "early=832,"), ("early=618,", "early=619,"),
                ("tail=1,seen=6", "tail=2,seen=6"), ("wait=5,admit=1", "wait=3,admit=1"),
                ("post=32,", "post=31,"), ("claim=32,", "claim=31,"),
                ("sectors=1472,", "sectors=1456,"), ("issue=50,", "issue=3000002,"),
                ("wait=5,span=200", "wait=6,span=200"), ("span=200\n", "span=8\n"),
                ("span=200\n", "span=3000333\n"), ("issue=0,wait=0,span=0", "issue=1,wait=0,span=0"),
                ("CROSS,i=2,", "CROSS,i=1,"), ("TBDS,CROSS,", "TBDS,OTHER,")):
            with self.subTest(old=old, new=new):
                self.assertIn(old, raw)
                with self.assertRaises(ValueError):
                    check(raw.replace(old, new, 1))

    def test_block_and_pin(self):
        raw = cross_wire()
        lines = raw.splitlines()
        first = next(i for i, row in enumerate(lines) if row.startswith("TBDS,CROSS,"))
        with self.assertRaises(ValueError):
            check(lines[:first+3] + lines[first+4:])
        lines[first-1], lines[first] = lines[first], lines[first-1]
        with self.assertRaises(ValueError):
            check(lines)
        with self.assertRaises(ValueError):
            check(op6_wire())
        with self.assertRaises(ValueError):
            observe.validate(raw, fixture=observe.CROSS_FIXTURE, rom_zhash=observe.OP6_ROM)
        with self.assertRaises(ValueError):
            observe.validate(raw, fixture=observe.OP6_FIXTURE, rom_zhash=observe.CROSS_ROM)

    def test_posting_off(self):
        for tokens in ((7,), (12, 1), (12, 9, 7), (12, 9, 8, 7), (12, 9, 8, 6)):
            raw = cross_off_wire(tokens)
            result = observe.validate(raw, fixture=observe.CROSS_OFF_FIXTURE, rom_zhash=observe.CROSS_OFF_ROM)
            self.assertEqual(result["phases"][1]["issued"]["expert"]["early"], 832)
            self.assertEqual([r["i"] for r in result["cross"]], list(range(1, len(tokens)+1)))

    def test_posting_off_rejects_active_and_malformed_receipts(self):
        off = cross_off_wire()
        for raw, fixture, pin in (
                (off, observe.CROSS_OFF_FIXTURE, observe.CROSS_ROM),
                (cross_wire(), observe.CROSS_FIXTURE, observe.CROSS_OFF_ROM),
                (off, observe.CROSS_FIXTURE, observe.CROSS_ROM),
                (cross_wire(), observe.CROSS_OFF_FIXTURE, observe.CROSS_OFF_ROM),
                (op6_wire(), observe.CROSS_OFF_FIXTURE, observe.CROSS_OFF_ROM),
                (off.replace("CROSS,i=2,", "CROSS,i=1,"), observe.CROSS_OFF_FIXTURE, observe.CROSS_OFF_ROM),
                (off.replace("post=0,", "post=1,", 1), observe.CROSS_OFF_FIXTURE, observe.CROSS_OFF_ROM),
                (re.sub(r"TBDS,CROSS,i=2,[^\n]*\n", "", off), observe.CROSS_OFF_FIXTURE, observe.CROSS_OFF_ROM),
                (re.sub(r"(,src=1,[^\n]*?,tail=)(\d+)", lambda m: m[1]+str(int(m[2])-1), off, count=1),
                 observe.CROSS_OFF_FIXTURE, observe.CROSS_OFF_ROM)):
            with self.subTest(fixture=fixture, pin=pin), self.assertRaises(ValueError):
                observe.validate(raw, fixture=fixture, rom_zhash=pin)
