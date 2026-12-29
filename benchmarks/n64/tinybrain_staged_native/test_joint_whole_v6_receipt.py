"""Whole-v6 shares the TBDL wire with the earlier decision images."""
import unittest

from joint_decision_receipt import ROM_BY_LANDINGS, ROM_BY_OFFSET, validate as decision
from joint_whole_v6_receipt import (COLD_ROM, REBOUND_ROM, ROM, SPLIT_ROM, STRICT_ROM,
                                    _split, validate, validate_rebound, validate_split)
from test_joint_decision_receipt import sample


class TestWholeV6(unittest.TestCase):
    def test_compiled_attention_handoffs(self):
        edges = tuple((layer, role, role+1) for layer in range(12) for role in (0, 1, 2))
        for tokens in ((7,), (3, 1), (31928, 21661, 25, 7), (3, 4, 5, 6)):
            wire = sample(tokens, landings=2).replace("TBDL", "TBDS").replace(
                "tbdl29", "tbds29").replace("5442444c", "54424453")
            old = tuple(edge for edge in edges if edge[1] < 2)
            for plan in ((), edges[:1], edges[2::3], old, old + edges[2:3], edges):
                count = 336 + len(plan)
                raw = wire.replace("pi=384,overlap=336,", f"pi=384,overlap={count},")
                result = _split(raw, True, "test", attention_handoffs=plan)
                self.assertEqual([p["atpi"]["overlap"] for p in result["phases"][1:]],
                                 [0] + [count]*(len(tokens)-1))
                if len(tokens)>1 and plan:
                    with self.assertRaises(ValueError):
                        validate_split(raw, rom_zhash=SPLIT_ROM)
                    with self.assertRaises(ValueError):
                        _split(raw, True, "test", attention_handoffs=plan[:-1])
        for invalid in (24, edges + edges[:1], [(12,0,1)], [(2,3,4)], [(1,0,2)],
                        [(True,0,1)], [(0,1)], [(3,1,2),(3,1,2)]):
            with self.assertRaises(ValueError):
                _split(wire, True, "test", attention_handoffs=invalid)
        for bad in (raw.replace("pi=0,overlap=0,join=0", "pi=0,overlap=24,join=0"),
                    raw.replace("overlap=372,", "overlap=371,", 1),
                    raw.replace("overlap=372,join=384", "overlap=372,join=383"),
                    raw.replace("slot0=192,slot1=192", "slot0=193,slot1=191")):
            self.assertNotEqual(raw, bad)
            with self.assertRaises(ValueError):
                _split(bad, True, "test", attention_handoffs=edges)

    def test_rebound_wire_cannot_report_unemitted_events(self):
        for tokens in ((7,), (31928, 21661, 25, 7), (3, 4, 5, 6)):
            wire = sample(tokens, landings=2).replace("TBDL", "TBDS").replace(
                "tbdl29", "tbds29").replace("5442444c", "54424453")
            result = validate_rebound(wire, rom_zhash=REBOUND_ROM)
            self.assertEqual(result["rebound"], dict(cold_dense_early_sd=None,
                retained_expert_early_sd=None, lifecycle_events=None))
            self.assertEqual(result["session"]["close"], 1)
            with self.assertRaises(ValueError):
                validate_rebound(wire, rom_zhash=SPLIT_ROM)
            with self.assertRaises(ValueError):
                validate_split(wire, rom_zhash=REBOUND_ROM)

    def test_split_wire_and_link(self):
        for tokens in ((7,), (3, 1), (3, 5, 7), (31928, 21661, 25, 7), (3, 4, 5, 6)):
            old = sample(tokens, landings=2)
            wire = old.replace("TBDL", "TBDS").replace("tbdl29", "tbds29").replace("5442444c", "54424453")
            result = validate_split(wire, rom_zhash=SPLIT_ROM)
            self.assertEqual(result["terminal"], wire.splitlines()[-1])
            self.assertTrue(result["split"] and result["whole_cold"] and result["strict_tickets"])
            self.assertEqual(result["session"]["posted"], result["state"]["stages"])
            for bad in (old, wire.replace("54424453", "5442444c"), wire.replace("tbds29", "tbdl29"),
                        wire.replace("open=1,close=1", "open=1,close=0"), wire.splitlines()[-1]):
                with self.assertRaises(ValueError):
                    validate_split(bad, rom_zhash=SPLIT_ROM)
            with self.assertRaises(ValueError):
                validate(wire, cold=True, strict=True, rom_zhash=STRICT_ROM)
            for wrong in (ROM, COLD_ROM, STRICT_ROM, None, SPLIT_ROM[:8],
                          "ff87b1bdb3ad3666fdb83139fc04b5a0d425ea192f8958e3896656a0ead79eee"):
                with self.assertRaises(ValueError):
                    validate_split(wire, rom_zhash=wrong)

    def test_stops_and_cap(self):
        for tokens in ((1,), (3, 7), (3, 5, 1), (31928, 21661, 25, 7), (3, 4, 5, 6)):
            raw = sample(tokens, landings=2)
            reference = decision(raw, landings=2, offset=0x700, rom_zhash=ROM_BY_OFFSET[0x700])
            self.assertEqual(validate(raw, rom_zhash=ROM),
                             dict(reference, whole_cold=False, rom_zhash=ROM))
            self.assertEqual(validate(iter(raw.splitlines()), rom_zhash=COLD_ROM, cold=True),
                             dict(reference, whole_cold=True, rom_zhash=COLD_ROM))
            self.assertEqual(validate(raw, rom_zhash=STRICT_ROM, cold=True, strict=True),
                             dict(reference, whole_cold=True, strict_tickets=True, rom_zhash=STRICT_ROM))

    def test_strict_requires_exact_checked_link(self):
        raw = sample((1,), landings=2)
        for wrong in (ROM, COLD_ROM, *ROM_BY_LANDINGS.values(), *ROM_BY_OFFSET.values(),
                      STRICT_ROM[:8], "8cc90306f66b87e89f5427851acddc31c5084cc37b7598195cf101d9cae47c62", None):
            with self.assertRaises(ValueError):
                validate(raw, cold=True, strict=True, rom_zhash=wrong)
        for cold, strict in ((False, False), (True, False), (False, True), (True, 1)):
            with self.assertRaises(ValueError):
                validate(raw, cold=cold, strict=strict, rom_zhash=STRICT_ROM)

    def test_distinct_fixtures_even_on_prefill_stop(self):
        raw = sample((7,), landings=2)
        for cold, digest, other in ((False, ROM, COLD_ROM), (True, COLD_ROM, ROM)):
            for wrong in (*ROM_BY_LANDINGS.values(), *ROM_BY_OFFSET.values(), other, digest[:8], None):
                with self.assertRaises(ValueError):
                    validate(raw, cold=cold, rom_zhash=wrong)
            with self.assertRaises(ValueError):
                validate(raw, cold=int(cold), rom_zhash=digest)
            with self.assertRaises(ValueError):
                decision(raw, landings=2, offset=0x700, rom_zhash=digest)

    def test_schedule_trigger_and_handback(self):
        raw = sample(landings=2)
        rows = raw.splitlines()
        for bad in (sample(landings=1), raw.replace("5442444c", "54424d4c"),
                    raw.replace("tbdl29", "tbml29"), rows[-1], [rows[0], *rows],
                    [s for s in rows if ",START," not in s],
                    raw.replace("SESSION,", "SESSION_BAD,"),
                    raw.replace("open=1,close=1", "open=1,close=0")):
            with self.subTest(first=str(bad)[:60]), self.assertRaises(ValueError):
                validate(bad, rom_zhash=ROM)
        with self.assertRaises(ValueError):
            validate(raw, physical=False, rom_zhash=ROM)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
