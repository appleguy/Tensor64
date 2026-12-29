"""TBDL uses one tag. Exercise the wire schedule and the image binding independently."""
import re
import unittest

from joint_decision_receipt import ROM_BY_LANDINGS, ROM_BY_OFFSET, validate
from test_joint_session_receipt import sample as session


def sample(tokens=(31928, 21661, 25, 7), *, landings):
    raw = session(tokens).replace("TBML", "TBDL").replace("tbml29", "tbdl29")
    raw = raw.replace("54424d4c", "5442444c")
    if landings == 2:
        return raw
    rows = raw.splitlines()
    for j, row in enumerate(rows):
        kind = row.split(",")[1]
        if kind in ("JOINT", "ATPI", "XPI", "RPI"):
            row = re.sub(r"overlap=\d+", "overlap=0", row)
            rows[j] = re.sub(r"slot0=(\d+),slot1=(\d+)",
                             lambda m: f"slot0={sum(map(int, m.groups()))},slot1=0", row)
        elif kind in ("DCACHE", "SCALE"):
            fields = dict(x.split("=") for x in row.split(",")[2:])
            i, slot = int(fields["i"]), int(fields["slot"])
            if not i or slot == 2:
                continue
            if kind == "DCACHE":
                values = (4892, 142590464, 25) if i == 1 else (2036, 67596800, 25)
                keys = ("calls", "bytes", "indexed")
            else:
                values = (25, 2724, 894, 894, 48, 307, 0) if i == 1 else (25, 1092, 282, 282, 48, 307, 0)
                keys = ("full", "q4", "d4", "d6", "v", "h", "t")
            for key, value in zip(keys, values, strict=True):
                fields[key] = 0 if slot else value
            rows[j] = f"TBDL,{kind}," + ",".join(f"{k}={v}" for k,v in fields.items())
    return "\n".join(rows)


class TestDecision(unittest.TestCase):
    def test_stops_and_cap(self):
        for tokens in ((1,), (3,7), (3,5,1), (31928,21661,25,7), (3,4,5,6)):
            for n, digest in ROM_BY_LANDINGS.items():
                raw = sample(tokens, landings=n)
                r = validate(raw, landings=n, rom_zhash=digest)
                self.assertNotIn("offset", r)
                self.assertEqual((r["terminal"], r["landings"], r["rom_zhash"]),
                                 (raw.splitlines()[-1], n, digest))
                self.assertEqual(r["session"]["posted"], r["state"]["stages"])
                other = 3-n
                with self.assertRaises(ValueError):
                    validate(raw, landings=other, rom_zhash=ROM_BY_LANDINGS[other])
                with self.assertRaises(ValueError):
                    validate(raw, landings=n, rom_zhash=ROM_BY_LANDINGS[other])

    def test_address_pair(self):
        self.assertEqual(set(ROM_BY_OFFSET), {0x280, 0x700})
        for tokens in ((1,), (3,7), (3,5,1), (31928,21661,25,7), (3,4,5,6)):
            raw = sample(tokens, landings=2)
            original = validate(raw, landings=2, rom_zhash=ROM_BY_LANDINGS[2])
            for offset, digest in ROM_BY_OFFSET.items():
                result = validate(raw, landings=2, rom_zhash=digest, offset=offset)
                self.assertEqual(result, dict(original, offset=offset, rom_zhash=digest))
                with self.assertRaises(ValueError):
                    validate(raw, landings=2, rom_zhash=digest)
                other = 0x700 if offset == 0x280 else 0x280
                for wrong in (*ROM_BY_LANDINGS.values(), ROM_BY_OFFSET[other]):
                    with self.assertRaises(ValueError):
                        validate(raw, landings=2, rom_zhash=wrong, offset=offset)

    def test_address_pair_bad_inputs(self):
        raw = sample(landings=2)
        for offset, digest in ROM_BY_OFFSET.items():
            params = dict(landings=2, offset=offset, rom_zhash=digest)
            for change in (dict(landings=1), dict(landings=2.0), dict(offset=0),
                           dict(offset=float(offset)), dict(rom_zhash=digest[:8]),
                           dict(rom_zhash=None), dict(physical=False)):
                with self.assertRaises(ValueError):
                    validate(raw, **(params | change))
            for bad in (sample(landings=1), raw.replace("5442444c","54424d4c"),
                        raw.splitlines()[-1], raw.replace("SESSION,", "SESSION_BAD,")):
                with self.assertRaises(ValueError):
                    validate(bad, **params)

    def test_wrong_link_and_wire(self):
        old = ("f2d22d2bac4a9f11d3eaa53d9519eecb94b18ac7fe706f30c5f00ae760affe2f",
               "b803119ec05996426a7ef438e44a5e79474769250c91451a1f0e56e0b983994e")
        for n, digest in ROM_BY_LANDINGS.items():
            raw = sample(landings=n)
            kwargs = dict(landings=n, rom_zhash=digest)
            for number, pin in ((n, old[n-1]), (n, digest[:8]), (float(n), digest), (0, None)):
                with self.assertRaises(ValueError):
                    validate(raw, landings=number, rom_zhash=pin)
            with self.assertRaises(ValueError):
                validate(raw, physical=False, **kwargs)
            for bad in (session(), raw.replace("5442444c", "54424d4c"),
                        raw.replace("tbdl29", "tbml29"), raw.splitlines()[-1]):
                with self.assertRaises(ValueError):
                    validate(bad, **kwargs)
            other = sample(landings=3-n).splitlines()
            for kind in ("JOINT", "ATPI", "XPI", "RPI", "DCACHE", "SCALE"):
                for j, row in enumerate(raw.splitlines()):
                    if row.startswith(f"TBDL,{kind},") and row != other[j]:
                        with self.subTest(n=n, kind=kind), self.assertRaises(ValueError):
                            validate(raw.replace(row, other[j]), **kwargs)
                        break
                else:
                    self.fail(f"no different {kind} row")


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
