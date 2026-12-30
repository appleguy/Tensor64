"""Synthetic full TBDS streams for the two linked 33-token orders."""
import re
import unittest

import plan_observation as observe
from test_plan_observation import early_wire, sample, signed_wire
from test_joint_placement_receipt import tiled_sample


def wire(tiles, tokens=(12, 7)):
    # Keep the original fixed placement. Diagnostic L2 and L4 exchange
    # one Q4 slot but have identical fanouts, so undo only their quotas.
    source = tiled_sample(tiles, tokens).replace("TBJP,", "TBDS,").splitlines()
    waves = []
    changes = {}
    for row in source:
        if ",i=1," not in row:
            continue
        kind = row.split(",")[1]
        if kind == "WAVE":
            if ",l=2," in row:
                row = row.replace("q=2", "q=3").replace("01oo", "012o")
            elif ",l=4," in row:
                row = row.replace("q=3", "q=2").replace("012o", "01oo")
            waves.append(row)
        elif kind in ("QKV", "EXP", "PROJ", "MIX", "LAND"):
            changes[kind] = row
        elif kind == "OP":
            changes[row.split(",")[3]] = row.split(",reads=")[1]

    rows = []
    for row in signed_wire(early_wire(sample(tokens))).splitlines():
        kind = row.split(",")[1]
        if kind in ("SESSION", "SESSION_EDGE") and not re.search(",i=[01],", row):
            row = re.sub(r"(posted|head|joined)=(\d+)",
                         lambda m: f"{m[1]}={int(m[2])+728}", row)
            if kind == "SESSION":
                count = int(row.split("posted=")[1].split(",")[0])
                row = re.sub(r"wraps=\d+", f"wraps={count//64}", row)
        if kind == "STATE":
            row = re.sub(r"(calls|stages|arms|restores)=(\d+)",
                         lambda m: f"{m[1]}={int(m[2])+(728 if m[1]=='stages' else 1592)}", row)
        if ",i=1," in row:
            if kind == "WAVE":
                rows.extend(waves)
                waves = []
                continue
            if kind == "OP":
                row = row.split(",reads=")[0] + ",reads=" + changes[row.split(",")[3]]
            elif kind == "PHASE":
                row = row.replace("4894,sectors=278500", "6486,sectors=363668")
            elif kind == "ISSUE":
                row = row.replace("early=581", "early=637")
            elif kind == "RING":
                row = row.replace("3304", "4032").replace("3186", "3888").replace("86560768", "105381888")
            elif kind == "RPI":
                row = row.replace("1652", "2016").replace("3068", "3744").replace("3304", "4032")
            elif kind == "ATPI":
                row = ("TBDS,ATPI,i=1,matrices=46,pi=360,overlap=314,join=360,use=360,"
                       "release=360,slot0=180,slot1=180,bytes=11452416,wait=1,span=2")
            elif kind == "XPI":
                row = ("TBDS,XPI,i=1,pi=504,overlap=468,join=504,use=504,release=504,"
                       "slot0=252,slot1=252,bytes=13332480,gate=288,down_q4=96,down_half=120")
            elif kind == "DCACHE":
                row = (row.replace("3240,bytes=99310080,indexed=25", "4036,bytes=121113088,indexed=35")
                       .replace("1652,bytes=43280384", "2448,bytes=65083392"))
            elif kind == "SCALE":
                slot = int(row.split("slot=")[1][0])
                row = (f"TBDS,SCALE,i=1,slot={slot}," +
                       ("full=35,q4=1441,d4=498,d6=451,v=23,h=0,t=0",
                        "full=1,q4=1452,d4=510,d6=461,v=24,h=0,t=0")[slot])
            elif kind == "IMEM":
                row = (row.replace("load=76,reuse=5800", "load=96,reuse=8180")
                       .replace("load=12,reuse=1092", "load=24,reuse=1560")
                       .replace("load=261,reuse=29819", "load=363,reuse=42757"))
            elif kind == "IMEM_END":
                digest = {1: "5467ede6", 16: "f22215f6", 32: "e550373e"}[tiles[0]]
                row = f"TBDS,IMEM_END,i=1,drain=483,hash={digest}"
            else:
                row = changes.get(kind, row)
        rows.append(row.replace("prompt=23", "prompt=33"))
    return "\n".join(rows) + "\n"


class TiledObservation(unittest.TestCase):
    def test_both_orders(self):
        for fixture, (pin, tiles) in observe.Q6D_TILES.items():
            for tokens in [(7,), (12, 7), (12, 13, 14, 1), (12, 13, 14, 15)]:
                result = observe.validate(wire(tiles, tokens), fixture=fixture, rom_zhash=pin)
                self.assertEqual(len(result["waves"]), 23 + 12*(len(tokens)-1))
                self.assertEqual(result["phases"][1]["atpi"]["overlap"], 314)

    def test_cold_pi_outside_hot_span(self):
        fixture, (pin, tiles) = next(iter(observe.Q6D_TILES.items()))
        raw = (wire(tiles).replace("op=0,wall=59,reader=33,copy=4,rail=18,sd=8,pi=3",
                                   "op=0,wall=57,reader=33,copy=4,rail=16,sd=8,pi=1")
               .replace("op=3,wall=2,reader=2,copy=0,rail=2,sd=1,pi=1,reads=744",
                        "op=3,wall=4,reader=4,copy=0,rail=4,sd=1,pi=3,reads=744"))
        observe.validate(raw, fixture=fixture, rom_zhash=pin)
        with self.assertRaisesRegex(ValueError, "attention timing"):
            observe.validate(raw.replace("wait=1,span=2", "wait=3,span=2", 1),
                             fixture=fixture, rom_zhash=pin)

    def test_reject_mismatch(self):
        for fixture, (pin, tiles) in observe.Q6D_TILES.items():
            valid = wire(tiles)
            for before, after in (("tile=0,l=0", "tile=1,l=0"), ("early=637", "early=581"),
                                  ("matrices=46", "matrices=48"), ("q4=1441", "q4=1440"),
                                  ("down_half=120", "down_half=108"), ("drain=483", "drain=482")):
                with self.assertRaises(ValueError, msg=before):
                    observe.validate(valid.replace(before, after, 1), fixture=fixture, rom_zhash=pin)
            with self.assertRaises(ValueError):
                observe.validate(wire((1, 32) if tiles[0] != 1 else (32, 1)),
                                 fixture=fixture, rom_zhash=pin)
            with self.assertRaises(ValueError):
                observe.validate(valid, rom_zhash=pin)
            with self.assertRaises(ValueError):
                observe.validate(valid, fixture=fixture, rom_zhash=observe.OBSERVED_ROM)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
