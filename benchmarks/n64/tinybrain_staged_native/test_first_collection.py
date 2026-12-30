"""Synthetic b42 collection using ordinary CPU routing and one PI landing."""
import unittest

import plan_observation as observe
from mixed_issue_receipt import _program
from test_joint_decision_receipt import sample
from test_router_prefill import wire


def first_wire(tokens=(31, 33, 7), *, prompt=24, cap=2):
    """Resize the 23-position synthetic route without adding another expert."""
    single = {"JOINT", "ATPI", "RPI", "XPI", "DCACHE", "SCALE"}
    serial = iter(line.replace("TBDL,", "TBDS,") for line in sample(tokens, landings=1).splitlines()
                  if line.split(",")[1] in single)
    waves, views, rows = [], [], []
    # The small donor exercises two native reads. Represent all 50 scratch
    # joins on each warm step, including the router's 12 pairs of fragments.
    extra_calls, extra_sectors = 50-2, 1918-3
    steps = len(tokens)-1
    donor = wire(False, tokens).splitlines()
    last_ranks = {int(layer.split("=")[1]): int(ids[-6:], 16)
                  for _, _, layer, ids in (line.split(",") for line in donor
                                           if line.startswith("TBDS,RID,"))}
    for line in donor:
        tag = line.split(",")[1]
        if tag in single:
            line = next(serial)
        fields = dict(part.split("=", 1) for part in line.split(",")[2:])
        i = int(fields.get("i", -1))

        def add(key, n):
            fields[key] = int(fields[key])+n

        if tag == "WAVE":
            layer = int(fields["l"])
            fan = [int(x, 36) for x in fields["fan"]]
            if i == 1:
                if layer < 11:
                    if prompt == 24:
                        for e in range(4):
                            fan[e] += 1
                    else:
                        for shift in (15, 10, 5, 0):
                            fan[(last_ranks[layer] >> shift) & 31] -= 1
                    fields["fan"] = "".join("0123456789abcdefghijklmnop"[n] for n in fan)
                waves.append(dict(layer=layer, fanout=fan))
            else:
                rank = [e for e in reversed(range(24)) if fan[e]]
                packed = sum(e << (15-5*r) for r, e in enumerate(rank))
                views.append(f"TBDS,RVIEW,i={i},l={layer},direct=0,ids={packed},row21=1065353216")
        elif tag == "RT" and int(fields["l"]) < 11:
            fields.update(n=prompt, full=prompt)
        elif tag == "RID" and int(fields["l"]) < 11:
            fields["ids"] = fields["ids"] + "000443" if prompt == 24 else fields["ids"][:-6]
        elif tag == "MIX" and i == 1:
            fields["projects"] = (11*prompt+1)*64
        elif tag == "PROJ" and i == 1:
            fields.update(djobs=(11*prompt+1)*48, ajobs=prompt*360+24)
        elif tag == "IMEM" and i == 1:
            counts, drains, digest = _program(waves, True, prompt=prompt, q6_down=True)
            loads, reuse = counts[int(fields["id"])]
            fields.update(load=loads, reuse=reuse, ticks=loads)
        elif tag == "IMEM_END" and i == 1:
            fields.update(drain=drains, hash=digest)
        elif tag == "RING":
            fields.update(ahead=0, pi_pending=0)
        elif tag == "QUEUE":
            fields["peak"] = 1
        elif tag == "ISSUE" and i == 1:
            fields.update(sd=0, early=0, bytes=0, ready=0, pi=0, joined=0,
                          used=0, released=0, kept=0)
        elif tag == "GRANTS" and i == 1:
            fields.update(compound=692+896, compound_bytes=32305664+23724032)
        elif tag == "GRANTS" and i >= 2:
            fields.update(native=50, native_bytes=1918*512)
        elif tag == "PHASE" and i >= 2:
            add("calls", extra_calls)
            add("sectors", extra_sectors)
            fields.update(copies=50, bytes=962166)
        elif tag == "DCACHE" and i >= 2 and fields["slot"] == "2":
            fields.update(calls=50, bytes=1918*512)
        elif tag == "OP" and i >= 2:
            if fields["op"] == "0":
                fields.update(reads=26, chunks=26, sectors=178)
            elif fields["op"] == "4":
                fields.update(reader=1, reads=12, chunks=24, sectors=1740)
        elif tag in ("SESSION_EDGE", "SESSION"):
            completed = steps if tag == "SESSION" else max(i-2, 0)
            for key in ("posted", "head", "joined", "singletons"):
                add(key, completed*extra_calls)
            add("bytes", completed*extra_sectors*512)
            if tag == "SESSION":
                fields["wraps"] = fields["posted"]//64
        elif tag == "STATE":
            for key in ("calls", "stages", "arms", "restores"):
                add(key, steps*extra_calls)
        elif tag == "IDS":
            rows.extend(views)
            tail = {k: fields.pop(k) for k in ("setup", "finish", "total")}
            for step in range(1, max(cap, 3)+1):
                key = f"t{step}"
                if step > cap:
                    del fields[key]
                else:
                    fields.setdefault(key, 0)
            fields.update(tail)
        elif tag == "END":
            fields["prompt"] = prompt
        rows.append("TBDS," + tag + "," + ",".join(f"{key}={v}" for key, v in fields.items()))
    return "\n".join(rows) + "\n"


def full_head_wire(tokens=(31, 33, 7), **workload):
    rows = []
    for line in first_wire(tokens, **workload).splitlines():
        if line.startswith(("TBDS,JOINT,", "TBDS,DCACHE,", "TBDS,SCALE,")):
            tag, kind, *fields = line.split(",")
            row = dict(field.split("=", 1) for field in fields)
            phase = int(row["i"])
            if phase >= 2 and kind == "JOINT":
                row.update(overlap=307, slot0=154, slot1=154)
            elif phase >= 2 and kind == "DCACHE":
                moved = 153*65536 + 45568
                if row["slot"] == "0":
                    row.update(calls=int(row["calls"])-154, bytes=int(row["bytes"])-moved)
                elif row["slot"] == "1":
                    row.update(calls=154, bytes=moved, indexed=int(phase == 2))
            elif phase >= 2 and kind == "SCALE":
                if row["slot"] == "0":
                    row.update(h=153)
                else:
                    row.update(full=int(phase == 2), h=153, t=int(phase > 2))
            line = ",".join([tag, kind, *(f"{key}={value}" for key, value in row.items())])
        rows.append(line)
    return rows


class FullWarmHead(unittest.TestCase):
    def test_b50_linked_workload(self):
        for tokens in ((7,), (31, 33, 7)):
            rows = full_head_wire(tokens, prompt=22, cap=11)
            result = observe.validate(rows, fixture=observe.B50_FIXTURE, rom_zhash=observe.B50_ROM)
            self.assertEqual(result["ids"]["steps"], len(tokens)-1)
            with self.assertRaises(ValueError):
                observe.validate(rows, fixture=observe.B50_FIXTURE, rom_zhash=observe.FULL_HEAD_ROM)
        wrong = full_head_wire((31, 33, 35), prompt=22, cap=11)
        with self.assertRaises(ValueError):
            observe.validate(wrong, fixture=observe.B50_FIXTURE, rom_zhash=observe.B50_ROM)

    def test_b50_serial_head_keeps_both_landings(self):
        for tokens in ((7,), (31, 33, 7)):
            early = full_head_wire(tokens, prompt=22, cap=11)
            serial = [line.replace("overlap=307", "overlap=0") for line in early]
            result = observe.validate(serial, fixture=observe.B50_SERIAL_FIXTURE,
                                      rom_zhash=observe.B50_SERIAL_ROM)
            self.assertEqual(result["ids"]["steps"], len(tokens)-1)
            self.assertEqual(result["landings"], 2)
            if len(tokens) > 1:
                with self.assertRaisesRegex(ValueError, "mismatched overlap count"):
                    observe.validate(early, fixture=observe.B50_SERIAL_FIXTURE,
                                     rom_zhash=observe.B50_SERIAL_ROM)
                with self.assertRaisesRegex(ValueError, "mismatched slot0 count"):
                    bad = [line.replace("overlap=0,join=308,use=308,release=308,slot0=154,slot1=154",
                                        "overlap=0,join=308,use=308,release=308,slot0=308,slot1=0")
                           if ",JOINT," in line else line for line in serial]
                    observe.validate(bad, fixture=observe.B50_SERIAL_FIXTURE,
                                     rom_zhash=observe.B50_SERIAL_ROM)
            with self.assertRaisesRegex(ValueError, "fixture and linked ROM disagree"):
                observe.validate(serial, fixture=observe.B50_FIXTURE, rom_zhash=observe.B50_SERIAL_ROM)

    def test_warm_head_only(self):
        for tokens in ((7,), (31, 7), (31, 33, 7), (31, 33, 35)):
            result = observe.validate(full_head_wire(tokens), fixture=observe.FULL_HEAD_FIXTURE,
                                      rom_zhash=observe.FULL_HEAD_ROM)
            self.assertEqual(result["landings"], 2)
            for phase in result["phases"][2:]:
                self.assertEqual(phase["dcache"][1]["calls"], 154)
                self.assertEqual(phase["ring"]["ahead"], 0)

    def test_wrong_schedule(self):
        rows = full_head_wire()
        for old, new in (("overlap=307", "overlap=306"), ("ahead=0", "ahead=1"),
                         ("calls=154", "calls=153"), ("full=1,q4=0", "full=0,q4=0")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                bad = "\n".join(rows).replace(old, new, 1)
                self.assertNotEqual(bad, "\n".join(rows))
                observe.validate(bad.splitlines(), fixture=observe.FULL_HEAD_FIXTURE,
                                 rom_zhash=observe.FULL_HEAD_ROM)
        with self.assertRaises(ValueError):
            observe.validate(rows, fixture=observe.FIRST_COLLECTION, rom_zhash=observe.FULL_HEAD_ROM)
        with self.assertRaises(ValueError):
            observe.validate(rows, fixture=observe.FULL_HEAD_FIXTURE, rom_zhash=observe.FIRST_ROM)
        with self.assertRaises(ValueError):
            observe.validate(first_wire(), fixture=observe.FULL_HEAD_FIXTURE, rom_zhash=observe.FULL_HEAD_ROM)


def decode(text):
    return observe.validate(text, fixture=observe.FIRST_COLLECTION, rom_zhash=observe.FIRST_ROM)


class FirstCollection(unittest.TestCase):
    def test_actual_stop_or_cap(self):
        for tokens in ((1,), (7,), (31, 1), (31, 7), (31, 33, 7), (31, 33, 35)):
            with self.subTest(tokens=tokens):
                result = decode(first_wire(tokens))
                self.assertEqual(result["ids"]["steps"], len(tokens)-1)
                self.assertEqual(result["ids"]["stop"], int(tokens[-1] in (1, 7)))
                self.assertEqual(sum(row["n"] for row in result["router_prefill"]), 265)
                self.assertEqual(len(result["router_view"]), 12*(len(tokens)-1))
                self.assertEqual(result["phases"][1]["issued"]["grants"]["compound"], 1588)
                if len(tokens) > 1:
                    self.assertEqual(result["router_view"][0]["ids"], [4, 3, 2, 1])
                    self.assertEqual(result["phases"][2]["copies"], 50)

    def test_reject_inconsistent_collection(self):
        text = first_wire()
        for old, new in (
            ("prompt=24", "prompt=23"), ("steps=2,stop=1,t1=33", "steps=2,stop=1,t1=1"),
            ("t2=7,", "t2=7,t3=0,"), ("mode=0,n=24", "mode=1,n=24"),
            ("RID,l=0,ids=000443", "RID,l=0,ids=000444"),
            ("direct=0,ids=134209", "direct=0,ids=1091"),
            ("RVIEW,i=2,l=1,", "RVIEW,i=2,l=0,"), ("direct=0", "direct=1"),
            ("peak=1", "peak=4"), ("compound=1588", "compound=1587"),
            ("ahead=0", "ahead=1"), ("slot0=308,slot1=0", "slot0=307,slot1=1"),
            ("expert=0,sd=0", "expert=0,sd=1"), ("copies=50", "copies=49"),
        ):
            with self.subTest(field=old):
                self.assertIn(old, text)
                with self.assertRaises(ValueError):
                    decode(text.replace(old, new, 1))
        with self.assertRaises(ValueError):
            observe.validate(text, fixture=observe.FIRST_COLLECTION, rom_zhash="0"*64)


# Author · b42review · Codex GPT-6 · session ID unavailable · trial-r79.1
