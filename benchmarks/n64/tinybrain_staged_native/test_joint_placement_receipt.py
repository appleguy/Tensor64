"""TBJP placement, guarded slots and fanout over synthetic b18 sessions."""
from pathlib import Path
import re
import unittest

from joint_placement_receipt import PLACE_PIN, placement_pin, plan_rows, validate, validate_placed
from joint_ring_receipt import _check_pi, session_lengths
from live_slots_receipt import _reconcile, decode_wave
from test_joint_receipt import sample as joint


def diagnostic():
    # The diagnostic moves one existing Q4 slot from L2 to L4. Use the
    # incumbent layout as an independent fixture without a solver checkout.
    layout = Path(__file__).with_name("multi_layout.inc").read_text()
    payloads = [[int(x, 16) for x in re.findall(r"0x[0-9a-f]+", row)]
                for row in layout.splitlines() if "{0x" in row]
    payloads[4].insert(0, payloads[2].pop())
    layers, slots = [], []
    for layer, bases in enumerate(payloads):
        half = layer in (0, 3, 6, 9, 10, 11)
        ids = []
        for base in bases:
            end = base + (784384 if half else 686080)
            ids.append(len(slots))
            slots.append(dict(id=ids[-1], group="HALF" if half else "Q4",
                              payload=[base, end], guard_before=base-4, guard_after=end))
        layers.append(dict(layer=layer, slots=ids))
    return dict(schema="tick-placement-v1", address_space="cart_pi_absolute",
                publication="prefill_once_through_stop", layers=layers, slots=slots)


def sample(tokens=(31928, 21661, 25, 7)):
    rows = joint(tokens).replace("TBJG,", "TBJP,").replace("tbjg28", "tbjp29").splitlines()
    # The two swapped layers have identical synthetic demand and format,
    # so EXP and JOINT must stay unchanged.
    for i, row in enumerate(rows):
        if ",WAVE," in row:
            if ",l=2," in row:
                rows[i] = row.replace("q=3", "q=2").replace("012o", "01oo")
            elif ",l=4," in row:
                rows[i] = row.replace("q=2", "q=3").replace("01oo", "012o")
    start = next(i for i, row in enumerate(rows) if ",WAVE," in row)
    rows[start:start] = plan_rows(diagnostic())
    return "\n".join(rows)


def tiled_sample(tiles=(1, 32), tokens=(12, 7)):
    """Keep the diagnostic's wide demand and add eleven four-expert waves."""
    rows = sample(tokens).splitlines()
    start = next(j for j, row in enumerate(rows) if ",WAVE," in row)
    prefill = []
    for tile, positions in enumerate(tiles):
        for layer, line in enumerate(rows[start:start+11]):
            stem, original = line.split(",fan=")
            stem = stem.replace("i=1,", f"i=1,tile={tile},")
            if tile:
                stem = stem.replace("prior=oooo", "prior="+stem.split("next=")[1])
            n = 4 if positions in (1, 16) else len(original.rstrip("0"))
            digits = "0123456789abcdefghijklmnopqrstuvw"
            fan = "".join(digits[4*positions//n + (k < 4*positions % n)] for k in range(n))
            # The second demand drops expert zero. Its slot must stay pinned.
            prefill.append(stem + ",fan=" + ("0"*tile + fan).ljust(24, "0"))
    prefill.append(rows[start+11].replace("i=1,", "i=1,tile=1,"))
    rows[start:start+12] = prefill
    # 44 additional batches (20 HALF, 24 Q4). Hits on 10 HALF and 8 Q4
    # slots plus 360 attention bands, with 24 Q4 Q/O bands only read once.
    fields = {
        "PHASE": "ticks=100,calls=6486,sectors=363668,copies=2,bytes=1023",
        "QKV": "fills=384,hits=360,fill_bytes=12140544,hit_bytes=11452416,ready=384",
        "EXP": "fills=896,hits=504,bypass=4032,fill_bytes=23724032,hit_bytes=13332480,bypass_bytes=105381888",
        "PROJ": "heads=308,scans=39,done=1,d4=1188,d6=1140,djobs=17472,attn=744,ajobs=11904,drains=288",
        "MIX": "exec=23,batches=194,packets=3104,projects=23296,drains=194,wb=0",
        "LAND": "packets=6484",
        "JOINT": "sd=4032,early=3744,ready=4032,pi=4032,overlap=0,join=4032,use=4032,release=4032,slot0=4032,slot1=0",
    }
    ops = {3: (744, 46080), 5: (3104, 173824), 7: (2328, 104376)}
    for j, row in enumerate(rows):
        kind = row.split(",")[1]
        if ",i=1," in row and kind in fields:
            rows[j] = f"TBJP,{kind},i=1," + fields[kind]
        elif row.startswith("TBJP,OP,i=1,"):
            op = int(row.split("op=")[1].split(",")[0])
            if op in ops:
                reads, sectors = ops[op]
                rows[j] = row.split(",reads=")[0] + f",reads={reads},chunks={reads},sectors={sectors}"
        elif kind == "STATE":
            rows[j] = re.sub(r"(calls|stages|arms|restores)=(\d+)",
                             lambda m: f"{m[1]}={int(m[2]) + (728 if m[1]=='stages' else 1592)}", row)
    return "\n".join(rows).replace("prompt=23", "prompt=33")


class TestPlacement(unittest.TestCase):
    def test_tiled_prefill(self):
        for tiles in ((1, 32), (16, 17), (32, 1)):
            for tokens in ((7,), (12, 7), (11, 12, 13, 14)):
                raw = tiled_sample(tiles, tokens)
                result = validate_placed(raw, physical=True, tag="TBJP", build="tbjp29",
                                         prompt=33, tiles=tiles)
                phases, waves = result["phases"], result["waves"]
                self.assertEqual(phases[1]["resident_expert"]["layers"], [*range(11), *range(12)])
                self.assertEqual([w["tile"] for w in waves[:23]], [0]*11+[1]*12)
                self.assertTrue(all("tile" not in w for w in waves[23:]))
                self.assertEqual(waves[11]["next"], waves[0]["next"])
                self.assertEqual(waves[22]["prior"], [24]*4)
                self.assertEqual(sum(p["sd_calls"] for p in phases), result["state"]["stages"])
                self.assertEqual(phases[1]["pi_bytes"]-phases[1]["sd_bytes"], 11452416+13332480)

    def test_tiled_malformed(self):
        raw = tiled_sample()
        for tiles in ((), (32, 1), (2, 31), (1, 32, 0)):
            with self.assertRaises(ValueError):
                validate_placed(raw, physical=True, tag="TBJP", build="tbjp29", prompt=33, tiles=tiles)
        for old, new in (("tile=0,l=0", "l=0"), ("tile=1,l=0", "tile=0,l=0"),
                         ("WAVE,i=2,l=0", "WAVE,i=2,tile=0,l=0"),
                         ("prior=012o", "prior=oooo"), ("next=012o,fan=0", "next=312o,fan=0"),
                         ("hits=360", "hits=359"), ("hit_bytes=11452416", "hit_bytes=11452415"),
                         ("drains=288", "drains=289"), ("attn=744", "attn=768"),
                         ("ajobs=11904", "ajobs=11905"), ("exec=23", "exec=24"),
                         ("djobs=17472", "djobs=17471"), ("projects=23296", "projects=23295")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                validate_placed(raw.replace(old, new, 1), physical=True, tag="TBJP", build="tbjp29",
                                prompt=33, tiles=(1, 32))

    def test_full_tile_fanout(self):
        line = "TBLS,WAVE,i=1,tile=0,l=0,q=3,prior=oooo,next=012o,fan=wwww" + "0"*20
        wave = decode_wave(line, 1, 0, [24]*4, fixed=True, prompt=32, tile=0)
        self.assertEqual(wave["fanout"][:4], [32]*4)
        with self.assertRaisesRegex(ValueError, "fanout"):
            decode_wave(line, 1, 0, [24]*4, fixed=True, prompt=1, tile=0)

    def test_prefix_counters_and_ring_suffix(self):
        plan = diagnostic()
        slot = plan["slots"][0]
        slot["resident_packets"] = 16
        slot["payload"][1] = slot["guard_after"] = slot["payload"][0] + 458752
        self.assertIn("bytes=458752,", plan_rows(plan)[0])
        slot["resident_packets"] = 28
        with self.assertRaisesRegex(ValueError, "packet count"):
            plan_rows(plan)

        for cold in (True, False):
            with self.subTest(cold=cold):
                mask = {"fill": 1 if cold else 0, "hit": 0 if cold else 1}
                p = dict(i=1 if cold else 2, sd_calls=56, sd_bytes=1568768,
                         mix={"batches": 2}, projection={"d4": 0, "d6": 24},
                         ticks=10, rail={"pi": 10})
                wave = dict(layer=0, next=[0, 24, 24, 24], used=3, pin=1, bypass=2, **mask)
                counts = dict(fills=16 if cold else 0, hits=0 if cold else 16, bypass=40,
                              fill_bytes=458752 if cold else 0, hit_bytes=0 if cold else 458752,
                              bypass_bytes=1110016)
                _reconcile(p, counts, [wave], [{0}])
                self.assertEqual(p["sd_calls"], 56 if cold else 40)
                self.assertEqual(p["sd_bytes"], 1568768 if cold else 1110016)
                self.assertEqual(p["resident_expert"]["prefix"], [1])
                self.assertEqual(list(session_lengths(p["resident_expert"])), [40])
                p["ring"] = dict(posted=40, wait=10)
                row = (f"TBDS,RPI,i={p['i']},slot0=20,slot1=20,early=34,busy_use=0,"
                       "busy_release=0,busy_join=0,span=2,wait=1,ready_before_use=1")
                _check_pi("TBDS", p, row, (26,), suffix_early=(8,))
                with self.assertRaisesRegex(ValueError, "PI schedule mismatch"):
                    _check_pi("TBDS", p, row, (26,), suffix_early=(11,))

    def test_empty_and_full_layer_quota(self):
        quotas = [0, 4] + [3] * 8 + [2] * 2
        for layer, next_slots, hit, fill, bypass in (
                (0, "oooo", 0, 0, 15), (1, "0123", 15, 15, 0)):
            cold = decode_wave(
                f"TBLS,WAVE,i=1,l={layer},q={quotas[layer]},prior=oooo,next={next_slots},"
                "fan=nnnn00000000000000000000",
                1, layer, [24] * 4, fixed=True, quotas=quotas,
            )
            warm = decode_wave(
                f"TBLS,WAVE,i=2,l={layer},q={quotas[layer]},prior={next_slots},next={next_slots},"
                "fan=111100000000000000000000",
                2, layer, cold["next"], fixed=True, quotas=quotas,
            )
            self.assertEqual((cold["fill"], cold["bypass"], warm["hit"], warm["bypass"]),
                             (fill, bypass, hit, bypass))

    def test_registered_layout(self):
        self.assertEqual(placement_pin(plan_rows(diagnostic())), PLACE_PIN)
        for tokens in ((1,), (6, 7), (9, 2, 1), (31928, 21661, 25, 7), (3, 6, 8, 12)):
            raw = sample(tokens)
            result = validate(raw.splitlines())
            self.assertEqual(result["media"]["build"], "tbjp29")
            self.assertEqual(result["terminal"], raw.splitlines()[-1])
            self.assertEqual(result["placement"]["quotas"], [3,3,2,3,3,2,3,2,2,3,3,3])
            self.assertEqual(len(result["placement"]["slots"]), 32)
            self.assertEqual([p["joint"]["early"] for p in result["phases"][1:]],
                             [3068, 728, 1248, 416][:len(tokens)])

    def test_reject_wrong_placement(self):
        raw = sample()
        first, second = plan_rows(diagnostic())[:2]
        # Swapping payloads together with their guards preserves shape,
        # alignment and disjointness. Only the linked pin distinguishes it.
        moved = diagnostic()
        moved["layers"][0]["slots"][:2] = [1, 0]
        with self.assertRaisesRegex(ValueError, "registered placement"):
            validate(raw.replace(first+"\n"+second, "\n".join(plan_rows(moved)[:2])))
        for bad in (joint(), raw.replace(first+"\n", ""), raw.replace(first, first+"\n"+first),
                    raw.replace(first, first.replace("rank=0", "rank=1")),
                    raw.replace(first, first.replace("ok=1", "ok=0")),
                    raw.replace(first, first.replace("bytes=784384", "bytes=686080")),
                    raw.replace(first, first.replace("lo=120207fc", "lo=120207f8")),
                    raw.replace(",l=2,q=2,", ",l=2,q=3,", 1),
                    raw.replace("next=012o", "next=102o", 1),
                    raw.replace("prior=01oo,next=01oo", "prior=01oo,next=31oo", 1),
                    raw.replace("early=728", "early=729"), raw.replace("tbjp29", "tbjg28")):
            self.assertNotEqual(bad, raw)
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            validate(raw, physical=False)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
