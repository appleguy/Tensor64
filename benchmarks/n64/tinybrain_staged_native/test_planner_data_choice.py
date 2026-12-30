"""Host-only paired SDK map checks. No SDK, simulator or physical I/O."""
from dataclasses import replace
import unittest

from planner_data_choice import verify_pair
from step5r2 import GEOMETRY


def spec(offset, *, symbol="rh", base=0x8034d800, size=36, row=2048, offsets=(0x48, 0x108)):
    return dict(schema="data-slot-v1", object="native.o", section=".bss."+symbol,
                symbol=symbol, row_base=base, capacity=size, reservation=row-size,
                alignment=8, legal_offsets=list(offsets), offset=offset)


def nm(slot):
    lo = slot["row_base"]
    hi = lo + slot["capacity"] + slot["reservation"]
    return f"""80010000 00000040 T code
80022000 00000040 t code
80090000 B __bss_start
800a4000 00010000 B hp_second
800b5000 00010080 b scratch
80324000 00019a00 b buffer
{lo:x} B __t64_data_lo
{lo+slot['offset']:x} {slot['capacity']:08x} b {slot['symbol']}
{hi:x} B __t64_data_hi
{hi:x} B __bss_end"""


class DataChoice(unittest.TestCase):
    a, b = spec(0x48), spec(0x108)

    def test_only_target_moves_at_constant_lane(self):
        reordered = "\n".join(reversed(nm(self.b).splitlines()))
        result = verify_pair(nm(self.a), reordered, self.a, self.b, cpu_only="rh", geometry=GEOMETRY)
        self.assertEqual(result["addresses"], [0x8034d848, 0x8034d908])
        self.assertEqual((result["bank"], result["row"], result["lane"]), (3, 155, 8))
        self.assertEqual(result["indices"], [388, 400])

    def test_changed_model_and_object(self):
        geometry = replace(GEOMETRY, row=512, d_line=32, d_sets=64)
        a,b = [spec(i, symbol="table", size=72, row=512, offsets=(8,104)) for i in (8,104)]
        result = verify_pair(nm(a), nm(b), a, b, cpu_only="table", geometry=geometry)
        self.assertEqual(result["indices"], [0,3])
        self.assertEqual(result["size"], 72)

    def test_no_implicit_cpu_ownership(self):
        for proof in (None, True, "buffer"):
            with self.subTest(proof=proof), self.assertRaises(ValueError):
                verify_pair(nm(self.a), nm(self.b), self.a, self.b, cpu_only=proof, geometry=GEOMETRY)

    def test_stale_maps_overlaps_and_changed_symbols(self):
        for field, other in (("80022000","80022010"), ("00000040 T","00000044 T"),
                             ("800a4000","800a4010"), ("80324000","80324100"),
                             ("00010080","00010000"), ("__t64_data_lo","missing"),
                             ("8034d908","8034d918"), ("00000024","00000028"),
                             (" b rh"," T rh")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_pair(nm(self.a),nm(self.b).replace(field,other),self.a,self.b,
                            cpu_only="rh",geometry=GEOMETRY)
        for extra in ("\n8034d820 00000004 b alias", "\na034d820 00000008 b alias",
                      "\n8034d820 00000024 b rh"):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                verify_pair(nm(self.a)+extra, nm(self.b)+extra, self.a, self.b,
                            cpu_only="rh", geometry=GEOMETRY)

    def test_drift_lane_index_row_and_domain(self):
        for geom,a,b in ((GEOMETRY,self.a,dict(self.b,object="other.o")),
                         (GEOMETRY,self.a,dict(self.b,offset=0x118)),
                         (GEOMETRY,spec(8,offsets=(8,32)),spec(32,offsets=(8,32))),
                         (replace(GEOMETRY,d_sets=4),self.a,self.b),
                         (replace(GEOMETRY,row=1024),self.a,self.b)):
            with self.subTest(geom=geom,b=b), self.assertRaises(ValueError):
                verify_pair(nm(a),nm(b),a,b,cpu_only="rh",geometry=geom)
