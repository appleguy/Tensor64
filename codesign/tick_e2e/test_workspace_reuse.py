"""Static workspace checks. No solver, SDK or board."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from codesign.tick_e2e.workspace_reuse import Hold, Transfer, check_window, place


class Workspace(unittest.TestCase):
    home = (0x80001000, 0x80001400)

    def test_variable_extent_and_alignment(self):
        lo, end = self.home
        for n, offset in ((17, 64), (80, 128)):
            parts = place(self.home, self.home, dict(a=(n, 1), b=(64, 64)), alignment=16)
            self.assertEqual(parts["b"], (lo+offset, lo+offset+64))
        with self.assertRaises(ValueError):
            place(self.home, self.home, dict(a=(end-lo+1, 16)), alignment=16)

    def test_closed_lifetimes_and_missing_join(self):
        order = ("o", "fold", "pack", "wb", "halt", "release", "down")
        window = Hold("scratch", self.home, "pack", "release")
        old = Hold("projection", self.home, "o", "fold")
        new = Hold("expert", self.home, "down", "down")
        tx = Transfer("a", "wb", "halt", False)

        def check(events):
            check_window(events, window, {"a": self.home}, [old, new], [tx])

        check(order)
        for events in (("o", "pack", "fold", *order[3:]), order[:4]+order[5:],
                       (*order[:4], "release", "halt", "down"),
                       (*order[:5], "down", "release")):
            with self.assertRaises(ValueError):
                check(events)


N64 = Path(__file__).resolve().parents[2] / "benchmarks/n64"
with patch.object(sys, "path", [str(N64/"tinybrain_staged_native"), str(N64/"tinybrain"), *sys.path]):
    from joint_decision_v8 import Memory
    from joint_whole_schedule import NATIVE_OPS
    from router_workspace_v6 import plan_router_workspace, ROUTER_LAYOUT


def fixture():
    # Single toy layer with the real reader ABI. Native fragments use one
    # scratch, each cold group one joined packet and a positive KEEP.
    linked = dict(buffer=(0x80300000, 0x80319a00), scratch=(0x80010000, 0x80020080),
                  hp_second=(0x80030000, 0x80040000), jp_landing_arena=(0x80030000, 0x80040840),
                  tile=(0x80050000, 0x80100400), gate_input=(0x80110000, 0x80116780),
                  head_scores=(0x80120000, 0x80120d00), raw=(0x80121000, 0x80121100),
                  strip_raw=(0x80122000, 0x801229c0), q4s_raw=(0x80123000, 0x80123600),
                  projection_input=(0x80130000, 0x8013d200), packed_gate_input=(0x80140000, 0x8014d200))
    layout = [[0x80300000, 0x80310000], list(linked["hp_second"])]
    memory = Memory(tuple(map(tuple, layout)), dict(native_cart=(0x12000200, 0x12010200),
                    head_cart=(0x10800800, 0x11b3ba00), attention_cart=(0x12200800, 0x12d94800)))
    groups = []
    for role, sizes in (("ffn_norm", [3072]), ("router", [65536, 8192])):
        req = [dict(id=f"{role}.0.{i}", offset=sum(sizes[:i]), valid_bytes=n, pi_bytes=n,
                    lba=10+i*128, sectors=n//512, skip=0, cart=0x12000200, ram=0x80010040)
               for i, n in enumerate(sizes)]
        groups.append(dict(id=role+".0", layer=0, kind="native", role=role, mode="serial",
                           file_offset=512, call_bytes=sum(sizes), relocation="fixed", requests=req,
                           actions=[[i, op, 0, 0] for i in range(len(req)) for op in NATIVE_OPS]))
    groups.append(dict(id="experts.0.gate", kind="expert", role="gate", layer=0))
    whole = dict(image="fixture", layout=layout, native_capacity=65536, groups=groups)
    cold = dict(image="fixture", landing=layout[0], groups=[])
    split = dict(image="fixture", landing=layout[0], chunks=[])
    for role in "qkvo":
        key = "cold.0."+role
        cold["groups"].append(dict(layer=0, role=role, id=key,
                                   requests=[dict(id=key+".0", role=role)]))
        split["chunks"].append(dict(id=key, backend="split", first=0, count=1,
                                    actions=[[0, op, 0, 0] for op in (*NATIVE_OPS, "KEEP")]))
    return dict(whole=whole, split=split, cold=cold, memory=memory, linked=linked,
                grant=linked["projection_input"], layout=dict(ROUTER_LAYOUT), prefill=[23])


class Router(unittest.TestCase):
    def setUp(self):
        self.job = fixture()

    def fallback(self, **change):
        plan = plan_router_workspace(**(self.job | change))
        self.assertEqual((plan["mode"], plan["parts"], plan["windows"]), ("cpu", {}, []))
        self.assertTrue(plan["reason"])

    def test_joined_prefill(self):
        plan = plan_router_workspace(**self.job)
        self.assertEqual(plan["mode"], "validate", plan["reason"])
        self.assertEqual(plan["parts"]["bounds"][1]-plan["workspace"][0], 38832)
        window, = plan["windows"]
        self.assertEqual(window["prior_release"], "cold.0.o.0.RELEASE")
        self.assertEqual(window["native_ready"], "router.0.1.RELEASE")
        self.assertEqual(window["native_last"], "row.22.rescore")
        rows = window["cache_boundaries"]
        self.assertEqual(len(rows), 2+4*23)
        self.assertEqual([(r["event"], r["phase"], [x[0] for x in r["actions"]])
                          for r in rows[:5]], [
            ("matrix_written", "BEFORE_READ", ["WB"]),
            ("row.0.act_written", "BEFORE_READ", ["WB"]),
            ("row.0.output_prepare", "BEFORE_WRITE", ["WBINV"]),
            ("row.0.act_join", "AFTER_READ", []),
            ("row.0.result_join", "AFTER_WRITE", ["INV"])])
        self.assertEqual(rows[2]["ticket"], rows[4]["ticket"])

    def test_grant_and_binding(self):
        lo, hi = self.job["grant"]
        for grant in (None, (lo, hi-64), (lo+64, hi+64)):
            self.fallback(grant=grant)
        self.fallback(memory=None)
        self.fallback(prefill=[1])
        self.fallback(layout=self.job["layout"] | {"output": (128, 16)})
        self.job["linked"]["hp_second"] = (0x80030040, 0x80040040)
        self.fallback()

    def test_interleaved_preparation(self):
        self.job["linked"]["packed_gate_input"] = self.job["grant"]
        self.fallback()

    def test_missing_join_or_release(self):
        actions = self.job["split"]["chunks"][-1]["actions"]
        actions[4], actions[5] = actions[5], actions[4]
        self.fallback()
        actions[4], actions[5] = actions[5], actions[4]
        self.job["whole"]["groups"][1]["actions"].pop(-3)
        self.fallback()
        self.job = fixture()
        self.job["split"]["chunks"].pop()
        self.fallback()
