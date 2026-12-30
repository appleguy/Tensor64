"""Router execution choices over the existing joined workspace fixture."""
import sys
import unittest
from unittest.mock import patch

from .router_choice import choose_router
from .test_workspace_reuse import fixture, N64

with patch.object(sys, "path", [str(N64/"tinybrain_staged_native"), str(N64/"tinybrain"), *sys.path]):
    from joint_prompt_v8 import B10, Workload
    from router_choice_v6 import default_workload, select_router


def job(workload, rows):
    data = fixture()
    del data["prefill"]
    data["cold"]["borrow"] = [dict(layer=i) for i in range(3)]
    for key, kind in (("whole", "groups"), ("cold", "groups"), ("split", "chunks")):
        templates = tuple(data[key][kind])
        for i in (1, 2):
            for g in templates:
                name = g["id"].replace(".0", f".{i}")
                entry = dict(g, id=name, layer=i)
                if "requests" in g:
                    entry["requests"] = [dict(r, id=f"{name}.{j}") for j, r in enumerate(g["requests"])]
                if "file_offset" in g:
                    entry["file_offset"] += i*1048576
                data[key][kind].append(entry)
    costs = [dict(tile=0, layer=i, rows=rows, cpu=100, pack=11, cert=9, rsp=42,
                  load_ticks=20, rescore=8, fallback=9, close=5, reload=3, other=4)
             for i in range(3)]
    prices = dict(kind="modeled", source="synthetic", scenario="test", rows=costs)
    return dict(data, workload=workload, certified=True, prices=prices)


class RouterChoice(unittest.TestCase):
    def setUp(self):
        self.inputs = job(B10, 25)
        self.prices = self.inputs["prices"]

    def tile(self, **changes):
        return select_router(**(self.inputs | changes))["tiles"][0]

    def test_cost_reversal(self):
        selected = select_router(**self.inputs)
        self.assertEqual(selected["prices"], dict(kind="modeled", source="synthetic", scenario="test"))
        self.assertEqual(selected["decode"], "cpu")
        tile, = selected["tiles"]
        self.assertEqual(tile["mask"], 3, tile["workspace"]["reason"])
        self.assertEqual(tile["layers"][0]["hybrid_ticks"], 91)
        self.assertEqual([r["rows"] for r in tile["layers"]], [25, 25, 1])
        self.prices["rows"][0]["fallback"] += 20
        self.assertEqual(self.tile()["mask"], 2)
        self.prices["rows"][1]["reload"] += 9  # tie stays CPU
        self.assertEqual(self.tile()["mask"], 0)

    def test_prices(self):
        rows = self.prices["rows"]
        rows[1]["load_ticks"] = 43
        self.assertEqual(self.tile()["mask"], 1)
        rows.append(rows[0])
        self.assertEqual(self.tile()["mask"], 0)
        rows.pop()
        self.prices["kind"] = "measured"
        self.prices["prompt"] = list(default_workload().prompt)
        self.assertEqual(self.tile()["mask"], 0)
        self.prices["prompt"] = list(B10.prompt)
        self.assertEqual(self.tile()["mask"], 1)
        del rows[0]["rescore"]
        self.assertEqual(self.tile()["mask"], 0)

    def test_workspace(self):
        self.assertEqual(self.tile(certified=False)["mask"], 0)
        self.assertEqual(self.tile(grant=None)["mask"], 0)
        a, b = self.inputs["grant"]
        self.assertEqual(self.tile(grant=(a+64, b+64))["mask"], 0)
        plan = self.tile()["workspace"]
        for bad in ({"rows": 25}, plan | {"tile": 1}, plan | {"windows": plan["windows"][1:]}):
            result = choose_router(25, self.prices["rows"][0], certified=True, plan=bad,
                                   tile=0, layer=0)
            self.assertFalse(result["hybrid"])
        self.inputs["split"]["chunks"][3]["actions"].pop()
        self.assertEqual(self.tile()["mask"], 0)

    def test_cut(self):
        args = job(Workload("test", tuple(range(33)), 3), 16)
        args["split"].update(active_demand=True, first_tile_rows=16, prompt_rows=33)
        first, last = select_router(**args)["tiles"]
        self.assertEqual((first["mask"], last["mask"]), (3, 0))
        self.assertEqual((first["layers"][-1]["rows"], last["layers"][-1]["rows"]), (0, 1))
        self.assertEqual((last["start"], last["rows"]), (16, 17))
        args["split"]["first_tile_rows"] = 32
        self.assertEqual([t["mask"] for t in select_router(**args)["tiles"]], [0, 0])
