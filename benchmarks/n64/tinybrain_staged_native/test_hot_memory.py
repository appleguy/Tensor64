"""Run alongside test_joint_horizon in tinybrain_staged_native."""
from dataclasses import replace
import unittest

from codesign.pipeline.cpu import CPUInstruction
from codesign.tick_e2e.pipeline_prices import CPUTrace
from codesign.tick_e2e.hot_memory import UnknownAccess, bind_fence, pipeline_accesses
from codesign.tick_e2e.joint_horizon import Fence, select_horizon
from codesign.tick_e2e.joint_precision import Access
from codesign.tick_e2e.horizon_verify import verify
from test_joint_horizon import stages, A, B, Y

STACK = 0x807fe040  # Synthetic spill sharing B's set. Y is a synthetic controller.


def solve(stage):
    result = select_horizon([stage], orders=((False,),))
    assert verify([stage], result)
    return result


class HotMemory(unittest.TestCase):
    def test_layout(self):
        fence = Fence("router0", 2)
        base = replace(stages()[0], publish=(), after=(fence,))
        control = solve(base)
        self.assertEqual(control.state.layout[0][0], B)

        def controller(wave, plan, detail):
            t = plan.witness["cmd0.use"].start
            return [Access(t+1, t+2, "W", STACK, 4),
                    Access(t+3, t+4, "R", STACK, 4),
                    Access(t+4, t+5, "R", Y, 4)]

        bound = replace(base, precision=base.precision.with_hot(controller))
        result = solve(bound)
        self.assertEqual(result.state.layout[0][0], A)
        self.assertEqual(result.state.elapsed, control.state.elapsed)
        a, b = (r["metrics"] for r in result.audit["rows"])
        self.assertGreater(b["D_miss"], a["D_miss"])
        self.assertEqual(b["CPU_rows"], a["CPU_rows"])  # Extra miss offsets a saved writeback.
        self.assertEqual(a["writeback"], b["writeback"] + 1)
        self.assertEqual(solve(base).state.layout, control.state.layout)

    def test_pipeline_keeps_hits_and_fence_contract(self):
        trace = CPUTrace("fixture", (CPUInstruction(0, "store", address=STACK),
                                     CPUInstruction(4, "load", address=STACK)))
        old = Fence("router0", 500, (Access(0, 1, "R", Y, 4),), ("old",))
        new = bind_fence(old, pipeline_accesses(trace))
        self.assertEqual(replace(new, trace=old.trace), old)
        self.assertEqual([(a.op, a.address) for a in new.trace], [("W", STACK), ("R", STACK)])

    def test_unknown(self):
        base = replace(stages()[0], publish=())
        for missing in (None, [None], [Access(0, 1, "R", None, 4)]):
            with self.assertRaises(UnknownAccess):
                solve(replace(base, precision=base.precision.with_hot(lambda *args: missing)))
        for address in (None, 0xa0000040):
            with self.assertRaises(UnknownAccess):
                tuple(pipeline_accesses(CPUTrace("?", (CPUInstruction(0, "load", address=address),))))
        with self.assertRaises(ValueError):
            bind_fence(Fence("router0", 1), [Access(1, 2, "W", STACK, 4)])

    def test_controller_reuse(self):
        from codesign.tick_e2e.joint_precision import metrics
        # Conditional lookup at v8c_hp_start+0x44, separated by a landing read.
        controller = 0x800acd30
        g = stages()[0].precision.geometry
        def replay(base):
            return metrics(g, (Access(0, 1, "R", controller, 1),
                               Access(1, 2, "R", base+0xd30, 4),
                               Access(2, 3, "R", controller, 1)))
        self.assertEqual(replay(0x8009c000)["CPU_rows"], 3)
        self.assertEqual(replay(0x8009c700)["CPU_rows"], 2)
