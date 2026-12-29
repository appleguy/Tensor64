"""Exercise the real shared host planner with synthetic dense and recurrent state."""
import unittest
from unittest.mock import patch

from codesign.tick_e2e import host_weight_plan as host

WEIGHTS = {"shared": {"bytes": 16, "dtype": "torch.float32", "shape": [2, 2]}}
CALLS = [
    {"operation": "aten.linear", "visit": 0, "weights": ["shared"]},
    {"operation": "aten._scaled_dot_product_attention", "visit": 0, "weights": []},
    {"operation": "aten.linear", "visit": 1, "weights": ["shared"]},
    {"operation": "aten._scaled_dot_product_attention", "visit": 1, "weights": []},
]


def state(before, after, heads=2):
    return dict(positions_before=before, key_shape=[1, heads, after, 4],
                value_shape=[1, heads, after, 4], lag_shape=[1, min(2, after), 16],
                kv_dtype="torch.float32", lag_dtype="torch.float32")


class StateWindowTest(unittest.TestCase):
    def plan(self, visits, routed):
        geometry = dict(layers=2, experts=4 if routed else 0, top_k=2 if routed else 0)
        return host.plan_weights("fixture", CALLS, WEIGHTS, routed=routed,
                                 state=visits, geometry=geometry)

    def test_cold_and_warm_admit_both_families(self):
        for routed in (False, True):
            for before, after in ((0, 1), (0, 3), (3, 4), (4, 7)):
                with self.subTest(routed=routed, before=before, after=after):
                    with patch.object(host, "bind_graph", wraps=host.bind_graph) as bind:
                        second = state(before, after, heads=1)
                        second["lag_shape"] = [1, min(after, 2), 2, 8]
                        plan = self.plan([state(before, after), second], routed)
                    self.assertEqual((plan["state_leases"], plan["transfers"], plan["pi_bytes"]), (2, 1, 16))
                    events = bind.call_args.kwargs["executions"]
                    for visit, index in enumerate((1, 3)):
                        runtime = events[f"call.{index}"].event
                        lease = f"native_state.{visit}@0"
                        self.assertEqual(runtime.reads, (lease,) if before else ())
                        self.assertEqual(runtime.writes, (lease,))

    def test_bad_extent_refused_before_graph_binding(self):
        for key, bad, reason in (
            ("positions_before", 4, "append"), ("positions_before", -1, "append"),
            ("positions_before", True, "append"), ("positions_before", 5, "append"),
            ("key_shape", [1, 2, 0, 4], "shape"), ("value_shape", [1, 2], "shape"),
            ("value_shape", [1, 1, 4, 4], "extents"), ("lag_shape", [1, 3, 16], "extents"),
            ("lag_shape", [2, 2, 16], "extents"),
        ):
            for routed in (False, True):
                with self.subTest(key=key, bad=bad, routed=routed):
                    visits = [state(3, 4), state(3, 4)]
                    visits[1][key] = bad
                    with patch.object(host, "bind_graph") as bind:
                        with self.assertRaisesRegex(ValueError, reason):
                            self.plan(visits, routed)
                        bind.assert_not_called()

    def test_incompatible_visit_windows_refused(self):
        for routed in (False, True):
            for second in (state(2, 4), state(3, 5)):
                with self.subTest(routed=routed, second=second):
                    with self.assertRaisesRegex(ValueError, "decision window"):
                        self.plan([state(3, 4), second], routed)

    def test_mixed_kv_and_lagged_visits_have_distinct_storage(self):
        plain = {k: v for k, v in state(3, 4).items() if not k.startswith("lag_")}
        plan = host.plan_weights("fixture", CALLS, WEIGHTS, routed=False, state_capacity=8,
                                 state=[plain, state(3, 4)])
        layout = plan["state_layout"]
        self.assertEqual([len(group) for group in layout["visits"]], [2, 3])
        self.assertEqual(layout["end"] - layout["start"], 4 * 256 + 128)
        for field, value in (("lag_shape", [1, 2, 16]), ("lag_capacity", 2),
                             ("lag_dtype", "torch.float32")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "lag"):
                self.plan([dict(plain, **{field: value}), state(3, 4)], False)

    def test_no_state_and_unchanged_topology_checks(self):
        for routed in (False, True):
            self.assertEqual(self.plan(None, routed)["state_leases"], 0)
            with self.assertRaisesRegex(ValueError, "visit order"):
                self.plan([state(0, 1)], routed)
            with self.assertRaisesRegex(ValueError, "calls disagree"):
                self.plan([state(0, 1)] * 3, routed)


if __name__ == "__main__":
    unittest.main()
