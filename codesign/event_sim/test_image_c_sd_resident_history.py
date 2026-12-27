import unittest

from .image_c_sd_resident_history import (
    COMBINE_COUNT, TICK_HZ, layer_components, resident_head, target_budget,
)


class ResidentHistory(unittest.TestCase):
    def test_disjoint_layer_walls_and_one_setup(self):
        cold = dict(wall=[0, 10, 20, 30, 40], setup=2)
        result = layer_components([1] * 5, 5, cold, [0, 5, 10, 15, 20], hot_setup=3)
        self.assertEqual(result, dict(cold=20, hot=10, expert_setup=14 / 5,
                                      combine=COMBINE_COUNT))

    def test_measured_head_counts_marked_components_once(self):
        def case(mode):
            return dict(mode=mode, bands=[None] * 250, ok=1, start=20, end=120, total=100,
                        kernel=dict(lo=0, hi=3, total=3),
                        activation=dict(lo=5, hi=9, total=4,
                                        preload=1536 if mode == "adjusted" else 0),
                        **{"global": dict(lo=122, hi=128, total=6, gap=2)})

        receipt = dict(mode="image_c", timing_usable=True, rows=32000, timing_scope="band",
                       board=dict(bytes=104448), vector_prep=dict(total=11),
                       cases=[case(m) for m in ("retimed", "adjusted", "adjusted", "retimed")])
        for arm in ("retimed", "adjusted"):
            receipt[arm] = dict(with_prep_kernel_activation_and_merge=126)
        self.assertEqual(resident_head(receipt)["adjusted"]["total"], 126)
        receipt["cases"][1]["activation"]["preload"] = 0
        with self.assertRaises(ValueError):
            resident_head(receipt)


    def test_target_budget_replaces_expert_walls_and_keeps_fixed_terms(self):
        count = dict(head=1, fixed_body=2, embedding_pi=3, router=4, combine=5,
                     cold=1000, hot=2000, expert_setup=3000)
        resident = {128: dict(count=count, mean_ms=4000)}
        replay = dict(tokens=535, layouts={"full_usb": {"histories": {
            "static": {"scenarios": {"resident": resident}},
        }}})
        hot = {"cases": [dict(arm="resident", consumer_count=22, gate_count=8,
                              kernel_count=2, exposed_pi_count=13, total_count=50)]}
        cold = {"cases": [dict(arm="resident", consumer_count=23, gate_count=7,
                               kernel_count=3, exposed_pi_count=17, total_count=70)]}
        summary = target_budget(replay, cold, hot)
        self.assertEqual(summary["routed_experts_per_layer"], 4)
        self.assertEqual(summary["expert_scenario_count"], dict(
            measured_all_hot_with_pi=52,
            zero_sd_cold_exposed_pi_unchanged=50,
            all_hot_consumer_and_gate_only=32,
        ))
        context = summary["contexts"][128]
        self.assertEqual(context["models"]["measured_all_hot_with_pi"],
                         (15 + 12 * 52) * 1000 / TICK_HZ)
        self.assertEqual(context["budgets"][1200]["expert_budget_ms"], 1200 - 15000 / TICK_HZ)
        self.assertEqual(context["budgets"][1030]["gap_ms"]["current_full_usb_static"], 2970)
