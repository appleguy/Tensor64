import unittest

from .image_c_sd_resident_history import COMBINE_COUNT, layer_components, resident_head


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
