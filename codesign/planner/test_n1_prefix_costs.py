from dataclasses import replace
from unittest import TestCase, main, mock

from codesign.planner import model_n1, n1_prefix_costs, shape, timing


class N1PrefixCosts(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = shape.Shape()
        cls.route = shape.routes()[0][0]["visits"][0]
        cls.result = n1_prefix_costs.compile_pair(cls.route, slots=3)

    def test_real_pi_page_cut_is_not_a_retention_cut(self):
        first, second = self.result["fragments"]
        self.assertEqual(list(first), shape.transfers(self.catalog.obj["A.x143"]))
        self.assertEqual(list(second), shape.transfers(self.catalog.obj["A.x24"]))
        self.assertEqual([length for _, length in first], [26680, 14600])
        self.assertEqual(self.result["legal_cuts"], (2,))
        (slot,) = self.result["placement"]["slots"]
        self.assertNotIn("resident_packets", slot)
        self.assertEqual(slot["allocation"], [0, timing.SLOT])
        self.assertEqual(slot["payload"], [16, timing.SLOT - 16])
        self.assertEqual([span[0] for span in self.result["transient"]],
                         [timing.SLOT + 16, 2 * timing.SLOT + 16])

    def test_calibrated_pair_services_price_whole_slot(self):
        cold, hit = self.result["cold"], self.result["retained"]
        self.assertEqual((cold["elapsed"], hit["elapsed"]), (113469, 72067))
        self.assertEqual(cold["consumer"], hit["consumer"])
        for arm in (cold, hit):
            self.assertEqual((arm["sd"], arm["posts"], arm["sd_wait_on_pi"]), (0, 0, 0))
        self.assertEqual(self.result["avoided_ticks"], 41402)
        self.assertEqual(self.result["placement_audit"]["score"], 41402)

    def test_single_fragment_expert_uses_one_cut(self):
        route = shape.routes()[0][1]["visits"][0]
        result = n1_prefix_costs.compile_pair(route, slots=3)
        self.assertEqual(result["legal_cuts"], (1,))
        self.assertEqual(result["placement"]["slots"][0]["allocation"], [0, timing.SLOT])

    def test_two_transient_operands_remain_reserved(self):
        with self.assertRaisesRegex(ValueError, "reserve two transient pair operands"):
            n1_prefix_costs.compile_pair(self.route, slots=2)

    def test_setup_charged_once_can_make_no_retention_best(self):
        short = n1_prefix_costs.compile_pair(self.route, 3, operand=None, setup_ticks=50000)
        self.assertIsNone(short["slot_owner"])
        self.assertEqual(short["placement_audit"]["total_scaled_ticks"],short["cold"]["elapsed"])
        longer = n1_prefix_costs.compile_pair(self.route,3,operand=None,setup_ticks=50000,visits=2)
        self.assertEqual(longer["slot_owner"]["expert"], "A.x143")
        self.assertEqual(longer["placement_audit"]["score"], 2*41402-50000)

    def test_later_pair_compares_both_choices_in_one_guarded_slot(self):
        result = n1_prefix_costs.compile_pair(self.route, slots=4, pair_index=13, operand=None)
        self.assertEqual(result["pair_index"], 13)
        self.assertEqual(result["slot_owner"], {"slot": 0, "expert": "A.x149", "operand": 1})
        (slot,) = result["placement"]["slots"]
        self.assertEqual(slot["allocation"], [0, timing.SLOT])
        self.assertEqual([row["role"] for row in slot["request_extents"]], ["A.x149"] * 2)
        self.assertEqual([n for _, n in result["fragments"][1]], [41144, 136])
        first, second = result["choices"]
        self.assertEqual((first["expert"], second["expert"]), ("A.x59", "A.x149"))
        self.assertEqual((first["avoided_ticks"], second["avoided_ticks"]), (40312, 41401))
        self.assertEqual(result["legal_cuts"], (2,))
        self.assertEqual(result["placement_audit"]["score"], 41401)
        forced = n1_prefix_costs.compile_pair(self.route, slots=4, pair_index=13, operand=0)
        self.assertEqual(forced["slot_owner"], {"slot": 0, "expert": "A.x59", "operand": 0})
        self.assertEqual(forced["legal_cuts"], (1,))
        self.assertEqual(forced["placement_audit"]["score"], 40312)

    def test_both_irregular_operands_are_complete_and_either_can_be_selected(self):
        result = n1_prefix_costs.compile_pair(self.route, slots=3, pair_index=9, operand=1)
        self.assertEqual(result["slot_owner"], {"slot": 0, "expert": "A.x140", "operand": 1})
        self.assertEqual([[n for _, n in operand] for operand in result["fragments"]],
                         [[13112, 28168], [19448, 21832]])
        self.assertEqual([choice["legal_cuts"] for choice in result["choices"]], [(2,), (2,)])

    def test_ties_keep_first_operand(self):
        result = n1_prefix_costs.compile_pair(self.route, slots=3, pair_index=1, operand=None)
        self.assertEqual(result["slot_owner"], {"slot": 0, "expert": "A.x174", "operand": 0})

    def test_invalid_pair_indices_and_operand_are_rejected(self):
        for index in (-1, 16, True):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "outside the admitted visit"):
                n1_prefix_costs.compile_pair(self.route, slots=3, pair_index=index)
        with self.assertRaisesRegex(ValueError, "operand must be"):
            n1_prefix_costs.compile_pair(self.route, slots=3, operand=2)

    def test_rejects_sd_and_wrong_fragment_identity_on_either_operand(self):
        wave = model_n1.layer(self.route)(1)
        req = wave.requests[2]  # A.x24 is the second operand of the first pair.
        for changed, message in ((replace(req, sd=req.pi), "PI-only catalog"),
                                 (replace(req, band=replace(req.band, role="A.x1")), "complete N1 expert")):
            broken = replace(wave, requests=(*wave.requests[:2], changed, *wave.requests[3:]))
            with mock.patch.object(model_n1, "layer", return_value=lambda _: broken):
                with self.assertRaisesRegex(ValueError, message):
                    n1_prefix_costs.compile_pair(self.route, slots=3, operand=0)


if __name__ == "__main__":
    main()
