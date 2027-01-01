import unittest

from cache_cost import charge


def work(**extra):
    return dict(stages=[dict(op="a", token_start=True, pre_cpu=1000., blocks=[dict(name="x", cpu=3000., rsp=9000.)]),
                        dict(op="b", token_start=True, pre_cpu=0., blocks=[], program=[
                            dict(id="c", resource="CPU", work_us=500.), dict(id="r", resource="RSP", work_us=700.)])], **extra)


class CacheCost(unittest.TestCase):
    def test_unknown_program_says_so(self):
        same, report = charge(work())
        self.assertEqual(same, work())
        self.assertEqual(report["standing"], "missing")

    def test_only_the_difference_from_the_priced_build_is_charged_and_only_to_the_cpu(self):
        given = dict(source="tape", pass_ms=[[3, 4, 5], [.5, 1, 2]], base_pass_ms=[[2, 2, 2], [1, 1.25, 2]])
        done, report = charge(work(cpu_refills=given))
        one, two = done["stages"]
        self.assertAlmostEqual(one["pre_cpu"], 1500.)
        self.assertAlmostEqual(one["blocks"][0]["cpu"], 4500.)
        self.assertEqual(one["blocks"][0]["rsp"], 9000.)
        self.assertAlmostEqual(two["program"][0]["work_us"], 250.)
        self.assertEqual(two["program"][1]["work_us"], 700.)
        self.assertEqual(report["passes"][0]["range_ms"], [1, 3])

    def test_refills_need_a_source_and_cpu_work(self):
        with self.assertRaises(ValueError):
            charge(work(cpu_refills=dict(pass_ms=[[1, 1, 1]])))
        with self.assertRaises(ValueError):
            charge(dict(stages=[dict(op="a", blocks=[])], cpu_refills=dict(source="t", pass_ms=[[1, 1, 1]])))


if __name__ == "__main__":
    unittest.main()
