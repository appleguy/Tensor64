import unittest

import plan
from geometry import PlacementError
from whole_reply import combine, cost, evaluate, reply_work, search, uniform_picks

MACHINE = dict(pi=dict(min_start_us=20), bus_MBps=50.,
               sd=dict(clock_mhz=100, join_lead_us=50, short_skip_us=20, short_skip_sectors=512,
                       clocks={"100": dict(rate_MBps=40., fixed_us=300., jump_us=100.)}))
CHOICE = 4, 1, 2, "first", 1


def dense(layers=3, width=320, **extra):
    stages = [dict(op=f"layer {k}", pre_cpu=dict(position=50., past=200.), pre_rsp=0.,
                   blocks=[dict(name=f"w{k}.{j}", bytes=width*64, cpu=20., rsp=100., home="cart")
                           for j in range(4)]) for k in range(layers)]
    stages.append(dict(op="output", positions="last", pre_cpu=500., pre_rsp=0., blocks=[]))
    return dict(model="invented", sd_clock_mhz=100, stages=stages,
                ram_fixed=[dict(name="state", bytes=1 << 20, bytes_per_position=4096)], cart_fixed=[], **extra)


def experts(layers=7, items=5, take=2, width=320):
    work = dense(1, width)
    work["stages"] = [dict(op=f"experts {k}", pre_cpu=100., pre_rsp=0., blocks=[
        dict(name=f"e{k}.{i}", pool=f"e{k}.{i}", bytes=width*32, cpu=10., rsp=80., choice=[str(k), i])
        for i in range(items)]) for k in range(layers)]
    work["choices"] = {str(k): dict(items=items, take=take) for k in range(layers)}
    work["pool"] = [dict(name=f"e{k}.{i}", bytes=width*32, uses=take/items)
                    for k in range(layers) for i in range(items)]
    return work


class WholeReply(unittest.TestCase):
    def test_cost_counts_positions_and_their_past(self):
        self.assertEqual(cost(dict(position=10., past=1., **{"pass": 5.}), 3, 4), 5+30+(4+5+6))
        self.assertEqual(cost(7., 3, 9), 21)
        with self.assertRaises(ValueError):
            cost(dict(token=1.), 1, 0)

    def test_every_resource_accounts_for_the_whole_reply(self):
        result = evaluate(plan, dense(), MACHINE, 5, 4, CHOICE)
        self.assertEqual(len(result["later_ms"]), 3)
        self.assertAlmostEqual(result["first_ms"] + sum(result["later_ms"]), result["reply_ms"])
        for row in result["resources"].values():
            self.assertAlmostEqual(row["busy_ms"] + row["idle_ms"], result["reply_ms"])
            self.assertGreaterEqual(min(row["first"]["idle_ms"], row["later"]["idle_ms"]), -1e-9)
        # RSP: 12 blocks of 100 us for each of 5 + 3 positions.
        self.assertAlmostEqual(result["resources"]["RSP"]["busy_ms"], 12*.1*8)
        # Attention over the past makes each token longer than the one before.
        self.assertEqual(result["later_ms"], sorted(result["later_ms"]))

    def test_small_read_starts_when_the_token_does(self):
        row = dict(name="phrase", bytes=512, needed_before="layer 2")
        result = evaluate(plan, dense(small_read=row), MACHINE, 3, 2, CHOICE)
        self.assertEqual(result["card_reads"], 4)
        self.assertEqual(result["bytes"]["card"], 4*512)
        whole, _ = reply_work(dense(small_read=row), 3, 2)
        plan.configure(whole, MACHINE)
        out = plan.run(CHOICE, emit=True)
        start = out[5]["token_marks_ms"][0] * 1000
        self.assertGreaterEqual(out[4][-1]["start"], start)
        self.assertLess(out[4][-1]["start"], start + 1)

    def test_small_read_names_what_is_wrong(self):
        for change in (dict(needed_before="none"), dict(known_after="output"), dict(bytes=0)):
            row = dict(dict(name="phrase", bytes=512, needed_before="layer 1"), **change)
            with self.assertRaises(ValueError):
                evaluate(plan, dense(small_read=row), MACHINE, 1, 1, CHOICE)

    def test_two_step_output_reads_chosen_rows_after_the_scan(self):
        work = dense()
        work["stages"].pop()
        work["output"] = dict(
            scan=dict(op="scan", positions="last", pre_cpu=0, pre_rsp=0,
                      blocks=[dict(name="top bits", bytes=8192, cpu=0., rsp=300., home="cart")]),
            selection=dict(op="rows", positions="last", pre_cpu=0, pre_rsp=0, row_count=2,
                           blocks=[dict(name=f"row {k}", rows=1, bytes=384, cpu=5., rsp=0., home="cart")
                                   for k in range(2)]))
        whole, _ = reply_work(work, 4, 2)
        plan.configure(whole, MACHINE)
        out = plan.run(CHOICE, emit=True)
        scan = out[5]["stage_times_ms"]["pass.0.scan"][1] * 1000
        rows = [t for t in out[3] if plan.B[t["i"]]["name"] == "row 0"]
        self.assertEqual(len(rows), 2)
        self.assertGreaterEqual(rows[0]["start"], scan)

    def test_combined_transfers_keep_bytes_and_work(self):
        stages = dense()["stages"]
        merged = combine(stages, 3)
        plain = [dict(s, blocks=[{k: v for k, v in b.items() if k != "home"} for b in s["blocks"]]) for s in stages]
        merged = combine(plain, 3)
        self.assertEqual([len(s["blocks"]) for s in merged], [2, 2, 2, 0])
        for key in ("bytes", "cpu", "rsp"):
            self.assertEqual(sum(b[key] for s in merged for b in s["blocks"]),
                             sum(b[key] for s in stages for b in s["blocks"]))

    def test_prompt_reads_the_union_of_chosen_experts(self):
        work = experts()
        with self.assertRaisesRegex(ValueError, "give picks"):
            evaluate(plan, work, MACHINE, 2, 2, CHOICE)
        picks = [{str(k): pick for k in range(7)} for pick in ([0, 1], [1, 2], [3, 4])]
        whole, _ = reply_work(work, 2, 2, picks=picks)
        prompt = whole["stages"][0]["blocks"]
        self.assertEqual([b["name"] for b in prompt], ["e0.0", "e0.1", "e0.2"])
        self.assertEqual([b["rsp"] for b in prompt], [80., 160., 80.])
        self.assertGreater(evaluate(plan, work, MACHINE, 2, 2, CHOICE, picks=picks)["reply_ms"], 0)

    def test_search_never_returns_a_plan_worse_than_its_start(self):
        work = experts()
        picks = uniform_picks(work, 9, 1)
        start = evaluate(plan, work, MACHINE, 6, 4, (8, 1, 2, "first", 1), picks=picks)
        self.assertLessEqual(search(plan, work, MACHINE, 6, 4, picks=picks)["reply_ms"], start["reply_ms"])

    def test_planner_picks_the_processor_for_each_kind(self):
        work = dense()
        for stage in work["stages"][:3]:
            stage["pre_cpu"] = 0.
            for block in stage["blocks"]:
                block.update(kind="product", either=dict(cpu=dict(cpu=900., rsp=0.), rsp=dict(cpu=20., rsp=100.)))
        slow = evaluate(plan, work, MACHINE, 4, 2, CHOICE)
        best = search(plan, work, MACHINE, 4, 2)
        self.assertEqual(slow["choice"]["processors"], {"product": "cpu"})
        self.assertEqual(best["choice"]["processors"], {"product": "rsp"})
        self.assertLess(best["reply_ms"], slow["reply_ms"])
        with self.assertRaises(ValueError):
            evaluate(plan, work, MACHINE, 4, 2, CHOICE, where=(("product", "fpga"),))

    def test_too_little_memory_is_refused(self):
        work = dense()
        work["ram_fixed"][0]["bytes"] = 9 << 20
        with self.assertRaises(PlacementError):
            evaluate(plan, work, MACHINE, 2, 2, CHOICE)


if __name__ == "__main__":
    unittest.main()
