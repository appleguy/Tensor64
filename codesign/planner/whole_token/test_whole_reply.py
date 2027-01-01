import itertools
from pathlib import Path
import random
import tempfile
import unittest

import plan
from check_list import check
from play_list import play
from geometry import PlacementError
from launches import best_split, kept_choices, largest, launch
from launches import useful_sizes
from whole_reply import bound, combine, cost, evaluate, every, reply_work, search, settings, traffic, under, uniform_picks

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

    def test_an_input_read_by_several_matrices_is_coded_once(self):
        def cpu(*codes):
            work = dense()
            for stage, rows in zip(work["stages"], codes):
                stage["codes"] = [dict(input=name, format=form, us=dict(position=1000.)) for name, form in rows]
            return evaluate(plan, work, MACHINE, 5, 4, CHOICE)["resources"]["CPU"]["busy_ms"]
        once = cpu([("x", "q8")])
        self.assertAlmostEqual(once - cpu(), 8.)    # 5 prompt positions and 3 later ones
        self.assertAlmostEqual(cpu([("x", "q8"), ("x", "q8")], [("x", "q8")]), once)
        self.assertAlmostEqual(cpu([("x", "q8"), ("x", "q4")]) - once, 8.)
        self.assertAlmostEqual(cpu([("x", "q8")], [("y", "q8")]) - once, 8.)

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

    def test_every_setting_is_timed_and_a_stopped_run_goes_on(self):
        work = dense(1)
        quick = search(plan, work, MACHINE, 2, 2)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            state = Path(folder) / "state"
            whole = every(plan, work, MACHINE, 2, 2, processes=2, state=state)
            rows = state.read_text().splitlines()
            state.write_text("\n".join(rows[:50] + [rows[50][:9]]) + "\n")
            again = every(plan, work, MACHINE, 2, 2, processes=2, state=state)
            with self.assertRaisesRegex(ValueError, "another problem"):
                every(plan, work, MACHINE, 2, 3, processes=2, state=state)
        self.assertEqual(whole["plans_tried"], 8*4*5*4*2*2*4)
        self.assertEqual((whole["reply_ms"], whole["choice"]), (again["reply_ms"], again["choice"]))
        self.assertLessEqual(whole["reply_ms"], quick["reply_ms"])

    def test_planner_picks_the_program_and_bounds_every_one(self):
        work = dense(2, options={"scan": ["all", "two"]})
        block = lambda name, size, rsp, **more: dict(name=name, bytes=size, cpu=5., rsp=rsp, home="cart", **more)
        work["stages"] += [
            dict(op="all rows", positions="last", pre_cpu=0., pre_rsp=0., when={"scan": ["all"]},
                 blocks=[block(f"t{k}", 64000, 900.) for k in range(8)]),
            dict(op="coarse", positions="last", pre_cpu=0., pre_rsp=0., when={"scan": ["two"]},
                 blocks=[block(f"c{k}", 16000, 300.) for k in range(8)]),
            dict(op="chosen", positions="last", pre_cpu=0., pre_rsp=0., when={"scan": ["two"]},
                 blocks=[block(f"r{k}", 512, 9., known_after="coarse", joins=False) for k in range(4)])]
        result = search(plan, work, MACHINE, 3, 2)
        self.assertEqual(result["choice"]["processors"]["scan"], "two")
        self.assertLessEqual(bound(plan, work, MACHINE, 3, 2)["ms"], result["reply_ms"])
        names = lambda way: [stage["op"] for stage in under(work, {"scan": way})["stages"]]
        self.assertIn("all rows", names("all"))
        self.assertNotIn("all rows", names("two"))
        with self.assertRaisesRegex(ValueError, "no such option"):
            under(work, {"scan": "three"})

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

    def test_idle_causes_add_up_and_no_setting_beats_the_bound(self):
        row = dict(name="phrase", bytes=512, needed_before="layer 2")
        for work, picks in ((dense(small_read=row), None), (experts(), uniform_picks(experts(), 6, 3))):
            limit = bound(plan, work, MACHINE, 4, 3, picks=picks)["ms"]
            self.assertGreater(limit, 0)
            for choice in itertools.product((1, 4), (1, 3), (2,), plan.RAM_RULES, (0, 1)):
                for batch, carry in itertools.product((1, 2, 4), (1, 3)):
                    got = evaluate(plan, work, MACHINE, 4, 3, choice, picks=picks, batch=batch, carry=carry)
                    self.assertLessEqual(limit, got["reply_ms"] + 1e-9)
                    for name in ("CPU", "RSP"):
                        part = got["resources"][name]
                        self.assertAlmostEqual(sum(part["idle_by_cause_ms"].values()), part["idle_ms"], places=6)

    def test_playable_list_is_safe_at_any_speed(self):
        """Play the lines with random durations; no buffer may be reused early."""
        row = dict(name="phrase", bytes=512, needed_before="layer 2")
        big = dense(small_read=row, width=1024)
        for stage in big["stages"]:
            for block in stage["blocks"]:
                block.pop("home")
        big["cart_windows"] = [[0x10100000, 0x10100000 + (1 << 19)]]
        big["ram_fixed"][0]["bytes"] = (8 << 20) - (600 << 10)
        for work, picks in ((big, None), (experts(), uniform_picks(experts(), 7, 3))):
            for choice, carry in (((2, 1, 2, "first", 1), 1), ((2, 2, 1, "spread", 0), 2)):
                text = traffic(plan, work, MACHINE, 4, 4, choice, picks=picks, carry=carry)
                self.assertEqual(check(text), [])
                rows = {kind: [] for kind in ("card", "move", "work")}
                for line in text:
                    word = line.split(None, 7)
                    if word[0] in ("card", "move", "work", "step"):
                        rows["work" if word[0] == "step" else word[0]].append(word)
                for kind, lines in rows.items():
                    self.assertEqual([int(r[1]) for r in lines], list(range(len(lines))), kind)
                self.assertTrue(rows["move"])
                if picks is None:
                    self.assertTrue(rows["card"])
                wait = lambda word: -1 if word == "-" else int(word)
                for seed in range(20):
                    draw, done, span = random.Random(seed), dict(card=[], move=[], work=[]), dict(card=[], move=[], work=[])
                    want = {kind: 0 for kind in rows}
                    while any(want[kind] < len(rows[kind]) for kind in rows):
                        moved = False
                        for kind in rows:
                            if want[kind] == len(rows[kind]):
                                continue
                            r = rows[kind][want[kind]]
                            needs = (dict(move=r[5], work=r[6]) if kind == "card" else
                                     dict(card=r[5], work=str(max(wait(r[6]), wait(r[7])))) if kind == "move" else
                                     dict(move=r[6]) if r[0] == "work" else {})
                            if any(wait(v) >= len(done[k]) for k, v in needs.items()):
                                continue
                            begin = max([done[kind][-1] if done[kind] else 0.,
                                         *(done[k][wait(v)] for k, v in needs.items() if wait(v) >= 0)])
                            done[kind].append(begin + draw.expovariate(1))
                            span[kind].append(begin)
                            want[kind] += 1
                            moved = True
                        self.assertTrue(moved, "the list waits on itself")
                    for k, r in enumerate(rows["move"]):
                        lo, size = int(r[3], 16), int(r[4])
                        for j, w in enumerate(rows["work"]):
                            # No landing is overwritten between its move and its use.
                            if w[0] == "work" and wait(w[6]) >= 0 and wait(w[6]) < k:
                                old = int(w[2], 16), int(w[3])
                                if old[0] < lo + size and lo < old[0] + old[1]:
                                    self.assertGreaterEqual(span["move"][k], done["work"][j])
                    for k, r in enumerate(rows["card"]):
                        lo, size = int(r[4], 16), int(r[3])
                        for j, m in enumerate(rows["move"]):
                            if wait(m[5]) >= 0 and wait(m[5]) < k:
                                if int(m[2], 16) < lo + size and lo < int(m[2], 16) + int(m[4]):
                                    self.assertGreaterEqual(span["card"][k], done["move"][j])

    def test_list_alone_gives_the_planner_time(self):
        """Nothing the planner used may be missing from the list."""
        for work, picks in ((dense(), None), (experts(), uniform_picks(experts(), 7, 3))):
            for choice, carry in (((2, 1, 2, "first", 1), 1), ((2, 2, 1, "spread", 0), 2)):
                text = traffic(plan, work, MACHINE, 4, 4, choice, picks=picks, carry=carry)
                self.assertEqual(check(text), [])
                want = evaluate(plan, work, MACHINE, 4, 4, choice, picks=picks, carry=carry)
                pi, sd = plan.PRICE.pi["default"], plan.PRICE.sd["default"]
                ends, busy = play(text, (pi.fixed_us, pi.rate_MBps), (sd.fixed_us, sd.rate_MBps))
                self.assertAlmostEqual(ends[-1], want["reply_ms"], delta=want["reply_ms"] * .03)
                self.assertAlmostEqual(busy["rsp"], want["resources"]["RSP"]["busy_ms"], places=1)
                self.assertAlmostEqual(busy["cpu"], want["resources"]["CPU"]["busy_ms"], places=1)

    def test_expert_neighbors_share_a_transfer(self):
        """Joined blocks move the same bytes and work with fewer transfers, never across experts."""
        work = experts()
        for stage in work["stages"]:
            stage["blocks"] = [dict(block, name=f'{block["name"]}.{part}', pool=f'{block["name"]}.{part}')
                               for block in stage["blocks"] for part in range(4)]
        work["pool"] = [dict(row, name=f'{row["name"]}.{part}') for row in work["pool"] for part in range(4)]
        picks = uniform_picks(work, 7, 3)
        alone, joined = (evaluate(plan, work, MACHINE, 4, 4, (2, 1, 2, "first", 1), picks=picks, carry=carry)
                         for carry in (1, 4))
        for name in ("CPU", "RSP"):
            self.assertAlmostEqual(*(row["resources"][name]["busy_ms"] for row in (alone, joined)))
        self.assertLess(joined["resources"]["PI"]["busy_ms"], alone["resources"]["PI"]["busy_ms"])
        lines = traffic(plan, work, MACHINE, 4, 4, (2, 1, 2, "first", 1), picks=picks, carry=4)
        self.assertTrue(any(line.startswith("work") and line.count(":") == 4 for line in lines))

    def test_card_reads_in_layout_order_pay_no_jump(self):
        work = dense(layers=6, width=1024)
        for stage in work["stages"]:
            for block in stage["blocks"]:
                block["home"] = "card"
        text = traffic(plan, work, MACHINE, 1, 3, (2, 1, 2, "first", 1))
        rows = [line.split() for line in text if line.startswith("card")]
        jumps = sum(int(a[2]) + int(a[3]) // 512 != int(b[2]) for a, b in zip(rows, rows[1:]))
        self.assertEqual(jumps, 2)  # back to the start once for each later token
        got = evaluate(plan, work, MACHINE, 1, 3, (2, 1, 2, "first", 1))
        price = plan.PRICE.sd["default"]
        expected = sum(price.occupancy(int(row[3]), False) for row in rows) + 3 * (price.jump_us or 0)
        self.assertAlmostEqual(got["resources"]["SD"]["busy_ms"], expected / 1000, places=6)

    def test_too_little_memory_is_refused(self):
        work = dense()
        work["ram_fixed"][0]["bytes"] = 9 << 20
        with self.assertRaises(PlacementError):
            evaluate(plan, work, MACHINE, 2, 2, CHOICE)

    PAIR = dict(rsp_measured={"1": [205.653, "console"], "2": [339., "console"]}, most=2)

    def test_launches_are_split_for_the_least_time(self):
        self.assertEqual(sorted(best_split(self.PAIR, 5, 2)), [1, 2, 2])
        self.assertEqual(best_split(self.PAIR, 5, 1), (1,)*5)
        parts = dict(cpu=dict(issue=1.), rsp=dict(weights=72.3), rsp_item=dict(arithmetic=133.35),
                     memory=dict(room=4096, fixed=1000, item=900))
        self.assertEqual(largest(parts), 3)
        self.assertAlmostEqual(sum(launch(parts, 2)["rsp"].values()), 339.)
        # Memory refuses a four.
        self.assertEqual(sorted(best_split(parts, 7, 9)), [1, 3, 3])
        with self.assertRaises(ValueError):
            largest(dict(parts, memory=dict(room=900, fixed=100, item=900)))

    def launched(self, **job):
        work = experts()
        for stage in work["stages"]:
            for block in stage["blocks"]:
                del block["cpu"], block["rsp"]
                block.update(job="rows", launches=3)
        work["jobs"] = dict(rows=dict(self.PAIR, cpu=dict(issue=[2., "counted"]), **job))
        return work

    def test_only_useful_launch_limits_are_tried(self):
        self.assertEqual(useful_sizes(self.PAIR, 5), (2,))                     # Two together always cost less than one and one.
        self.assertEqual(useful_sizes(dict(rsp=dict(run=1.), cpu_item=dict(x=1.), most=3), 3), (3,))
        # Large launches save RSP time here and cost CPU time: both ends stay.
        self.assertEqual(useful_sizes(dict(rsp_measured={"1": 10., "2": 12.}, cpu=dict(x=0.), most=2), 1), (1,))

    def test_asking_for_data_takes_cpu_time(self):
        price = lambda us: {**MACHINE, "build_prices": dict(t=dict(source="t", sd_clock_mhz=100,
            pi=dict(default=dict(rate_MBps=50., fixed_us=20., handover_us=0., irq_us=None, cpu_us=us)),
            sd=dict(default=dict(rate_MBps=40., fixed_us=300., jump_us=100., cpu_us=2*us))))}
        work = dict(dense(), build="t")
        for stage in work["stages"]:
            for block in stage["blocks"]:
                block["home"] = "card"
        free, paid = (evaluate(plan, work, price(us), 2, 2, CHOICE) for us in (0., 5.))
        # 12 blocks a pass, one block a transfer and a card read, two passes.
        self.assertAlmostEqual(paid["resources"]["CPU"]["busy_ms"] - free["resources"]["CPU"]["busy_ms"], 24*.015)

    def test_too_many_settings_are_taken_in_turn(self):
        work, picks = experts(3), [{str(k): [0, 1] for k in range(3)}]*3
        found = every(plan, work, MACHINE, 2, 2, picks=picks, processes=4, together=10)
        self.assertIn("no other memory setting helps", found["standing"])
        self.assertLessEqual(found["reply_ms"], search(plan, work, MACHINE, 2, 2, picks=picks)["reply_ms"] + 1e-6)

    def test_planner_picks_the_launch_size(self):
        work, picks = self.launched(), [{str(k): [0, 1] for k in range(7)}]*6
        ask = dict(picks=picks)
        one = evaluate(plan, work, MACHINE, 5, 2, CHOICE, where=(("rows: positions a launch", 1),), **ask)
        two = evaluate(plan, work, MACHINE, 5, 2, CHOICE, **ask)
        # 7 layers, 2 experts, 3 launches a group; five prompt positions, then one.
        self.assertEqual(one["launches"]["rows"]["launches"], {"1": 42*6})
        self.assertEqual(two["launches"]["rows"]["launches"], {"1": 42*2, "2": 42*2})
        self.assertAlmostEqual(two["resources"]["RSP"]["busy_ms"], 42*2*(.205653+.339))
        self.assertLess(two["reply_ms"], one["reply_ms"])
        found = search(plan, work, MACHINE, 5, 2, picks=picks)
        self.assertEqual(found["choice"]["processors"]["rows: positions a launch"], 2)
        self.assertLessEqual(found["bound"]["ms"], found["reply_ms"])
        self.assertEqual({part["source"] for part in found["launches"]["rows"]["ms"]}, {"console", "counted"})
        first, whole = (found["bound"]["floors_ms"][name] for name in ("first", "reply"))
        self.assertAlmostEqual(whole["RSP"], 42*2*(.205653+.339))
        self.assertAlmostEqual(whole["RSP"] - first["RSP"], 42*.205653)
        self.assertLessEqual(max(first.values()), found["first_ms"])

    def test_neighbors_in_one_transfer_keep_their_launches(self):
        picks = [{str(k): [0, 1] for k in range(7)}]*3
        work = self.launched()
        for stage in work["stages"]:
            stage["blocks"] = [dict(block, name=f'{block["name"]}{half}', pool=f'{block["pool"]}{half}')
                               for block in stage["blocks"] for half in "ab"]
        work["pool"] = [dict(row, name=f'{row["name"]}{half}') for row in work["pool"] for half in "ab"]
        alone, joined = (evaluate(plan, work, MACHINE, 2, 2, CHOICE, picks=picks, carry=carry) for carry in (1, 2))
        self.assertLess(joined["transfers"], alone["transfers"])
        self.assertEqual(alone["launches"]["rows"]["launches"], joined["launches"]["rows"]["launches"])
        self.assertAlmostEqual(alone["resources"]["RSP"]["busy_ms"], joined["resources"]["RSP"]["busy_ms"])

    def test_code_is_loaded_only_when_it_is_not_there(self):
        work = dense(2)
        work["jobs"] = {name: dict(kernel=name, code_bytes=size, load_us=20., rsp=dict(arithmetic=10.), most=8)
                        for name, size in (("a", 1500), ("b", 1000), ("c", 2000))}
        self.assertEqual(kept_choices(work), [(), ("a",), ("b",), ("c",)])
        for stage in work["stages"][:2]:
            stage["blocks"] = [dict(name=f'{stage["op"]} {k}', bytes=4096, home="cart", job=name)
                               for k, name in enumerate("aabc")]
        loads = lambda kept: sum(part["ms"] for row in evaluate(
            plan, work, MACHINE, 1, 1, CHOICE, where=(("code kept loaded", kept),))["launches"].values()
            for part in row["ms"] if part["part"] == "code load")
        # Each layer runs a a b c: three loads, or a once and b c b c.
        self.assertAlmostEqual(loads(()), .12)
        self.assertAlmostEqual(loads(("a",)), .10)

    def test_early_reads_start_before_the_choice_is_final(self):
        work = experts()
        for k, stage in enumerate(work["stages"]):
            stage.update(pre_cpu=10., known_after=f"route {k}")
            for block in stage["blocks"]:
                block["early_after"] = f"begin {k}"
        work["stages"] = [row for k, stage in enumerate(work["stages"]) for row in (
            dict(op=f"begin {k}", pre_cpu=10., pre_rsp=0., blocks=[]),
            dict(op=f"route {k}", pre_cpu=2000., pre_rsp=0., blocks=[]), stage)]
        late = dict(work, stages=[dict(stage, blocks=[{key: value for key, value in block.items() if key != "early_after"}
                                                      for block in stage["blocks"]]) for stage in work["stages"]])
        picks = [{str(k): [1, 3] for k in range(7)} for _ in range(3)]
        guessed = [dict(pick, early={str(k): [3] for k in range(7)}) for pick in picks]
        ask = lambda work, picks: evaluate(plan, work, MACHINE, 2, 2, CHOICE, picks=picks)
        slow, unguessed, right = ask(late, picks), ask(work, picks), ask(work, guessed)
        self.assertEqual(unguessed, slow)
        self.assertLess(right["first_ms"], slow["first_ms"])
        self.assertLess(right["later_ms"][0], slow["later_ms"][0])
        whole, _ = reply_work(work, 2, 2, picks=guessed)
        names = [[block["name"] for block in stage["blocks"]] for stage in whole["stages"] if stage["op"].endswith("experts 0")]
        self.assertEqual(names, [["e0.3", "e0.1"]]*2)

    def test_the_kept_start_of_each_group_is_a_choice(self):
        work = experts()
        work["pool"] = [dict(row, group=row["name"].split(".")[0]) for row in work["pool"]]
        name = "blocks of each group kept in the cartridge"
        self.assertEqual(settings(work)[name][0], 0)
        self.assertNotIn(name, settings(experts()))
        self.assertNotIn(name, settings(dict(work, cart_head=1)))
        picks = [{str(k): [1, 3] for k in range(7)}]*3
        whole, _ = reply_work(work, 2, 2, picks=picks, where=((name, 1),))
        self.assertEqual(whole["cart_head"], 1)

    def test_work_between_launches_keeps_the_rsp_idle(self):
        def first(overlap, **costs):
            work = dense(1)
            work["stages"][0].update(pre_cpu=0., pre_rsp=0.)
            work["stages"][0]["blocks"] = [dict(name=f"w{k}", bytes=16, home="cart", rsp=1000., **costs) for k in range(4)]
            return evaluate(plan, work, MACHINE, 1, 1, CHOICE[:4] + (overlap,))
        rest = first(1, cpu=0.)["first_ms"]
        self.assertAlmostEqual(first(1, cpu=300.)["first_ms"], rest)
        for overlap in (0, 1):
            alone = first(overlap, cpu=0., alone_cpu_us=300.)
            self.assertAlmostEqual(alone["resources"]["CPU"]["busy_ms"], 1.2 + first(overlap, cpu=0.)["resources"]["CPU"]["busy_ms"])
            # The first block's data is still on its way while its CPU work runs.
            self.assertGreaterEqual(alone["first_ms"], rest + .9)
            self.assertLessEqual(alone["first_ms"], rest + 1.2 + 1e-9)

    def test_work_prepared_ahead_leaves_the_rsp_idle_for_less_time(self):
        work = dense(1)
        work["stages"][0].update(pre_cpu=0., pre_rsp=0.)
        work["jobs"] = {"row": dict(most=1, alone=dict(setup=100.), rsp=dict(run=1000.))}
        work["stages"][0]["blocks"] = [dict(name=f"w{k}", bytes=16, home="cart", job="row", launches=2, alone_cpu_us=50.) for k in range(4)]
        work["prepare_ahead"] = {"half": dict(ready={"row": dict(launch=.5, block=1.)}, ram_bytes=64),
                                 "self start": dict(ready={"row": dict(launch=1., block=1.)}, start_us={"row": 7.})}
        name = "launches prepared ahead"
        self.assertEqual(settings(work)[name], ("none", "half", "self start"))
        now, half, whole = (evaluate(plan, work, MACHINE, 1, 1, CHOICE[:4] + (1,), where=((name, pick),)) for pick in settings(work)[name])
        cpu = [row["resources"]["CPU"]["busy_ms"] for row in (now, half, whole)]
        self.assertAlmostEqual(cpu[0], cpu[1])
        self.assertAlmostEqual(cpu[2] - cpu[0], 8 * .007)
        # 4 blocks: 250 us of pauses each, then 100, then none. The first block also waits for its data.
        self.assertAlmostEqual(now["first_ms"] - half["first_ms"], .6, delta=.151)
        self.assertGreater(half["first_ms"], whole["first_ms"])
        with self.assertRaises(ValueError):
            evaluate(plan, dict(work, prepare_ahead={"x": dict(ready={"none such": {}})}), MACHINE, 1, 1, CHOICE, where=((name, "x"),))

    def test_picked_items_can_run_in_another_order(self):
        work = experts()
        picks = [{str(k): pick for k in range(7)} for pick in ([0, 1], [1, 2], [1, 2], [1, 3])]
        ran = {}
        for how in ("listed", "alternate", "most used first"):
            whole, _ = reply_work(work, 4, 1, picks=picks, where=(("order of the picked items", how),))
            ran[how] = [block["name"][-1] for block in whole["stages"][0]["blocks"]]
        self.assertEqual(ran, {"listed": list("0123"), "alternate": list("1320"), "most used first": list("1203")})

    def test_a_launch_can_keep_the_rsp_idle(self):
        work = dense(1)
        work["jobs"] = dict(rows=dict(rsp=dict(all=30.), alone=dict(issue=4.), alone_item=dict(codes=1.), most=2))
        work["stages"][0]["blocks"] = [dict(name="w", bytes=4096, home="cart", job="rows", launches=3)]
        block = reply_work(work, 5, 1)[0]["stages"][0]["blocks"][0]
        self.assertAlmostEqual(block["alone_cpu_us"], 3*(3*4. + 5*1.))
        self.assertAlmostEqual(block["rsp"], 3*3*30.)

    def test_a_choice_comes_on_top_of_the_work_an_item_has(self):
        work = dense(1)
        work["jobs"] = dict(rows=dict(rsp=dict(all=30.), most=1), norm=dict(rsp=dict(all=7.), most=1))
        work["stages"][0]["blocks"] = [dict(name="w", bytes=4096, home="cart", cpu=dict(position=3.), job="rows", launches=2,
                                            kind="norm", either=dict(cpu=dict(cpu=5.), rsp=dict(job="norm", launches=.5)))]
        for where, cpu, rsp in (("cpu", 8., 60.), ("rsp", 3., 63.5)):
            whole, _ = reply_work(work, 2, 1, where=(("norm", where),))
            block = whole["stages"][0]["blocks"][0]
            self.assertAlmostEqual(block["cpu"], 2*cpu)
            self.assertAlmostEqual(block["rsp"], 2*rsp)

    def test_a_choice_with_the_wrong_cost_name_is_refused(self):
        """A step's "cpu" used to be dropped without a word, so its work cost nothing."""
        for change in (dict(kind="norm", either=dict(cpu=dict(cpu=200.))), dict(kind="norm", either=dict(cpu=dict(pre_cpus=200.))), dict(rsp=3.)):
            work = dense(1)
            work["stages"][0].update(change)
            with self.assertRaisesRegex(ValueError, "no such cost here"):
                reply_work(work, 2, 1)

    def test_processor_and_launch_size_are_chosen_together(self):
        """Work goes to the RSP if its launches are cheap enough; a tie frees the CPU."""
        for fixed, item, home in ((5., 20., "rsp"), (400., 300., "cpu")):
            work = dense(2)
            work["jobs"] = dict(norm=dict(cpu=dict(issue=1.), rsp=dict(setup=fixed), rsp_item=dict(arithmetic=item), most=4))
            for k, stage in enumerate(work["stages"][:2]):
                stage.pop("pre_cpu"), stage.pop("pre_rsp")
                stage.update(kind="norm", either=dict(cpu=dict(pre_cpu=200., pre_rsp=0.), rsp=dict(job="norm")))
            found = search(plan, work, MACHINE, 4, 3)
            self.assertEqual(found["choice"]["processors"]["norm"], home)
            self.assertLessEqual(found["bound"]["ms"], found["reply_ms"])


if __name__ == "__main__":
    unittest.main()
