"""python test_planner.py (about a minute). The checker must accept the exported schedules and refuse each broken copy."""
import copy, glob, json, os, unittest
from types import SimpleNamespace
from unittest.mock import patch
import bound, check, flow, model, sdread, shape, system, tick, timing
HERE = os.path.dirname(os.path.abspath(__file__)); S = shape.Shape(); R = shape.routes()
FILES = sorted(glob.glob(HERE + "/plans/prompt*-position*.json")); tokens = lambda d: {t["pos"]: t["visits"] for t in R[d["prompt"]]}[d["position"]]

class Schedule(unittest.TestCase):
    def test_as_built_critical_path(s):
        import critical
        total, _, path, _ = critical.path(critical.AsBuilt())
        s.assertAlmostEqual(total, 455.473923, places=5)
        s.assertAlmostEqual(sum(ms for _, ms in path), total)

    def setUp(s): s.d = json.load(open(FILES[0])); s.tok = tokens(s.d)
    def refuse(s, word, change): d = copy.deepcopy(s.d); change(d); bad = check.check(d, S, s.tok); s.assertTrue(any(word in b for b in bad), (word, bad[:3]))
    def test_accepts(s):
        for f in FILES: d = json.load(open(f)); s.assertEqual(check.check(d, S, tokens(d)), [], f); s.assertGreaterEqual(d["period_ms"], d["bound_ms"])
    def test_lost_transfer(s): s.refuse("bytes missing", lambda d: d["transfers"].pop(100))
    def test_wrong_card_address(s): s.refuse("wrong card address", lambda d: d["transfers"][100].update(card=d["transfers"][100]["card"] + 8))
    def test_bus_overlap(s):
        def f(d): x = d["transfers"][100]; w = x["end"] - x["start"]; x["start"] = d["transfers"][101]["start"]; x["end"] = x["start"] + w
        s.refuse("bus overlap", f)
    def test_free_speed(s): s.refuse("price", lambda d: d["transfers"][100].update(end=d["transfers"][100]["end"] - .1))
    def test_memory_twice(s):
        def f(d): y = next(y for y in d["stays"] if y["permanent"]); z = next(z for z in d["stays"] if not z["permanent"] and z["bytes"] == y["bytes"]); move = y["addr"] - z["addr"]; z["addr"] += move; [x.update(ram=x["ram"] + move) for x in d["transfers"] if x["stay"] == z["id"]]
        s.refuse("memory used twice", f)
    def test_used_too_early(s):
        def f(d): y = next(y for y in d["stays"] if not y["permanent"]); y["uses"][0]["start"] = y["from"]
        s.refuse("before arrival", f)
    def test_given_up_too_early(s): s.refuse("after release", lambda d: d["stays"][5].update(to=d["stays"][5]["uses"][-1]["end"] - 1))
    def test_wrong_expert(s):
        def f(d): y = next(y for y in d["stays"] if y["bytes"] == 41280); y["uses"] = []
        s.refuse("uses the wrong objects", f)
    def test_rsp_twice(s): s.refuse("RSP overlap", lambda d: d["rsp"][10].update(end=d["rsp"][11]["end"]))

class Times(unittest.TestCase):
    def test_as_built(s): m = timing.as_built(); s.assertAlmostEqual(m.now, 455.86, delta=.05)
    def test_bound_plan_tick(s):
        tok = tokens(json.load(open(FILES[0]))); lb = bound.solve(S, [tok], 68)["period"]; b = bound.solve(S, [tok], 56)
        p = flow.Flow(S, [tok] * 4, {(g[0], g[1]) for g, v in b["keep"].items() if v > .5}, 68, cyclic_len=33); a, t, n, d = tick.run(p); print("bound %.2f, replay %.2f, Tick %.2f ms" % (lb, a, t))
        s.assertLess(lb, a); s.assertLess(abs(t / a - 1), .003)
    def test_bound_is_monotone(s): tok = tokens(json.load(open(FILES[0]))); a, b, c = (bound.solve(S, [tok], n)["period"] for n in (60, 68, 75)); s.assertTrue(a > b > c)

class Inputs(unittest.TestCase):
    def test_sectors(s): c = sdread.commands([5, 5, 6, 9, 200], g=3); s.assertEqual(c, [(5, 5), (200, 1)]); w = set(range(0, 3000, 7)); s.assertTrue(w <= {a + i for a, n in sdread.commands(w) for i in range(n)})
    def test_sd_beside_cart(s):
        for k in (1, 2, 4, 8, 16): s.assertAlmostEqual(model.sd_seen_us(k, 65536)[2] / 1292, 1, delta=.02)      # console, run-5: 1,292 us for every size behind 64 KiB transfers
        for r in model.rows("sd", lambda r: r["load"] == "pi"): t, late, _ = model.sd_seen_us(int(r["sectors_or_depth"]), 4096); s.assertTrue(.93 * t < float(r["p50_us"]) < late and late - t < 86)      # 4 KiB transfers
    def test_frozen(s): s.assertEqual(json.load(open(HERE + "/data/predictions.json")).keys(), model.predict().keys())


class Deployment(unittest.TestCase):
    def test_borrowed_slots_stop_at_base(self):
        import ahead
        self.assertEqual([ahead.slots(p, 67) for p in (111, 112, 127, 128)], [70, 67, 67, 67])
        self.assertEqual(ahead.slots(0, 90), 96)
        for p in range(128):
            available = (7 - p//16) * 18 * 8192 - 16
            self.assertEqual(ahead.slots(p, 67), min(96, 67 + max(0, int(available / 41312))))

    def test_rgb16_allocation_and_traffic_are_independent(self):
        narrow, wide = system.Screen(), system.Screen(640, 1)
        self.assertEqual(narrow.allocated, 307200)
        self.assertEqual(wide.allocated, narrow.allocated)
        self.assertEqual(system.Screen(640, 2).allocated - narrow.allocated, 307200)
        self.assertEqual(system.Screen(320, 2, padding=307200).allocated, system.Screen(640, 2).allocated)
        self.assertEqual([narrow.traffic, wide.traffic], ["16", "32"])
        self.assertEqual(system.lost(21048, free=57912), 0)
        self.assertEqual(system.lost(21049, free=57912), 1)

    def test_replay_measured_boot_and_history(self):
        import measured
        recorded = measured.recorded(system.TEXT)
        control = dict(at=(7,), cpu_mem=.5)
        one_wide = system.positions(display="32", boot=69, **control)
        two_wide = system.positions(display="32", boot=62, **control)
        with patch.object(system, "text", side_effect=AssertionError("wrong trace")):
            self.assertEqual(system.positions(display=system.Screen(640, 1), history=recorded,
                                              boot=69, **control), one_wide)
            self.assertEqual(system.positions(display=system.Screen(640, 2), history=recorded,
                                              boot=69, **control), two_wide)
            self.assertEqual(system.positions(display=system.Screen(640, 2), history=recorded,
                                              boot_screen=system.Screen(640, 2), boot=62, **control), two_wide)
            self.assertEqual(system.positions(display="32", history=recorded, boot=70, free=57912,
                                              memory=21049, **control), one_wide)
        visits, forecast = recorded
        with self.assertRaisesRegex(ValueError, "15 visits"):
            system.positions(at=(7,), history=({**visits, 7: visits[7][:8]}, forecast))
        # The sampled card build diverges from greedy decoding after position 14.
        card = measured.recorded()
        self.assertNotEqual(system.positions(at=(23, 55), what="moved", history=card),
                            system.positions(at=(23, 55), what="moved", history=recorded))


class System(unittest.TestCase):
    def test_nothing_added(s): m = system.token(); s.assertAlmostEqual(m.now, timing.as_built().now, places=6); s.assertEqual(system.faults(m), [])
    def test_seen_at_end_of_transfer(s):
        m = system.token(system.reads(63, "start", 3, 72)); s.assertEqual(system.faults(m), []); seen = next(a for a, b, n in m.cpu_log if n == "collect"); s.assertGreaterEqual(seen, m.jobs[-1][1]); s.assertEqual(len(m.jobs), 63)
        s.assertAlmostEqual(m.jobs[-1][1] - m.jobs[0][0], 63 * .36627, delta=.01)
        for a, b, *_ in m.bus: s.assertFalse(a < seen < b)
    def test_early_use_waits(s): early, late = (system.token(system.reads(256, "start", v, 72, pump=range(v))) for v in (1, 8)); s.assertGreater(early.now, late.now + 20); s.assertEqual(system.faults(early) + system.faults(late), []); s.assertEqual(len(early.jobs), 256)
    def test_never_more_than_the_list(s):
        m = system.token(system.reads(200, "start", 6, 72, pump=range(6)))
        for a, b, n in m.cpu_log:
            if n == "queue": s.assertLessEqual(sum(x[1] > b for x in m.jobs if x[0] <= b + 64 * .367) , 64)
    def test_rdp_order(s):
        m = system.token(system.drawing(1500, range(15), 15 * 153600)); s.assertEqual(len(m.draws), 15); s.assertTrue(all(b - a > 153600 / 225e3 for a, b in m.draws)); s.assertEqual(system.faults(m), []); s.assertGreater(m.now, system.token(system.drawing(1500, range(15))).now)
    def test_reads_what_the_console_read(s):
        import system_check
        for a, got in system_check.READ.items():
            for k in ({}, dict(grow=True), dict(card=True), dict(grow=True, card=True)):
                for v, g in zip(system.positions(ahead=a, at=(7, 23, 39, 55), what="moved", **k).values(), got): s.assertAlmostEqual(v / 1e6, g, delta=.0051)
            for v, g in zip(system.positions(ahead=a, at=(7, 23, 39, 55), what="moved", shared=True).values(), got): s.assertTrue(-.0051 < v / 1e6 - g < 2 * .041984 + .0051)       # the known miss, why it is off by default
    def test_transfers_beside_rsp(s):
        c, e = system.transfers(), system.transfers("emu/serial"); s.assertTrue(all(.02 < v < .06 for v in c["beside"].values())); s.assertTrue(all(v < 0 for v in e["beside"].values()))       # the emulator is the control
        z, m = system.token(), system.token(card=True); s.assertEqual(system.faults(m), []); d = lambda x: [b - a for a, b, _, n in x.bus if n == 41280]; s.assertLess(max(d(z)) - min(d(z)), 1e-6); s.assertLess(min(d(m)), min(d(z))); s.assertGreater(max(d(m)), max(d(z)))
    def test_picture_once(s): z = system.token().now; s.assertLess(system.token(display="off").now, z); s.assertLess(z, system.token(display="32").now)
    def test_attention_by_position(s):
        a = system.attention()["cpu"]; s.assertAlmostEqual(system.model.line([a[0], a[3]], 23), a[1][1], delta=.1); s.assertAlmostEqual(system.model.line([a[0], a[3]], 39), a[2][1], delta=.3)       # a straight line through the ends finds the middle
        for name in ("plain", "serial"): [s.assertAlmostEqual(x["attn"] - x.get("rsp", dict(sums=0))["sums"], system.model.line(a, p), delta=.25) for p, x in system.counters("console/" + name).items()]        # and the plain build shows the same
        x = system.positions(at=(7, 55), grow=True); y = system.positions(at=(7, 55), grow=False); s.assertLess(x[7], y[7]); s.assertAlmostEqual(x[55], y[55], delta=.5)
    def test_positions_grow_by_default(s):
        """Means over positions use each position's own CPU work. Console, 62 against 69 slots (sc64/sdcopy-20261224/c62 less a0): +5.1 and +4.3 ms at positions 7 and 23; with position 55's work there, +2.8 at 7."""
        a, b = (system.positions(boot=n, at=(7, 23)) for n in (69, 62))
        for p, console in ((7, 5.1), (23, 4.3)): s.assertAlmostEqual(b[p] - a[p], console, delta=.6)
    def test_sections(s): v = list(system.sections().values()); ops = timing.program()[0]; s.assertEqual(sum(o == ("launch", system.speed.SUMS) for i, o in enumerate(ops) if system.sections().get(i) == "attention"), 63); s.assertEqual(set(v), {"attention", "choose"})
    def test_memory_costs_slots(s):
        """The console kept 69 slots, and 62 with 307,200 bytes more of picture; a buffer that fits in what is left over costs none"""
        s.assertEqual([system.lost(n) for n in (0, 30000, 37680, 37681, 307200)], [0, 0, 0, 1, 7])
        at = range(6, 64, 8); s.assertEqual(system.positions(at=at, boot=69, memory=307200), system.positions(at=at, boot=62)); s.assertGreater(system.mean(at=at, boot=62), system.mean(at=at, boot=69))
    def test_shared_memory(s):
        z, m, f = system.token(), system.token(shared=True), system.misses(); s.assertEqual(system.faults(m), []); s.assertTrue(all(0 < f[k] < 1 for k in ("choose", "other"))); s.assertLess(max(f["net"]["attention"]), 0)       # the control shows no slowing
        cpu = lambda x, k: sum(b - a for n, a, b in x.work_log if n == k)
        for k in ("choose", "other"): s.assertAlmostEqual(cpu(m, k) - cpu(z, k), sum(f["net"][k]) / 4, delta=.05)
        busy = lambda x: sum(b - a for a, b, _ in x.rsp); both = system.token(shared="both"); s.assertAlmostEqual(cpu(m, "attention"), cpu(z, "attention"), places=6); s.assertAlmostEqual(busy(m), busy(z), places=6); s.assertGreater(busy(both), busy(z)); s.assertEqual(system.faults(both), [])
        full = system.token(shared=True, spread=dict(attention=0, choose=1, other=1)); s.assertGreater(full.now, m.now); s.assertEqual(system.faults(full), [])
class RenderWaits(unittest.TestCase):
    def test_vr4300_load_interlock_and_shared_unit(self):
        op = system.Vr4300Op
        load = op("load", writes=("t0",))
        use = op("integer", reads=("t0",), writes=("t1",))
        independent = op("integer", writes=("t2",))
        self.assertEqual(system.vr4300_cycles([load, use, independent]), 4)
        self.assertEqual(system.vr4300_cycles([load, independent, use]), 3)
        store = op("store")
        self.assertEqual(system.vr4300_cycles([store, load]), 4)
        self.assertEqual(system.vr4300_cycles([store, independent, load]), 4)
        self.assertEqual(system.vr4300_cycles([op("imul32"), independent]), 6)
        path = [op("imul32", writes=("lo",)), op("fadd", writes=("f0",)), independent]
        part = system.CpuSlice.from_vr4300_path("warm path", path, overhead_cycles=2, ram_bytes=16)
        self.assertEqual((part.cycles, part.ram_bytes), (11, 16))

    def test_vr4300_fp_bypass_and_single_issue(self):
        op = system.Vr4300Op
        integer = op("integer", writes=("t0",))
        measured = {"fadd": 3, "fmul32": 5, "fmul64": 8,
                    "fdiv32": 29, "fdiv64": 58}
        for kind, occupancy in measured.items():
            first = op(kind, reads=("f2", "f4"), writes=("f0",))
            dependent = op(kind, reads=("f0", "f4"), writes=("f2",))
            with self.subTest(kind=kind):
                self.assertEqual(system.vr4300_cycles([first, first]), 2 * occupancy)
                self.assertEqual(system.vr4300_cycles([first, dependent]), 2 * occupancy + 1)
                self.assertEqual(system.vr4300_cycles([first, integer, dependent]), 2 * occupancy + 1)
                self.assertEqual(system.vr4300_cycles([first, integer, first]), 2 * occupancy + 1)
        shortcut = op("fmul_pow2", reads=("f2", "f4"), writes=("f0",))
        self.assertEqual(system.vr4300_cycles([shortcut, shortcut]), 4)

    def test_ordered_slices_avoid_shared_memory_clients(self):
        trace = SimpleNamespace(
            now=4, display="16", waits=[(0, 4, "load")],
            rsp=[(0.75, 1.5, 0)], bus=[(1.5, 2, 0, 0)], rdp_spans=[(2, 2.5)],
        )
        parts = [system.CpuSlice("geometry", 93750), system.CpuSlice("writeback", 46875, 1000)]
        plan = system.cpu_render_plan(trace, parts, reserve_ms=0.25)
        self.assertEqual(plan[0], ("geometry", 0, 1, "load"))
        self.assertEqual(plan[1][:2], ("writeback", 2.5))
        self.assertLess(plan[1][2], 3.75)
        self.assertEqual(system.cpu_render_plan(trace, parts, deadline_ms=3), plan[:1])

    def test_rsp_issue_delta_preserves_dma_intensity(self):
        densities = []
        slowed = system.System.slowed

        def record(machine, duration, at):
            densities.append(machine.density)
            return slowed(machine, duration, at)

        with patch.object(system.System, "slowed", record):
            baseline = system.token()
            baseline_densities, densities = densities, []
            changed = system.token(rsp_cycle_delta=lambda kind, blocks: 62500 if kind == system.speed.PAIR else 0)
        kind = system.speed.PAIR
        pair_time = lambda run: sum(b - a for a, b, k in run.rsp if k == kind)
        self.assertTrue(any(baseline_densities))
        self.assertCountEqual(densities, baseline_densities)
        self.assertEqual(changed.n, baseline.n)
        self.assertAlmostEqual(pair_time(changed) - pair_time(baseline), changed.n[kind])


if __name__ == "__main__": unittest.main()
