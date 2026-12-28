"""Composition tests for graph, placement and full warm decode."""
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from .cart_regions import SPLIT, USB, inspect as inspect_cart
from .cart_schedule import CART, RAM, RESOURCES, refills
from .projection_tick import Stage, lower
from .public_replay import recover
from .public_tick import compare, describe, deserialize, issue_program, plans, serialize, slot_plan
from .resource_dag import schedule_tasks


class PublicCLITest(unittest.TestCase):
    def test_replay_keeps_each_state_width(self):
        from . import public_replay
        rows = [dict(context=384, head_bits=8, mode="concurrent", state_bits=b) for b in (16, 32)]
        for flags, expected in (([], rows), (["--state-bits", "16"], rows[:1])):
            with patch.object(sys, "argv", ["replay", "fixture", *flags]), \
                    patch.object(Path, "read_text", return_value=json.dumps(rows)), \
                    patch.object(public_replay, "check", side_effect=lambda row, *_: row), \
                    patch("builtins.print") as emit:
                public_replay.main()
                emit.assert_called_once_with(json.dumps(expected))

    def cli(self, *args, data="", error=None):
        proc = subprocess.run([sys.executable, "-B", "-m", "codesign.event_sim.public_tick", *args],
                              cwd=Path(__file__).resolve().parents[2], input=data,
                              capture_output=True, text=True)
        if error:
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertIn(error, proc.stderr)
            self.assertFalse(proc.stdout)
        else:
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return json.loads(proc.stdout)

    def test_options_are_never_silently_ignored(self):
        self.cli("--slots", "1", "2", "3", "--slot-kib", "128", "--ring-kib", "256",
                 "--sd-mb-s", "12", "--cart-kib", "57344", error="--early-sd to apply")
        self.cli("--sd-no-overlap", error="--early-sd to apply --sd-no-overlap")
        self.cli("--prepare", "--early-sd", error="placement rows only")
        self.cli("--prepared", "--models", "smol", error="already select graphs")
        self.cli("--extract", "--include-traces", error="before --extract")
        self.cli("--extract", error="--extract requires --trace-dir")
        self.cli("--extract", "--trace-dir", ".", data="[{}]", error="no trace to export")
        self.cli("--early-sd", "--slots", "0", error="--slots must be in")
        self.cli("--early-sd", "--sd-job-kib", "129", error="--sd-job-kib must be in")
        self.cli("--prepare", "--all-slots", error="requires scheduling")
        self.cli("--early-sd", "--slots", "3", "--all-slots", error="cannot be combined")

    def test_slots_follow_live_resources(self):
        page = 128 << 10
        uploads = {str(i): dict(size=page, weight="w", address_ready=None) for i in range(80)}
        params = dict(fixed=0, lookup=0, stream_head=True, bank=page,
                      cart_limit=SPLIT, job_bytes=page, requested=None)
        menu = slot_plan(uploads, **params)
        self.assertEqual(menu["counts"][-1], 63)
        self.assertEqual(menu["counts"][:3], [1, 2, 3])
        self.assertLessEqual(len(menu["counts"]), 5)
        self.assertFalse(menu["exhaustive"])
        params.update(job_bytes=page//4)
        self.assertEqual(slot_plan(uploads, **params)["counts"][-1], 15)
        params.update(fixed=USB-6*page, lookup=page)
        self.assertEqual(slot_plan(uploads, **params)["counts"][-1], 5)
        params.update(requested=[2, 4, 6])
        named = slot_plan(uploads, **params)
        self.assertEqual(named["counts"], [2, 4])
        self.assertEqual(named["rejected"], {6: ["below_usb"]})

    @staticmethod
    def fixture(*, fixed=(256 << 10) + 4, layers=9, delay=0):
        """Synthetic 512-square projections. No ONNX or model file."""
        import networkx as nx
        graph = nx.DiGraph(format="onnx", revision="fixture", context=128, head_bits=4,
                           outputs={"logits": (f"p{layers - 1}", 0)})
        graph.add_node("lookup", op="Gather", domain="")
        prev = "lookup"
        for i in range(layers):
            node, weight = f"p{i}", f"w{i}"
            graph.add_node(weight, op="Initializer", shape=[512, 512],
                           tensor=weight if i < layers - 1 else "vocab")
            graph.add_node(node, op="Gemm", attrs={"transB": 1}, domain="")
            graph.add_edge(prev, node, shape=[1, 512], slot=0)
            graph.add_edge(weight, node, slot=1)
            prev = node
        memory = dict(rdram_bytes=512 << 10, cart_fixed_bytes=fixed, lookup_pi_bytes=512)
        calls = [Stage("read", "pi", 1)]
        if delay:
            calls.append(Stage("transform", "rsp", delay))
        return next(serialize([("fixture", graph, {"lookup": calls}, memory)]))

    @unittest.skipUnless(find_spec("networkx"), "prepared graph needs NetworkX")
    def test_infeasible_geometries_are_reported_alongside_valid_ones(self):
        rows = self.cli("--prepared", "--early-sd", "--slots", "2",
                        "--slot-kib", "32", "128", "512",
                        "--cart-kib", "300", "1024", data=self.fixture())
        self.assertEqual({p["sd_bank_bytes"] for p in rows}, {128 << 10})
        rejected = rows[0]["slot_plan"]["omitted_geometries"]
        self.assertEqual({r["bank"] >> 10 for r in rejected if r["cart"] == 1024 << 10},
                         {32, 512})
        self.assertTrue(any(r["cart"] == 300 << 10 for r in rejected))

    @unittest.skipUnless(find_spec("networkx"), "prepared graph needs NetworkX")
    def test_prepared_placement_and_named_controls(self):
        data = self.fixture()
        early = ("--prepared", "--early-sd", "--cart-kib", "1024", "--slot-kib", "128")
        rows = self.cli(*early, data=data)
        self.assertEqual([r["slots"] for r in rows if not r["streamed_head"]], [1, 2, 3, 4])
        self.assertEqual([r["slots"] for r in rows if r["streamed_head"]], [1, 2, 3, 4, 5])
        for row in rows:
            self.assertTrue(row["slot_plan"]["placed"])
            self.assertEqual(len(row["slot_plan"]["stage_bases"]), row["slots"])
            self.assertLessEqual(row["peak_cart_slots"], row["slots"])
            self.assertEqual(row["slot_plan"]["alignment_bytes"], 4)
            self.assertEqual(row["slot_plan"]["placement_bytes"], row["cart_bytes"] + 4)
            self.assertLessEqual(row["slot_plan"]["placement_bytes"], 1024 << 10)
            self.assertEqual(row["reserved_staging_bytes"], row["slots"] * (128 << 10))
        named = self.cli(*early, "--slots", "2", "4", "--ring-kib", "256", "--sd-release", "full",
                         "--sd-no-overlap", "--sd-command-us", "0", data=data)
        self.assertEqual([row["slots"] for row in named], [2, 4, 2, 4])
        for row in named:
            self.assertEqual(row["ring_bytes"], 256 << 10)
            self.assertFalse(row["policy"]["prefix"])
            self.assertFalse(row["policy"]["overlap"])
            self.assertEqual(row["policy"]["command_us"], 0)
            self.assertEqual(row["slot_plan"]["requested"], [2, 4])
        self.cli(*early, "--slots", "6", data=data, error="no feasible placement")
        resident, resident_split = self.cli("--prepared", "--early-sd", data=data)
        self.assertEqual((resident["slots"], resident_split["slots"]), (0, 0))
        self.cli("--prepared", "--early-sd", "--slots", "2", data=data, error="resident placements")
        ordinary = self.cli("--prepared", data=data)
        self.assertEqual({r["mode"] for r in ordinary}, {"isolated_serial", "concurrent"})
        self.assertTrue(all("slot_plan" not in r for r in ordinary))
        self.cli("--prepared", "--all-slots", data=data, error="resident placements")

    @unittest.skipUnless(find_spec("networkx"), "prepared graph needs NetworkX")
    def test_normal_entry_prices_neighbors_and_replays_either_winner(self):
        data = self.fixture(fixed=CART - (1024 << 10) + 4)
        rows = self.cli("--prepared", data=data)
        full = self.cli("--prepared", "--all-slots", data=data)
        with self.assertRaisesRegex(ValueError, "cart maps require"):
            inspect_cart(rows)
        self.assertEqual([r["mode"] for r in rows], ["isolated_serial", "concurrent"])
        for row, exhaustive in zip(rows, full):
            self.assertEqual(row["capacity_model"], "aggregate_only")
            self.assertEqual({p["slots"] for p in row["placements"]}, {1, 2, 3})
            self.assertFalse(row["slot_search"]["exhaustive"])
            self.assertTrue(exhaustive["slot_search"]["exhaustive"])
            self.assertEqual({p["slots"] for p in exhaustive["placements"]}, set(range(1, 8)))
            self.assertLessEqual(exhaustive["ms"], row["ms"])
            control = row["slot_search"]["control"]
            self.assertEqual((row["slots"], control["slots"]), (1, 2))
            self.assertEqual(control["placements"], [p for p in row["placements"] if p["slots"] == 2])
            self.assertGreater(row["slot_search"]["savings"]["ms"], 0)
            self.assertEqual(control["ms"], min(p["ms"] for p in row["placements"] if p["slots"] == 2))
            self.assertEqual(control["sd_bytes"] - row["sd_bytes"], 81920)
            with patch("codesign.event_sim.public_replay.describe", return_value=next(deserialize([data]))[1:]):
                old = {k: v for k, v in control.items()
                       if k not in ("slots", "reserved_staging_bytes", "cart_limit_bytes")}
                for point in (row, control, old):
                    tasks, _ = recover(point)
                    self.assertEqual(len(tasks), point["tasks"])
                with self.assertRaisesRegex(ValueError, "slot count"):
                    recover(dict(row, slots=2))

    @unittest.skipUnless(find_spec("networkx"), "prepared graph needs NetworkX")
    def test_normal_entry_keeps_control_when_both_neighbors_lose(self):
        data = self.fixture(fixed=CART - (1250 << 10) + 4, layers=14, delay=50000)
        rows = self.cli("--prepared", data=data)
        active = next(row for row in rows if row["mode"] == "concurrent")
        self.assertEqual(active["slots"], 2)
        self.assertEqual(active["ms"], active["slot_search"]["control"]["ms"])
        for count in (1, 3):
            other = min(p["ms"] for p in active["placements"] if p["slots"] == count)
            self.assertGreater(other, active["ms"])

    @unittest.skipUnless(find_spec("networkx"), "prepared graph needs NetworkX")
    def test_elapsed_ties_surface_resource_changes(self):
        data = self.fixture(fixed=CART - (1024 << 10) + 4, delay=90000)
        for row in self.cli("--prepared", data=data):
            savings = row["slot_search"]["savings"]
            self.assertEqual(savings["ms"], 0)
            self.assertEqual(savings["reserved_staging_bytes"], 128 << 10)
            self.assertEqual(savings["sd_bytes"], 81920)
            self.assertGreater(savings["cart_bytes"], 0)
            self.assertTrue(any(p.get("equal_time_savings", {}).get("sd_bytes", 0) > 0
                                for p in row["placements"]))
        options = self.cli("--prepared", "--early-sd", "--sd-mb-s", "45", "--slot-kib", "128",
                           "--cart-kib", "1280", data=self.fixture())
        self.assertEqual(options[0]["equal_time_savings"]["sd_bytes"], 81920)

    @unittest.skipUnless(find_spec("networkx"), "prepared graph needs NetworkX")
    def test_all_slots_finds_an_interior_winner(self):
        data = self.fixture(layers=28, delay=39000)
        args = ("--prepared", "--early-sd", "--cart-kib", "1880", "--ring-kib", "128",
                "--slot-kib", "128", "--sd-mb-s", "24")
        sampled = self.cli(*args, data=data)
        full = self.cli(*args, "--all-slots", data=data)
        self.assertEqual([p["slots"] for p in full if not p["streamed_head"]], list(range(1, 12)))
        self.assertEqual([p["slots"] for p in full if p["streamed_head"]], list(range(1, 13)))
        self.assertTrue(all(p["slot_plan"]["exhaustive"] and p["slot_plan"]["placed"] for p in full))
        self.assertNotIn(4, {p["slots"] for p in sampled})
        best = min(full, key=lambda p: p["ms"])
        self.assertEqual(best["slots"], 4)
        self.assertLess(best["ms"], min(p["ms"] for p in sampled))


@unittest.skipUnless(find_spec("onnx") and find_spec("networkx"), "install ONNX and NetworkX")
class PublicScheduleTest(unittest.TestCase):
    def test_graph_coverage_and_abi_extensions(self):
        for model, count, rows, cols in (("smol", 211, 49152, 576), ("klm", 285, 4224, 512),
                                         ("haidass", 126, 36864, 512), ("boris", 126, 32768, 512)):
            g, calls, mem = describe(model, 128, 8)
            if model in ("smol", "klm"):
                with self.assertRaisesRegex(ValueError, "unsupported W8"):
                    lower(g, stages=calls, w8_weights=["vocab"])
            layout, (_, _, _, info) = next(plans(g, calls, mem))
            self.assertEqual(layout["projections"], count)
            self.assertEqual(info["traffic"]["w8_bytes"], rows * (cols + 4))
            self.assertFalse(info["unpriced_operator_cuts"])
            if model in ("haidass", "boris"):
                self.assertEqual(mem["kv_bytes"], 31 * 128 * 2 * 8 * 66)
                self.assertEqual(sum(n["op"] == "HeadGate" for _, n in g.nodes(data=True)),
                                 31 if model == "haidass" else 0)

    def test_used_sd_bank_waits_for_last_pi_and_gather_waits_for_random_read(self):
        data = describe("smol", 128, 8)
        config = list(plans(*data, rings=(256,), banks=(256,)))
        self.assertEqual(len(config), 2)
        layout, (base, placement, dma, _) = config[1]
        self.assertTrue(layout["streamed_head"])
        self.assertEqual(layout["gather_bursts"], 2)
        self.assertLessEqual(layout["cart_bytes"], CART)
        self.assertEqual(layout["sd_bytes"], layout["sd_weight_bytes"] + layout["gather_sd_bytes"])
        self.assertEqual(layout["sd_bytes"] % 512, 0)
        self.assertGreater(layout["sd_refills"], 2)
        tasks = list(issue_program(data[0], base, layout, placement, "isolated_serial"))
        spans = {t.name: t for t in schedule_tasks(tasks, RESOURCES).spans}
        self.assertIn("embedding.sd", next(t.dependencies for t in spans.values() if t.name.endswith(".read")))
        last = {}
        for key, tr in dma.items():
            if "sd_bank" in tr:
                start, read = spans[tr["refill"]], spans[key]
                self.assertGreaterEqual(read.start, start.end)
                self.assertLessEqual(tr["sd_bank_offset"] + tr["size"], layout["sd_bank_bytes"])
                if tr["sd_bank_offset"] == 0:
                    self.assertGreaterEqual(start.start, last.get(tr["sd_bank"], 0))
                last[tr["sd_bank"]] = read.end
        self.assertTrue(all("cart" in t.resources for t in tasks if {"pi","sd"}.intersection(t.resources)))

    def test_swaps_and_sampling(self):
        for model in ("klm", "haidass"):
            g, stages, mem = describe(model, 512, 8)
            row, (base, placement, _, _) = next(plans(g, stages, mem))
            self.assertGreater(row["local_only_bytes"], RAM)
            self.assertLessEqual(row["rdram_bytes"], RAM)
            self.assertEqual(row["rdram_bytes"] + row["spill_cart_bytes"],
                             row["local_only_bytes"] + row["spill_scratch_bytes"])
            self.assertEqual(row["spill_pi_write_bytes"] * (1 if model == "klm" else 512),
                             row["spill_cart_bytes"])
            plan = schedule_tasks(list(issue_program(g, base, row, placement, "concurrent")), RESOURCES)
            reads = [s for s in plan.spans if s.name.endswith(".spill_read")]
            writes = [s for s in plan.spans if s.name.endswith(".spill_write")]
            self.assertEqual(len(reads), row["spill_layers"])
            self.assertEqual(len(writes), len(reads))
            self.assertTrue(all(a.end <= b.start for a, b in zip(writes, reads[1:])))
            self.assertEqual(plan.span("sample").end, plan.makespan_ticks)
            self.assertGreaterEqual(plan.span("sample").start, plan.span(g.graph["outputs"]["logits"][0] + ".projected").end)

    def test_fp16_alternative_and_portable_inputs(self):
        args = ("klm", *describe("klm", 512, 8, 16))
        remote, = deserialize(serialize([args]))
        row, = compare(*remote, modes=["concurrent"])
        self.assertEqual(row["rdram_bytes"], RAM - 89448)
        self.assertEqual(row["spill_layers"], 0)
        self.assertEqual(row["sd_bytes"], 0)
        self.assertLessEqual(row["lower_bound_ms"], row["ms"])
        self.assertEqual(row, next(compare(*args, modes=["concurrent"])))
        tasks, _ = recover(row)
        self.assertEqual(len(tasks), row["tasks"])
        with self.assertRaisesRegex(ValueError, "replayed duration"):
            recover(dict(row, ms=0))

    def test_unpriced_and_unknown_addresses_rejected(self):
        g, stages, mem = describe("boris", 128, 4)
        stages.pop(next(iter(stages)))
        with self.assertRaisesRegex(ValueError, "missing service costs"):
            next(plans(g, stages, mem))
        with self.assertRaisesRegex(ValueError, "route-dependent"):
            refills({"a": {"weight": "w", "address_ready": "router"}}, CART + 1, 131072)
