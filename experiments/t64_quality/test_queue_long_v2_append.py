"""Mac CPU test: --append-jobs sidecar never touches state.json; next tick merges; blocked placeholder is inert."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments.t64_quality import queue_english_facts_long_wrx80_v2 as q

WAVE2 = Path(__file__).with_name("queue_long_v2_append_wave2.json")


class AppendJobs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = (q.Q, q.APPENDED, q.PRIORITY)
        q.Q = Path(self.tmp.name)
        q.APPENDED = q.Q / "appended_jobs.json"
        q.PRIORITY = q.Q / "priority.json"
        self.state_path = q.Q / "state.json"
        q.atomic_write(self.state_path, q.initial_state())
        q.EXTRA_ARCH.clear(); q.EXTRA_QAT_BITS.clear(); q.DEPTH_EVAL.clear()

    def tearDown(self):
        q.Q, q.APPENDED, q.PRIORITY = self.old
        q.EXTRA_ARCH.clear(); q.EXTRA_QAT_BITS.clear(); q.DEPTH_EVAL.clear()
        self.tmp.cleanup()

    def test_append_does_not_touch_state_and_merges(self):
        before = self.state_path.read_bytes()
        r = q.append_jobs(WAVE2)
        self.assertEqual(r["appended"], ["L70_g3_head128", "L80_resident_core_head128", "L90_sft_v5_continuation"])
        self.assertEqual(self.state_path.read_bytes(), before)
        with self.assertRaises(ValueError):
            q.append_jobs(WAVE2)  # duplicate ids rejected
        st = q.inspect_state(self.state_path)
        self.assertTrue(q.merge_appended(st))
        self.assertFalse(q.merge_appended(st))
        q.atomic_write(self.state_path, st)
        st = q.inspect_state(self.state_path)
        rows = {r["id"]: r for r in st["jobs"]}
        self.assertEqual(rows["L70_g3_head128"]["dependencies"], ["L60_g3_int3_eval"])
        self.assertEqual(rows["L70_g3_head128_eval"]["dependencies"], ["L70_g3_head128"])
        self.assertEqual(rows["L80_resident_core_head128"]["dependencies"], ["L70_g3_head128_eval"])
        self.assertEqual(rows["L90_sft_v5_continuation"]["state"], "blocked_pending_principal")
        self.assertEqual(rows["L70_g3_head128"]["state"], "queued")
        base_ids = [i for i, _ in q.JOBS]
        self.assertEqual([r["id"] for r in st["jobs"]][:2 * len(base_ids)], [x for i in base_ids for x in (i, i + "_eval")])

    def test_priority_reorders_without_touching_state(self):
        q.append_jobs(WAVE2)
        st = q.inspect_state(self.state_path); q.merge_appended(st); q.atomic_write(self.state_path, st)
        st = q.inspect_state(self.state_path)
        st["jobs"][0]["state"] = "succeeded"; st["jobs"][1]["state"] = "succeeded"  # L10 + eval done
        q.atomic_write(self.state_path, st)
        before = self.state_path.read_bytes()
        self.assertEqual(q.pick_next(st, self.state_path)["id"], "L20_g3")  # no priority: chain order
        q.set_priority(json.dumps(["L80_resident_core_head128", "NOPE_unknown", "L20_g3", "L70_g3_head128"]))
        self.assertEqual(self.state_path.read_bytes(), before)
        self.assertEqual(q.pick_next(st, self.state_path)["id"], "L80_resident_core_head128")
        order = [r["id"] for r in q.effective_order(st, q.read_priority())]
        self.assertEqual(order[0:5], ["L80_resident_core_head128", "L80_resident_core_head128_eval", "L20_g3",
                                      "L20_g3_eval", "L70_g3_head128"])
        rest = [i for i in order[5:] if i.startswith("L") and not i.startswith(("L70", "L80"))]
        self.assertEqual(rest[2:5], ["L30_resident_core", "L30_resident_core_eval", "L35_resident_core_big_int3"])
        for r in st["jobs"]:
            if r["id"] == "L80_resident_core_head128":
                r["state"] = "succeeded"
        self.assertEqual(q.pick_next(st, self.state_path)["id"], "L80_resident_core_head128_eval")
        with self.assertRaises(ValueError):
            q.set_priority('["a","a"]')

    def test_command_has_head_rank_and_bits(self):
        q.append_jobs(WAVE2)
        st = q.inspect_state(self.state_path); q.merge_appended(st); q.atomic_write(self.state_path, st)
        st = q.inspect_state(self.state_path)
        row = next(r for r in st["jobs"] if r["id"] == "L80_resident_core_head128")
        cmd = q.command(row)
        arch = json.loads(cmd[cmd.index("--arch") + 1])
        self.assertEqual(arch["head_rank"], 128)
        self.assertTrue(arch["core_resident"])
        self.assertEqual(cmd[cmd.index("--qat-bits") + 1], "4")
        self.assertEqual(arch["shared_ffn_hidden"], 1024)
        l70 = json.loads(q.command(next(r for r in st["jobs"] if r["id"] == "L70_g3_head128"))[q.command(next(r for r in st["jobs"] if r["id"] == "L70_g3_head128")).index("--arch") + 1])
        self.assertEqual((l70["shared_ffn_hidden"], l70["loops"], l70["head_rank"]), (2304, 3, 128))

    def test_tampered_appended_rows_rejected(self):
        q.append_jobs(WAVE2)
        st = q.inspect_state(self.state_path); q.merge_appended(st)
        st["jobs"][-1]["dependencies"] = []
        q.atomic_write(self.state_path, st)
        with self.assertRaises(RuntimeError):
            q.inspect_state(self.state_path)

    def test_wave6_depth(self):
        for w in ("wave2", "wave3", "wave6_depth"):
            q.append_jobs(WAVE2.with_name(f"queue_long_v2_append_{w}.json" if w != "wave6_depth" else "wave6_depth.json"))
        st = q.inspect_state(self.state_path); q.merge_appended(st); q.atomic_write(self.state_path, st)
        st = q.inspect_state(self.state_path)
        rows = {r["id"]: r for r in st["jobs"]}
        self.assertEqual(rows["L100_depth6"]["dependencies"], ["L100_resident_core_deep8_head128"])
        self.assertEqual(rows["L100_depth6"]["kind"], "eval")
        self.assertEqual(rows["L80_depth2"]["dependencies"], ["L80_resident_core_head128"])
        self.assertEqual(rows["L140_depth8"]["dependencies"], ["L140_resident_core_randdepth_head128"])
        self.assertEqual(sum(r["id"].startswith(("L80_depth", "L100_depth", "L140_depth")) for r in st["jobs"]), 12)
        arch = q.arch_of("L140_resident_core_randdepth_head128")
        self.assertEqual((arch["loops"], arch["loops_train_range"], arch["head_rank"]), (8, [2, 8], 128))
        d = q.DEPTH_EVAL["L100_depth6"]
        self.assertEqual(d, {"of": "L100_resident_core_deep8_head128", "depth": 6})
        with self.assertRaises(ValueError):
            q.validate_append_entry({"id": "bad", "depth_eval": {"of": "x", "depth": 0}}, set())


if __name__ == "__main__":
    unittest.main()
