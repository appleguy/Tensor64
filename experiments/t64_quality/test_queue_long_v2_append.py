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
WAVE5 = Path(__file__).with_name("queue_long_v2_append_wave5_sft.json")
WAVE6 = Path(__file__).with_name("queue_long_v2_append_wave6_factual_eval.json")


class FactualEvalRows(unittest.TestCase):
    def test_factual_entries_validate_expand_and_replay(self):
        taken = {"L10_g11", "L10_g11_eval"}
        q.validate_append_entry({"id": "L10_g11_factual", "factual_eval": {"of": "L10_g11"}}, taken)
        with self.assertRaises(ValueError):
            q.validate_append_entry({"id": "x_factual", "factual_eval": {"of": "nope"}}, taken)
        with self.assertRaises(ValueError):
            q.validate_append_entry({"id": "x_factual", "factual_eval": {"of": "L10_g11"}, "arch": {}}, taken)
        out = q.with_factual_evals([{"id": "Z1", "arch": {}}, {"id": "Z2", "blocked": "blocked_x", "arch": {}},
                                    {"id": "Z3", "sft": {"base": "Z1"}}])
        self.assertEqual([e["id"] for e in out], ["Z1", "Z1_factual", "Z2", "Z3", "Z3_factual"])
        st = {"jobs": [{"id": "A", "kind": "train"}], "appended": {}}
        q.append_rows(st, out[1])
        self.assertEqual(st["jobs"][-1]["dependencies"], ["Z1"])
        self.assertEqual(st["jobs"][-1]["kind"], "eval")

    def test_wave6_file(self):
        jobs = json.loads(WAVE6.read_text())
        self.assertTrue(all(j["id"] == j["factual_eval"]["of"] + "_factual" for j in jobs))


class AppendJobs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = (q.Q, q.APPENDED, q.PRIORITY, q.SKIP)
        q.Q = Path(self.tmp.name)
        q.APPENDED = q.Q / "appended_jobs.json"
        q.PRIORITY = q.Q / "priority.json"
        q.SKIP = q.Q / "skip.json"
        self.state_path = q.Q / "state.json"
        q.atomic_write(self.state_path, q.initial_state())
        q.EXTRA_ARCH.clear(); q.EXTRA_QAT_BITS.clear(); q.DEPTH_EVAL.clear(); q.SFT_JOBS.clear(); q.VARIANT_EVAL.clear(); q.FACTUAL_EVAL.clear(); q.EXTRA_KEEP_CKPTS.clear(); q.EXTRA_TRAIN.clear()

    def tearDown(self):
        q.Q, q.APPENDED, q.PRIORITY, q.SKIP = self.old
        q.EXTRA_ARCH.clear(); q.EXTRA_QAT_BITS.clear(); q.DEPTH_EVAL.clear(); q.SFT_JOBS.clear(); q.VARIANT_EVAL.clear(); q.FACTUAL_EVAL.clear(); q.EXTRA_KEEP_CKPTS.clear(); q.EXTRA_TRAIN.clear()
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

    def test_skip_sidecar_marks_queued_and_dependents(self):
        before = self.state_path.read_text()
        q.set_skip('["L10_g11"]')
        self.assertEqual(self.state_path.read_text(), before)  # sidecar only
        st = json.loads(before)
        ids = [r["id"] for r in st["jobs"]]
        self.assertIn("L10_g11", ids)
        ev = [r for r in st["jobs"] if r["kind"] == "eval" and "L10_g11" in r["dependencies"]]
        st["jobs"][ids.index("L20_g3")]["state"] = "running"
        q.set_skip('["L20_g3"]')  # running: untouched
        self.assertEqual(q.read_skip(), ["L10_g11", "L20_g3"])
        self.assertTrue(q.apply_skips(st))
        by = {r["id"]: r for r in st["jobs"]}
        self.assertEqual(by["L10_g11"]["state"], "skipped")
        self.assertIn("skip.json", by["L10_g11"]["skip_reason"])
        self.assertEqual(by["L20_g3"]["state"], "running")
        for e in ev:
            self.assertEqual(by[e["id"]]["state"], "skipped")
        self.assertNotIn(q.pick_next(st, self.state_path) or {"id": None}, [by["L10_g11"]])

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

    def test_wave7_engram_x4_fullhead(self):
        wave7 = Path(__file__).parent / "queue_long_v2_append_wave7_engram_x4_fullhead.json"
        q.append_jobs(wave7, with_factual=True)
        st = q.inspect_state(self.state_path); q.merge_appended(st); q.atomic_write(self.state_path, st)
        st = q.inspect_state(self.state_path)
        ids = [r["id"] for r in st["jobs"]]
        for j in ("L160_resident_core_engram_x4", "L150_resident_core_engram_fullhead"):
            self.assertTrue({j, j + "_eval", j + "_factual"} <= set(ids))
        c160 = q.command(next(r for r in st["jobs"] if r["id"] == "L160_resident_core_engram_x4"))
        a160 = json.loads(c160[c160.index("--arch") + 1])
        self.assertEqual(a160["engram_v2"]["rows"], [393216, 655360])
        self.assertEqual(c160[c160.index("--keep-ckpts") + 1], "2")
        c150 = q.command(next(r for r in st["jobs"] if r["id"] == "L150_resident_core_engram_fullhead"))
        a150 = json.loads(c150[c150.index("--arch") + 1])
        self.assertNotIn("head_rank", a150)
        self.assertEqual(c150[c150.index("--keep-ckpts") + 1], "4")
        with self.assertRaises(ValueError):
            q.validate_append_entry({"id": "Zk", "arch": {}, "keep_ckpts": 9}, set())

    def test_wave8_L200_5b_overrides_and_checkpoint_step_evals(self):
        wave8 = Path(__file__).parent / "queue_long_v2_append_wave8_L200_lead_5b.json"
        q.append_jobs(wave8)
        st = q.inspect_state(self.state_path); q.merge_appended(st); q.atomic_write(self.state_path, st)
        st = q.inspect_state(self.state_path)
        ids = [r["id"] for r in st["jobs"]]
        self.assertEqual(len([i for i in ids if i.startswith("L200_lead_5b")]), 7)
        c = q.command(next(r for r in st["jobs"] if r["id"] == "L200_lead_5b"))
        g = lambda f: c[c.index(f) + 1]
        self.assertEqual((g("--steps"), g("--warmup"), g("--qat-start-frac"), g("--ckpt-every"), g("--val-every"),
                          g("--keep-ckpts"), g("--max-exposure"), g("--lr")),
                         ("38150", "1000", "0.85", "7630", "1000", "4", "5.0", "1e-3"))
        self.assertEqual(38150 * 131072, 5000396800)
        # defaults for other jobs are unchanged
        c0 = q.command(next(r for r in st["jobs"] if r["id"] == "L40_unique12"))
        self.assertEqual((c0[c0.index("--steps") + 1], c0[c0.index("--max-exposure") + 1], c0[c0.index("--warmup") + 1]), ("7630", "3.0", "300"))
        # checkpoint_step evals score ckpt_step_N.pt; final eval scores final.pt
        run = q.RUNS / ("longq_L200_lead_5b_" + q.DATE)
        self.assertEqual(q.eval_ckpt("L200_lead_5b_factual_s15260"), run / "ckpt_step_15260.pt")
        self.assertEqual(q.eval_ckpt("L200_lead_5b_factual"), run / "final.pt")
        self.assertNotEqual(q.eval_dir("L200_lead_5b_factual_s7630"), q.eval_dir("L200_lead_5b_factual"))
        for bad in ({"of": "L10_g11", "checkpoint_step": 0}, {"of": "L10_g11", "checkpoint_step": "7"}, {"of": "L10_g11", "x": 1}):
            with self.assertRaises(ValueError):
                q.validate_append_entry({"id": "bad", "factual_eval": bad}, {"L10_g11"})
        for bad in ({"steps": 0}, {"bogus": 1}, {"warmup": 1.5}):
            with self.assertRaises(ValueError):
                q.validate_append_entry({"id": "bad2", "arch": {}, "train": bad}, set())

    def test_wsd_train_override_validation_and_command(self):
        entry = {"id": "L_WSD", "arch": {}, "train": {
            "lr_schedule": "wsd", "wsd_cooldown_frac": 0.12,
            "fact_exposure_mult": 3.0, "mix": "general=0.78,simplewiki=0.06,facts=0.16"}}
        spec = Path(self.tmp.name) / "wsd.json"
        spec.write_text(json.dumps({"jobs": [entry]}))
        q.append_jobs(spec)
        st = q.inspect_state(self.state_path); q.merge_appended(st); q.atomic_write(self.state_path, st)
        st = q.inspect_state(self.state_path); q.register_appended(st)
        c = q.command(next(r for r in st["jobs"] if r["id"] == "L_WSD"))
        self.assertEqual((c[c.index("--lr-schedule") + 1], c[c.index("--wsd-cooldown-frac") + 1]), ("wsd", "0.12"))
        self.assertEqual(c[c.index("--fact-exposure-mult") + 1], "3.0")
        default = q.command(next(r for r in st["jobs"] if r["id"] == "L10_g11"))
        self.assertNotIn("--lr-schedule", default)
        self.assertNotIn("--wsd-cooldown-frac", default)
        for bad in (
                {"lr_schedule": "linear"},
                {"lr_schedule": "wsd", "wsd_cooldown_frac": 1.1},
                {"wsd_cooldown_frac": 0.1},
                {"fact_exposure_mult": 3.0},
                {"fact_exposure_mult": float("nan"), "mix": "general=0.84,facts=0.16"}):
            with self.assertRaises(ValueError):
                q.validate_append_entry({"id": "bad_wsd", "arch": {}, "train": bad}, set())

    def test_general_view_and_extra_checkpoint_train_keys(self):
        train = {
            "steps": 76294,
            "general_root": r"E:\Tensor64\corpus-cache\g1\g1_root_20261018",
            "general_view_train": r"E:\Tensor64\corpus-cache\g1\g1_view_capped_20261018\train\train_general.view_doc_ordinals.npy",
            "general_view_val": r"E:\Tensor64\corpus-cache\g1\g1_view_capped_20261018\val\val_general.view_doc_ordinals.npy",
            "extra_ckpt_steps": [20600, 68665],
        }
        entry = {"id": "L256_test", "arch": {}, "keep_ckpts": 0, "train": train}
        q.validate_append_entry(entry, set())
        q.EXTRA_ARCH[entry["id"]] = entry["arch"]
        q.EXTRA_TRAIN[entry["id"]] = train
        q.EXTRA_KEEP_CKPTS[entry["id"]] = 0
        cmd = q.command({"kind": "train", "run": entry["id"]})
        get = lambda flag: cmd[cmd.index(flag) + 1]
        self.assertEqual(get("--steps"), "76294")
        self.assertEqual(get("--keep-ckpts"), "0")
        self.assertEqual(get("--general-root"), train["general_root"])
        self.assertEqual(get("--general-view-train"), train["general_view_train"])
        self.assertEqual(get("--general-view-val"), train["general_view_val"])
        self.assertEqual(get("--extra-ckpt-steps"), "20600,68665")
        self.assertEqual(get("--locked-eval-arm"), "refined")
        for bad in (
                {"general_root": train["general_root"]},
                {"steps": 76294, "extra_ckpt_steps": [76294]},
                {"steps": 100, "extra_ckpt_steps": [1, 1]},
                {"steps": 100, "extra_ckpt_steps": [True]},
        ):
            with self.assertRaises(ValueError):
                q.validate_append_entry({"id": "L256_bad", "arch": {}, "train": bad}, set())
        with self.assertRaises(ValueError):
            q.validate_append_entry({"id": "L256_keep_all", "arch": {}, "keep_ckpts": -1}, set())
        self.assertEqual(q.EXTRA_KEEP_CKPTS[entry["id"]], 0)

    def test_wave9_L210_knowledge_mix_and_extra_root(self):
        q.append_jobs(Path(__file__).parent / "queue_long_v2_append_wave9_L210_knowledge.json")
        st = q.inspect_state(self.state_path); q.merge_appended(st); q.atomic_write(self.state_path, st)
        st = q.inspect_state(self.state_path)
        c = q.command(next(r for r in st["jobs"] if r["id"] == "L210_lead_5b_knowledge"))
        g = lambda f: c[c.index(f) + 1]
        self.assertEqual(g("--mix"), "general=0.62,reasoning=0.08,simplewiki=0.18,facts=0.12")
        self.assertEqual(g("--extra-corpus-root"), r"T:\z-scratch\t64q1\corpora\knowledge_v1\compiled")
        self.assertEqual((g("--family-max-exposure"), g("--steps"), g("--max-exposure")), ("simplewiki=16,facts=4.5", "38150", "5.0"))
        self.assertEqual(len([r for r in st["jobs"] if r["id"].startswith("L210_lead_5b_knowledge")]), 7)
        c0 = q.command(next(r for r in st["jobs"] if r["id"] == "L40_unique12"))  # default jobs unchanged
        self.assertNotIn("--extra-corpus-root", c0)
        self.assertEqual(c0[c0.index("--mix") + 1], "general=0.92,reasoning=0.08")
        for bad in ({"mix": ""}, {"extra_corpus_roots": []}, {"extra_corpus_roots": [1]}):
            with self.assertRaises(ValueError):
                q.validate_append_entry({"id": "bad3", "arch": {}, "train": bad}, set())

    def test_wave10_L210b_rebalanced_mix(self):
        q.append_jobs(Path(__file__).parent / "queue_long_v2_append_wave10_L210b_knowledge.json")
        st = q.inspect_state(self.state_path); q.merge_appended(st); q.atomic_write(self.state_path, st)
        st = q.inspect_state(self.state_path)
        c = q.command(next(r for r in st["jobs"] if r["id"] == "L210b_lead_5b_knowledge"))
        g = lambda f: c[c.index(f) + 1]
        self.assertEqual(g("--mix"), "general=0.70,reasoning=0.08,simplewiki=0.06,facts=0.16")
        self.assertEqual((g("--family-max-exposure"), g("--max-exposure")), ("simplewiki=6,facts=6.5", "5.0"))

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


class SftWave(unittest.TestCase):
    def setUp(self):
        import re
        AppendJobs.setUp(self)
        for w in [w for w in sorted(Path(__file__).parent.glob("queue_long_v2_append_wave*.json")) if re.match(r"^queue_long_v2_append_wave[234](_.*)?\.json$", w.name)]:
            q.append_jobs(w)

    def tearDown(self):
        AppendJobs.tearDown(self)

    def test_sft_and_variant_rows_command_and_priority(self):
        self.assertEqual(q.append_jobs(WAVE5)["appended"], ["L90b_sft_v5_on_L10", "L90b_sft_v5_on_L10_eval_sampled"])
        with self.assertRaises(ValueError):
            q.append_jobs(WAVE5)
        st = q.inspect_state(self.state_path); q.merge_appended(st); q.atomic_write(self.state_path, st)
        st = q.inspect_state(self.state_path)
        rows = {r["id"]: r for r in st["jobs"]}
        self.assertEqual(rows["L90b_sft_v5_on_L10_eval"]["dependencies"], ["L90b_sft_v5_on_L10"])
        self.assertEqual(rows["L90b_sft_v5_on_L10_eval_sampled"]["dependencies"], ["L90b_sft_v5_on_L10"])
        self.assertEqual(rows["L90b_sft_v5_on_L10_eval_sampled"]["kind"], "eval")
        self.assertIn(q.SFT_JOBS["L90b_sft_v5_on_L10"]["base"], rows)
        # ranks: train, standard eval, sampled eval stay together right after the training job
        prio = ["L90b_sft_v5_on_L10", "L80_resident_core_head128"]
        order = [r["id"] for r in q.effective_order(st, prio)]
        self.assertEqual(order[:3], ["L90b_sft_v5_on_L10", "L90b_sft_v5_on_L10_eval", "L90b_sft_v5_on_L10_eval_sampled"])
        self.assertEqual(order[3], "L80_resident_core_head128")
        self.assertEqual(q.eval_dir("L90b_sft_v5_on_L10_eval_sampled").name, "longq_L90b_sft_v5_on_L10_48x128_sampled_20261013")
        self.assertNotEqual(q.eval_dir("L90b_sft_v5_on_L10_eval"), q.eval_dir("L90b_sft_v5_on_L10_eval_sampled"))

    def test_sft_command_pins_base_sha_from_receipt(self):
        import hashlib, tempfile
        q.append_jobs(WAVE5)
        st = q.inspect_state(self.state_path); q.merge_appended(st); q.register_appended(st)
        with tempfile.TemporaryDirectory() as t:
            old = q.RUNS
            q.RUNS = Path(t)
            try:
                bd = q.run_dir("L10_g11"); bd.mkdir(parents=True)
                (bd / "final.pt").write_bytes(b"ckpt")
                good = hashlib.sha256(b"ckpt").hexdigest()
                (bd / "receipt.json").write_text(json.dumps({"checkpoint_sha256": "0" * 64}))
                with self.assertRaises(RuntimeError):
                    q.sft_command("L90b_sft_v5_on_L10")
                (bd / "receipt.json").write_text(json.dumps({"checkpoint_sha256": good}))
                cmd = q.sft_command("L90b_sft_v5_on_L10")
                joined = " ".join(cmd)
                for tok in ("train_sft_v5_from_base_v1.py", good, "--lr 3e-4", "--steps 2336", "--seq-len 256",
                            "--keep-ckpts 3", "--qat-bits 4", "data_sft_english_ef128_disjoint_v5"):
                    self.assertIn(tok, joined)
                row = {"id": "L90b_sft_v5_on_L10", "run": "L90b_sft_v5_on_L10", "kind": "train"}
                self.assertEqual(q.command(row), cmd)
                # eval commands need the trained checkpoint
                fd = q.run_dir("L90b_sft_v5_on_L10"); fd.mkdir(parents=True); (fd / "final.pt").write_bytes(b"sft")
                er = {"id": "L90b_sft_v5_on_L10_eval_sampled", "run": "L90b_sft_v5_on_L10_eval_sampled", "kind": "eval"}
                c = " ".join(q.command(er))
                self.assertIn("eval_english_facts_sampled_v1.py", c)
                self.assertIn("--top-p 0.9 --repetition-penalty 1.1", c)
                c2 = " ".join(q.command({"id": "L90b_sft_v5_on_L10_eval", "run": "L90b_sft_v5_on_L10", "kind": "eval"}))
                self.assertIn("eval_english_facts_checkpoint_v2.py", c2)
            finally:
                q.RUNS = old


if __name__ == "__main__":
    unittest.main()


class PauseSidecar(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.td = tempfile.TemporaryDirectory()
        self.old = q.PAUSE
        q.PAUSE = Path(self.td.name) / "pause.json"

    def tearDown(self):
        q.PAUSE = self.old
        self.td.cleanup()

    def test_pause_future_past_malformed(self):
        import datetime as dt
        self.assertIsNone(q.pause_status())
        fut = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)).isoformat()
        q.set_pause("GLM-eval", fut, "eval slot")
        self.assertTrue(q.pause_status().startswith("paused: GLM-eval until "))
        q.set_pause("GLM-eval", (dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=1)).isoformat())
        self.assertIsNone(q.pause_status())
        q.PAUSE.write_text("{not json")
        self.assertIsNone(q.pause_status())  # fails open
        q.set_pause("x", fut)
        self.assertEqual(q.clear_pause(), {"cleared": True})
        self.assertIsNone(q.pause_status())


class Wave23SpecsAndEvalDiagnostics(unittest.TestCase):
    def test_wave23_entries_validate_and_keep_requested_companions(self):
        root = Path(__file__).parent
        exposure = json.loads((root / "queue_long_v2_append_wave23_exposure.json").read_text())
        diag = json.loads((root / "queue_long_v2_append_wave23_diagnostics.json").read_text())
        base_ids = {row["id"] for row in q.initial_state()["jobs"]}
        taken = set(base_ids)
        for entry in exposure:
            q.validate_append_entry(entry, taken)
            taken.update((entry["id"], entry["id"] + "_eval"))
        parents = [e for e in exposure if "arch" in e]
        self.assertEqual([e["id"] for e in parents], ["L249a_fact_up3", "L249b_fact_token", "L249c_wsd10"])
        self.assertEqual(sum("factual_eval" in e for e in exposure), 3)
        self.assertEqual(sum("eval_variant" in e and e["eval_variant"]["decoding"] == "ifeval_lite" for e in exposure), 3)
        self.assertEqual(sum("eval_variant" in e and e["eval_variant"]["decoding"] == "sampled" for e in exposure), 3)
        self.assertEqual(parents[1]["blocked"], "blocked_no_free_vocab_id")
        self.assertEqual(parents[0]["train"]["fact_exposure_mult"], 3.0)
        self.assertEqual((parents[2]["train"]["lr_schedule"], parents[2]["train"]["wsd_cooldown_frac"]), ("wsd", 0.1))
        diag_taken = base_ids | {"L98b_s3_c96_207_on_L231"}
        for entry in diag:
            q.validate_append_entry(entry, diag_taken)
            diag_taken.update((entry["id"], entry["id"] + "_eval"))

    def test_ifeval_ext_fixture_validation(self):
        taken = {"L98b_s3_c96_207_on_L231"}
        ok = {"id": "X_ext", "eval_variant": {"of": "L98b_s3_c96_207_on_L231", "decoding": "ifeval_lite", "fixture": "ext"}}
        q.validate_append_entry(ok, set(taken))
        for ev in ({"of": "L98b_s3_c96_207_on_L231", "decoding": "sampled", "fixture": "ext"},
                   {"of": "L98b_s3_c96_207_on_L231", "decoding": "ifeval_lite", "fixture": "lite"}):
            with self.assertRaises(ValueError):
                q.validate_append_entry({"id": "X_bad", "eval_variant": ev}, set(taken))
        rows = [l for l in (Path(__file__).resolve().parent / q.IFEVAL_EXT_FIXTURE.name).read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(rows), q.IFEVAL_EXT_PROMPTS)

    def test_diagnostic_flags_route_to_unique_eval_outputs(self):
        import tempfile
        td = tempfile.TemporaryDirectory()
        base = Path(td.name)
        old = (q.RUNS, q.EVALS, q.PYTHON, q.TOKENIZER,
               dict(q.VARIANT_EVAL), dict(q.FACTUAL_EVAL))
        try:
            q.RUNS, q.EVALS = base / "runs", base / "evals"
            q.PYTHON, q.TOKENIZER = Path("python.exe"), base / "tokenizer.json"
            cp_dir = q.run_dir("L98b_s3_c96_207_on_L231")
            cp_dir.mkdir(parents=True)
            (cp_dir / "final.pt").write_bytes(b"cpu queue test checkpoint")
            q.FACTUAL_EVAL.update({
                "L250d1_factual": {"of": "L98b_s3_c96_207_on_L231", "engram_mute": True},
                "L250d2_factual": {"of": "L98b_s3_c96_207_on_L231", "head_fp16": True},
            })
            q.VARIANT_EVAL.update({
                "L250d1_ifeval": {"of": "L98b_s3_c96_207_on_L231", "decoding": "ifeval_lite", "engram_mute": True},
                "L250d2_ifeval": {"of": "L98b_s3_c96_207_on_L231", "decoding": "ifeval_lite", "head_fp16": True},
                "L250s_ifeval": {"of": "L98b_s3_c96_207_on_L231", "decoding": "ifeval_lite", "seed": 1997},
                "L250x_ifeval": {"of": "L98b_s3_c96_207_on_L231", "decoding": "ifeval_lite", "seed": 1997, "fixture": "ext"},
            })
            x1 = q.command({"id": "L250x_ifeval", "run": "L250x_ifeval", "kind": "eval"})
            self.assertEqual(x1[x1.index("--fixture") + 1], str(q.IFEVAL_EXT_FIXTURE))
            self.assertTrue(str(q.eval_dir("L250x_ifeval")).endswith("_ifeval_ext_v1_seed1997_" + q.DATE))
            self.assertNotIn("--fixture", q.command({"id": "L250s_ifeval", "run": "L250s_ifeval", "kind": "eval"}))
            s1 = q.command({"id": "L250s_ifeval", "run": "L250s_ifeval", "kind": "eval"})
            self.assertEqual(s1[s1.index("--seed") + 1], "1997")
            self.assertTrue(str(q.eval_dir("L250s_ifeval")).endswith("_ifeval_lite_v1_seed1997_" + q.DATE))
            d1 = q.command({"id": "L250d1_ifeval", "run": "L250d1_ifeval", "kind": "eval"})
            d2 = q.command({"id": "L250d2_ifeval", "run": "L250d2_ifeval", "kind": "eval"})
            f1 = q.command({"id": "L250d1_factual", "run": "L250d1_factual", "kind": "eval"})
            f2 = q.command({"id": "L250d2_factual", "run": "L250d2_factual", "kind": "eval"})
            self.assertEqual(d1[d1.index("--seed") + 1], "1996")
            self.assertIn("--engram-mute", d1); self.assertNotIn("--head-fp16", d1)
            self.assertIn("--head-fp16", d2); self.assertNotIn("--engram-mute", d2)
            self.assertIn("--engram-mute", f1); self.assertNotIn("--head-fp16", f1)
            self.assertIn("--head-fp16", f2); self.assertNotIn("--engram-mute", f2)
            self.assertNotEqual(q.eval_dir("L250d1_ifeval"), q.eval_dir("L250d2_ifeval"))
            self.assertNotEqual(q.eval_dir("L250d1_factual"), q.eval_dir("L250d2_factual"))
        finally:
            q.RUNS, q.EVALS, q.PYTHON, q.TOKENIZER = old[:4]
            q.VARIANT_EVAL.clear(); q.VARIANT_EVAL.update(old[4])
            q.FACTUAL_EVAL.clear(); q.FACTUAL_EVAL.update(old[5])
            td.cleanup()
