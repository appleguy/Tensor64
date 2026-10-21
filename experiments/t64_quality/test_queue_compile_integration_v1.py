"""CPU-only contract tests for opt-in compiled rows in the WRX80 queue."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments.t64_quality import queue_english_facts_long_wrx80_v2 as q


def legacy_train_command(jid: str, tr: dict) -> list[str]:
    """Pre-change command builder, retained here to prove default argv compatibility."""
    base = [str(q.PYTHON), "-u"]
    return [*base, str(q.REPO / "experiments/t64_quality/train_t64cs.py"),
            "--data-dir", str(q.DATA_DIR), "--tokenizer", tr.get("tokenizer", str(q.TOKENIZER_DIR)),
            "--v2-corpus-root", tr.get("v2_corpus_root", str(q.V2_ROOT)), "--locked-eval-audit-root", tr.get("locked_eval_audit_root", str(q.EVALS)),
            "--locked-eval-arm", "refined", "--mix", tr.get("mix", q.DEFAULT_MIX),
            "--save-dir", str(q.run_dir(jid)), "--steps", str(q.steps_of(jid)),
            "--batch-size", str(q.BATCH), "--grad-accum", str(q.ACCUM), "--seq-len", str(q.SEQ),
            "--lr", "1e-3", "--warmup", str(tr.get("warmup", 300)), "--min-lr-frac", "0.1",
            "--qat-start-frac", str(tr.get("qat_start_frac", 0.75)), "--max-exposure", str(tr.get("max_exposure", 3.0)),
            "--arch", json.dumps(q.arch_of(jid), sort_keys=True),
            "--log-every", "50", "--val-every", str(tr.get("val_every", 500)), "--val-seqs", "64",
            "--ckpt-every", str(tr.get("ckpt_every", 1000)), "--keep-ckpts", str(q.EXTRA_KEEP_CKPTS.get(jid, 4)), "--no-persona-eval", "--seed", str(tr.get("seed", 1996)),
            "--qat-bits", str(q.qat_bits_of(jid))] + \
           (["--lr-schedule", tr["lr_schedule"]] if "lr_schedule" in tr else []) + \
           (["--wsd-cooldown-frac", str(tr["wsd_cooldown_frac"])] if "wsd_cooldown_frac" in tr else []) + \
           (["--fact-exposure-mult", str(tr["fact_exposure_mult"])] if "fact_exposure_mult" in tr else []) + \
           (["--engram-lr-mult", str(tr["engram_lr_mult"])] if "engram_lr_mult" in tr else []) + \
           [x for r in tr.get("extra_corpus_roots", []) for x in ("--extra-corpus-root", r)] + \
           (["--family-max-exposure", tr["family_max_exposure"]] if "family_max_exposure" in tr else []) + \
           (["--policy-exclusion-list", tr.get("policy_exclusion_list", str(q.POLICY_EXCLUSION_LIST)), "--policy-exclusion-sha256", tr["policy_exclusion_sha256"]]
            if "policy_exclusion_sha256" in tr else []) + \
           (["--locked-eval-recipe", tr["locked_eval_recipe"]] if "locked_eval_recipe" in tr else []) + \
           (["--training-order-file", tr["training_order_file"]] if "training_order_file" in tr else []) + \
           (["--general-root", tr["general_root"], "--general-view-train", tr["general_view_train"],
             "--general-view-val", tr["general_view_val"]] if "general_root" in tr else []) + \
           (["--extra-ckpt-steps", ",".join(str(x) for x in tr["extra_ckpt_steps"])]
            if "extra_ckpt_steps" in tr and tr["extra_ckpt_steps"] else [])


class QueueCompileIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.saved = (dict(q.EXTRA_ARCH), dict(q.EXTRA_TRAIN), dict(q.EXTRA_KEEP_CKPTS), dict(q.EXTRA_QAT_BITS))

    def tearDown(self):
        q.EXTRA_ARCH.clear(); q.EXTRA_ARCH.update(self.saved[0])
        q.EXTRA_TRAIN.clear(); q.EXTRA_TRAIN.update(self.saved[1])
        q.EXTRA_KEEP_CKPTS.clear(); q.EXTRA_KEEP_CKPTS.update(self.saved[2])
        q.EXTRA_QAT_BITS.clear(); q.EXTRA_QAT_BITS.update(self.saved[3])

    def test_existing_append_train_rows_keep_exact_argv(self):
        paths = ["queue_long_v2_append_wave33_l255_seed2027.json",
                 "queue_long_v2_append_wave34_w5_moe_diag_50m.json",
                 "queue_long_v2_append_wave27_l255_wsd.json"]
        count = 0
        for name in paths:
            entries = json.loads((Path(__file__).parent / name).read_text(encoding="utf-8"))
            for ent in entries:
                if "arch" not in ent:
                    continue
                jid = ent["id"]
                q.EXTRA_ARCH[jid] = ent["arch"]
                q.EXTRA_TRAIN[jid] = ent.get("train", {})
                q.EXTRA_KEEP_CKPTS[jid] = ent.get("keep_ckpts", 4)
                q.EXTRA_QAT_BITS[jid] = ent.get("qat_bits", 4)
                row = {"id": jid, "run": jid, "kind": "train"}
                self.assertEqual(q.command(row), legacy_train_command(jid, ent.get("train", {})), name + ":" + jid)
                count += 1
        self.assertGreaterEqual(count, 6)

    def test_compile_flags_and_interpreter_are_opt_in(self):
        jid = "SMOKE_compile_queue_l1"
        q.EXTRA_ARCH[jid] = {"d_model": 512}
        q.EXTRA_TRAIN[jid] = {"steps": 100, "python": r"T:\compile\venv\Scripts\python.exe",
                              "compile": "model", "compile_mode": "default"}
        argv = q.command({"id": jid, "run": jid, "kind": "train"})
        self.assertEqual(argv[:2], [q.EXTRA_TRAIN[jid]["python"], "-u"])
        self.assertEqual(argv[argv.index("--compile") + 1], "model")
        self.assertEqual(argv[argv.index("--compile-mode") + 1], "default")
        smoke = json.loads((Path(__file__).parent / "queue_long_v2_append_smoke_compile_l1.json").read_text(encoding="utf-8"))
        self.assertEqual(len(smoke), 2)
        self.assertEqual(smoke[0]["id"], "SMOKE_compile_queue_l1")
        self.assertEqual(smoke[0]["train"]["steps"], 100)
        self.assertEqual(smoke[0]["train"]["compile"], "model")
        self.assertTrue(smoke[0]["train"]["vc_env"])
        self.assertTrue(smoke[0]["train"]["device_telemetry"])
        q.validate_append_entry(smoke[0], set())
        self.assertEqual(smoke[1]["id"], "SMOKE_eager_queue_l1")
        self.assertEqual(smoke[1]["train"]["steps"], 20)
        self.assertNotIn("python", smoke[1]["train"])
        self.assertNotIn("compile", smoke[1]["train"])
        self.assertNotIn("device_telemetry", smoke[1]["train"])
        q.validate_append_entry(smoke[1], set())
        with self.assertRaisesRegex(ValueError, "requires train.python"):
            q.validate_append_entry({"id": "compile_without_python", "arch": {},
                                     "train": {"compile": "model"}}, set())

    def test_device_telemetry_key_validation_and_argv(self):
        jid_base = "telemetry_test"
        q.EXTRA_ARCH[jid_base] = {"d_model": 512}

        # Valid boolean values: true and false
        q.validate_append_entry({"id": "dt_true_eager", "arch": {"d_model": 512},
                                 "train": {"device_telemetry": True}}, set())
        q.validate_append_entry({"id": "dt_false_eager", "arch": {"d_model": 512},
                                 "train": {"device_telemetry": False}}, set())
        q.validate_append_entry({"id": "dt_true_compiled", "arch": {"d_model": 512},
                                 "train": {"python": r"T:\venv\python.exe", "compile": "model",
                                           "device_telemetry": True}}, set())

        # Rejected non-bool values
        for bad_val in ("true", "false", 1, 0, None, [True]):
            with self.assertRaisesRegex(ValueError, "train.device_telemetry must be a bool"):
                q.validate_append_entry({"id": "dt_bad", "arch": {"d_model": 512},
                                         "train": {"device_telemetry": bad_val}}, set())

        # Argv tests: exactly once when true, never otherwise
        jid_t = "dt_true"
        q.EXTRA_ARCH[jid_t] = {"d_model": 512}
        q.EXTRA_TRAIN[jid_t] = {"device_telemetry": True}
        argv_t = q.command({"id": jid_t, "run": jid_t, "kind": "train"})
        self.assertEqual(argv_t.count("--device-telemetry"), 1)
        self.assertEqual(argv_t[-1], "--device-telemetry")
        self.assertEqual(argv_t[:2], [str(q.PYTHON), "-u"])

        jid_f = "dt_false"
        q.EXTRA_ARCH[jid_f] = {"d_model": 512}
        q.EXTRA_TRAIN[jid_f] = {"device_telemetry": False}
        argv_f = q.command({"id": jid_f, "run": jid_f, "kind": "train"})
        self.assertEqual(argv_f.count("--device-telemetry"), 0)

        jid_none = "dt_absent"
        q.EXTRA_ARCH[jid_none] = {"d_model": 512}
        q.EXTRA_TRAIN[jid_none] = {}
        argv_none = q.command({"id": jid_none, "run": jid_none, "kind": "train"})
        self.assertEqual(argv_none.count("--device-telemetry"), 0)

        # Smoke rows argv verification
        smoke = json.loads((Path(__file__).parent / "queue_long_v2_append_smoke_compile_l1.json").read_text(encoding="utf-8"))
        for ent in smoke:
            jid = ent["id"]
            q.EXTRA_ARCH[jid] = ent["arch"]
            q.EXTRA_TRAIN[jid] = ent.get("train", {})
        argv_smoke_compiled = q.command({"id": smoke[0]["id"], "run": smoke[0]["id"], "kind": "train"})
        self.assertEqual(argv_smoke_compiled.count("--device-telemetry"), 1)
        self.assertEqual(argv_smoke_compiled[:2], [smoke[0]["train"]["python"], "-u"])

        argv_smoke_eager = q.command({"id": smoke[1]["id"], "run": smoke[1]["id"], "kind": "train"})
        self.assertEqual(argv_smoke_eager.count("--device-telemetry"), 0)
        self.assertEqual(argv_smoke_eager[:2], [str(q.PYTHON), "-u"])

    def test_default_child_environment_is_unchanged(self):
        source = {"PATH": "base-path", "KEEP": "value"}
        expected = dict(source)
        expected["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        expected["CUDA_VISIBLE_DEVICES"] = str(q.QUEUE_GPU)
        expected["OMP_NUM_THREADS"] = "4"
        expected["MKL_NUM_THREADS"] = "4"
        expected["TOKENIZERS_PARALLELISM"] = "false"
        expected["PYTHONPATH"] = str(q.REPO)
        self.assertEqual(q.build_child_env({"run": "L10_g11", "kind": "train"}, source), expected)

    def test_vcvars_environment_merges_without_mutating_base(self):
        jid = "vc_env_stub"
        q.EXTRA_TRAIN[jid] = {"vc_env": True}
        original = {"KEEP_ME": "original", "PATH": "old-path", "CUDA_VISIBLE_DEVICES": "9"}
        calls = []

        def stub_run(argv, **kwargs):
            calls.append((argv, kwargs))
            return SimpleNamespace(stdout="=C:=C:\\work\r\nPATH=C:\\VS\\bin\r\nINCLUDE=C:\\VS\\include\r\nLIB=C:\\VS\\lib\r\n")

        env = q.build_child_env({"run": jid, "kind": "train", "lane": "2"}, original, stub_run)
        self.assertEqual(env["KEEP_ME"], "original")
        self.assertEqual(env["PATH"], "C:\\VS\\bin")
        self.assertEqual(env["INCLUDE"], "C:\\VS\\include")
        self.assertEqual(env["LIB"], "C:\\VS\\lib")
        self.assertEqual(env["=C:"], "C:\\work")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2")
        self.assertEqual(original, {"KEEP_ME": "original", "PATH": "old-path", "CUDA_VISIBLE_DEVICES": "9"})
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], f'cmd /c "call "{q.VCVARS64}" >nul && set"')
        self.assertTrue(calls[0][1]["check"])

    def test_missing_interpreter_is_scoped_to_its_row(self):
        jid = "missing_python"
        q.EXTRA_TRAIN[jid] = {"python": str(Path(__file__).parent / "missing_compile_python.exe"), "compile": "model"}
        self.assertIn("Missing row interpreter", q.row_python_error({"run": jid, "kind": "train"}))
        self.assertIsNone(q.row_python_error({"run": "L10_g11", "kind": "train"}))


if __name__ == "__main__":
    unittest.main()
