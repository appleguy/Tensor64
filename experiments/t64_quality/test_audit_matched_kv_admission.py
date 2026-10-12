#!/usr/bin/env python3
"""Mutation/admission regression tests; no real datasets or GPU are touched."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.t64_quality import audit_matched_kv_admission as admission
from experiments.t64_quality.prepare_matched_kv_runs import DATA_FILES, generate


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.data = self.root / "data"
        self.base = self.root / "runs" / "reference"
        self.base.mkdir(parents=True)
        self.data.mkdir()
        a = {"steps": "50000", "mix": "fineweb=0.45,tinystories=0.20,instruct=0.33,persona=0.02",
             "seed": "1996", "batch_size": "32", "seq_len": "256", "grad_accum": "1",
             "lr": "0.0006", "min_lr_frac": "0.1", "warmup": "1000", "weight_decay": "0.1",
             "engram_lr_mult": "5.0", "aux_coef": "0.01", "persona_pairs": "10000",
             "qat_start_frac": "0.75", "log_every": "100", "val_every": "1000",
             "val_seqs": "128", "ckpt_every": "5000", "persona_samples": "2"}
        cfg = {"d_model": 512, "n_heads": 8, "n_kv_heads": 2, "head_dim": 64,
               "n_physical_layers": 4, "loops": 3, "shared_ffn_hidden": 1408,
               "use_moe": False, "use_engram": False, "core_resident": True,
               "kv_share_loops": False}
        (self.base / "run_meta.json").write_text(json.dumps({"args": a, "arch_config": cfg}))
        (self.base / "progress.json").write_text('{"step":50000}')
        (self.base / "final.pt").write_bytes(b"unchanged-reference")
        (self.base / "train_persona.bin").write_bytes(b"\x01\x02" * 80)
        for name in DATA_FILES:
            f = self.data / name
            f.parent.mkdir(parents=True, exist_ok=True)
            if f.name == "tokenizer.json":
                f.write_text(json.dumps({"model": {"vocab": {str(i): i for i in range(8192)}}}))
            else:
                f.write_bytes(name.encode())
        queue = generate(self.base, self.data, self.root / "runs")
        self.qpath = self.root / "queue.json"
        self.qpath.write_text(json.dumps(queue))
        locks = []
        for data_path, lock_path, count in admission.LOCKS:
            src, lock = self.root / data_path, self.root / lock_path
            src.parent.mkdir(parents=True, exist_ok=True)
            src.write_text('{"id":1}\n' * count)
            lock.write_text(json.dumps({"sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                                         "training_admission": False}))
            locks.append((data_path, lock_path, count))
        self.repo_patch = patch.object(admission, "REPO", self.root)
        self.repo_patch.start()
        self.addCleanup(self.repo_patch.stop)

    def test_clean_queue_is_statically_verified_but_not_admitted(self):
        r = admission.audit(self.qpath, probe_runtime=False)
        self.assertTrue(r["static_checks_pass"], r["errors"])
        self.assertFalse(r["launch_authorized"])
        self.assertEqual(len(r["pins"]), 14)

    def test_source_mutation_fails_closed(self):
        with (self.data / "train_fineweb.bin").open("ab") as f:
            f.write(b"tamper")
        r = admission.audit(self.qpath, probe_runtime=False)
        self.assertFalse(r["static_checks_pass"])
        self.assertTrue(any("SHA-256 drift" in s for s in r["errors"]))

    def test_occupied_run_directory_fails_closed(self):
        name = json.loads(self.qpath.read_text())["jobs"][0]["target_dir"]
        Path(name).mkdir()
        r = admission.audit(self.qpath, probe_runtime=False)
        self.assertFalse(r["static_checks_pass"])
        self.assertTrue(any("already occupied" in s for s in r["errors"]))

    def test_heldout_evaluation_mutation_fails_closed(self):
        f = self.root / admission.LOCKS[0][0]
        f.write_text(f.read_text() + "changed\n")
        r = admission.audit(self.qpath, probe_runtime=False)
        self.assertFalse(r["static_checks_pass"])
        self.assertTrue(any("held-out evaluation" in s for s in r["errors"]))


if __name__ == "__main__":
    unittest.main()
