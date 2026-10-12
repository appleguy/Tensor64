"""Tests for audited, non-launching shared-KV 10k training queue."""
from __future__ import annotations
import json,tempfile,unittest
from pathlib import Path
from experiments.t64_quality.prepare_matched_kv_runs import DATA_FILES,generate

class KVQueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.data=self.root/"data";self.base=self.root/"baseline"
        self.targets=self.root/"runs";self.targets.mkdir();self.data.mkdir();self.base.mkdir()
        a={"steps":"50000","mix":"fineweb=0.45,tinystories=0.20,instruct=0.33,persona=0.02",
           "seed":"1996","batch_size":"32","seq_len":"256","grad_accum":"1","lr":"0.0006",
           "min_lr_frac":"0.1","warmup":"1000","weight_decay":"0.1","engram_lr_mult":"5.0",
           "aux_coef":"0.01","persona_pairs":"10000","qat_start_frac":"0.75",
           "log_every":"100","val_every":"1000","val_seqs":"128","ckpt_every":"5000","persona_samples":"2"}
        cfg={"d_model":512,"n_heads":8,"n_kv_heads":2,"head_dim":64,"n_physical_layers":4,
             "loops":3,"shared_ffn_hidden":1408,"use_moe":False,"use_engram":False,"core_resident":True,
             "kv_share_loops":False}
        (self.base/"run_meta.json").write_text(json.dumps({"args":a,"arch_config":cfg}))
        (self.base/"progress.json").write_text(json.dumps({"step":50000}))
        (self.base/"train_persona.bin").write_bytes(b"\x01\x02"*12)
        (self.base/"final.pt").write_bytes(b"original-checkpoint")
        for name in DATA_FILES:
            file=self.data/name;file.parent.mkdir(exist_ok=True,parents=True);file.write_bytes(name.encode())
    def test_same_data_different_kv(self):
        obj=generate(self.base,self.data,self.targets,10000)
        self.assertEqual(len(obj["jobs"]),2)
        self.assertEqual([x["arch"]["kv_share_loops"] for x in obj["jobs"]],[False,True])
        self.assertEqual([x["effective_training_tokens"] for x in obj["jobs"]],[81920000,81920000])
        self.assertFalse(obj["training_launched"])
        self.assertFalse(obj["new_ultra_persona_sft_admission"])
        self.assertFalse(any(x["target_dir"] in [str(i) for i in self.targets.iterdir()] for x in obj["jobs"]))
        for j in obj["jobs"]:
            self.assertIn("--no-resume",j["trainer_argv"])
            self.assertIn("--arch",j["trainer_argv"])
    def test_will_not_overwrite_preexisting_run(self):
        (self.targets/"t64cs_kvmatched_A1_unsharedKV_10000steps_20261011").mkdir()
        with self.assertRaisesRegex(ValueError,"run path already exists"):
            generate(self.base,self.data,self.targets)
    def test_baseline_must_be_matching_control(self):
        p=self.base/"run_meta.json";d=json.loads(p.read_text());d["arch_config"]["use_moe"]=True;p.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"incompatible"):
            generate(self.base,self.data,self.targets)
    def test_reject_incomplete_baseline(self):
        (self.base/"progress.json").write_text('{"step":49900}')
        with self.assertRaisesRegex(ValueError,"did not finish"):
            generate(self.base,self.data,self.targets)
    def test_missing_data_fails(self):
        (self.data/"train_fineweb.bin").unlink()
        with self.assertRaises(FileNotFoundError):
            generate(self.base,self.data,self.targets)
if __name__=="__main__":unittest.main()
