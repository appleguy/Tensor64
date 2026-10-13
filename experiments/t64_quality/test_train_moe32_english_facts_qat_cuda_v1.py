"""Offline safety and matched QAT contract tests, never launch CUDA."""
import copy
import json
import sys
import tempfile
from pathlib import Path
import unittest
import torch
from experiments.t64_quality.train_moe32_english_facts_qat_cuda_v1 import (
    RECIPE,load_recipe,resolved_model,resolved_experiment,stage_spec,
    source_code_receipts,contract,contract_digest,qat_start_step,
    verify_dense_promotion,verify_refined_locked_prompt_scan,run,
)
from experiments.t64_quality.t64cs_hybrid import T64CSConfig,T64CSHybrid

class MoE32QATCanaryContractTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.recipe=load_recipe()
 def test_same_data_seed_budget_and_arch_except_expert_width(self):
  r=self.recipe
  self.assertEqual(r["experiment"]["effective_tokens_per_step"],8192)
  self.assertEqual((r["experiment"]["batch_size"],r["experiment"]["seq_len"],r["experiment"]["grad_accum"]),(4,256,8))
  self.assertEqual(r["experiment"]["seed"],1996)
  self.assertEqual(r["experiment"]["mixture"],{"general":.92,"reasoning":.08})
  self.assertEqual(len({r["arms"][arm]["manifest_sha256"] for arm in r["arms"]}),1)
  self.assertEqual({v["qat_start_frac"] for v in r["arms"].values()},{.5,.75})
  self.assertEqual({v["expert_ffn_hidden"] for v in r["arms"].values()},{128,256})
  for arm in r["arms"]:
   m=resolved_model(r,arm);e=resolved_experiment(r,arm)
   self.assertEqual((m["num_experts"],m["top_k"],m["n_groups"],m["n_physical_layers"],m["loops"]),(32,2,2,2,3))
   self.assertTrue(m["kv_share_loops"])
   self.assertFalse(m["use_engram"])
   self.assertEqual(m["route_mode"],"per_layer")
   self.assertEqual(e["qat_start_frac"],r["arms"][arm]["qat_start_frac"])
 def test_exact_parameter_counts_on_untrained_cpu_no_training(self):
  for n,target in ((128,34417152),(256,59582976)):
   cfg=T64CSConfig(**resolved_model(self.recipe,f"moe32_e{n}_q25"))
   with torch.device("meta"):
    model=T64CSHybrid(cfg)
   count=sum(p.numel() for p in model.parameters())
   self.assertEqual(count,target)
 def test_same_expert_width_qat_only_diffs_in_curriculum(self):
  for n in (128,256):
   a=f"moe32_e{n}_q25";b=f"moe32_e{n}_q50"
   self.assertEqual(resolved_model(self.recipe,a),resolved_model(self.recipe,b))
   ae=resolved_experiment(self.recipe,a);be=resolved_experiment(self.recipe,b)
   ae.pop("qat_start_frac");be.pop("qat_start_frac")
   self.assertEqual(ae,be)
   self.assertEqual(qat_start_step(48,.75),36)
   self.assertEqual(qat_start_step(48,.5),24)
   self.assertEqual(qat_start_step(2000,.75),1500)
   self.assertEqual(qat_start_step(2000,.5),1000)
 def test_code_source_checks_sha_pinned(self):
  self.assertEqual(set(source_code_receipts()),{"t64cs_hybrid.py","model.py","document_masked_sampler_v2.py"})
 def test_qat_arm_change_and_expert_change_invalidate_contract(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/"fake_tokenizer.json";p.write_text("{}")
   c=[contract(self.recipe,arm,"canary48",RECIPE,p) for arm in self.recipe["arms"]]
   self.assertEqual(len({contract_digest(i) for i in c}),4)
   self.assertEqual({i["source_manifest_sha256"] for i in c},{self.recipe["arms"]["moe32_e128_q25"]["manifest_sha256"]})
   self.assertEqual(len({i["architecture"]["expert_ffn_hidden"] for i in c}),2)
 def test_admission_denies_missing_dense_quality_promotion(self):
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/"dense_promotion.json"
   with self.assertRaises(RuntimeError):verify_dense_promotion(path)
   path.write_text(json.dumps({"schema":"t64-english-facts-dense-paired-canary-human-promotion-v1"}))
   with self.assertRaises(RuntimeError):verify_dense_promotion(path)
 def test_exact_compiled_eval_scan_full_coverage_required_and_zero_leaks(self):
  j=dict(schema="t64-compiled-english-facts-eval-exact-subsequence-audit-v1",
    corpus_type="refined_v2",
    corpus_manifest_sha256="8057f157bff7cba2a1c30b9ba3864b20abfc4baf31e1e172db8bf76e8caca7ce",
    tokenizer_sha256="1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66",
    eval_fixture_sha256="d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5",
    prompt_count=48,unique_encoded_variants=192,
    scan_targets=[dict(split=split,family=fam,exact_hit_count=0,
      positions_checked=123,patterns_checked=192)
       for split in ("train","val") for fam in ("general","reasoning")],
    total_exact_hits=0,exact_hits=[],
    result="NO_EXACT_TOKEN_SUBSEQUENCE_MATCHES")
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/"full_scan.json"
   path.write_text(json.dumps(j))
   self.assertEqual(verify_refined_locked_prompt_scan(path)["total_exact_hits"],0)
   for change in (
    lambda obj:obj.update(total_exact_hits=1),
    lambda obj:obj.update(scan_targets=obj["scan_targets"][:-1]),
    lambda obj:obj["scan_targets"][0].update(exact_hit_count=1),
    lambda obj:obj.update(corpus_type="sft_v4"),
   ):
    altered=copy.deepcopy(j)
    change(altered)
    path.write_text(json.dumps(altered))
    with self.assertRaises(RuntimeError):
     verify_refined_locked_prompt_scan(path)
 def test_compiled_eval_scan_missing_fails_closed(self):
  with self.assertRaises(RuntimeError):
   verify_refined_locked_prompt_scan(Path("/does-not-exist-compiled-scan.json"))
 def test_mac_training_is_unconditionally_forbidden_before_disk_gpu(self):
  class Args: pass
  a=Args();a.stage="canary48";a.dense_promotion_receipt=Path("/nonexistent")
  # Both platforms must fail BEFORE any filesystem/GPU effects. Native
  # Windows reaches the separately gated dense-promotion receipt instead.
  pattern = "Windows" if sys.platform != "win32" else "Dense"
  with self.assertRaisesRegex(RuntimeError,pattern):
   run(a)
 def test_future_long_stages_remain_blocked(self):
  class Args: pass
  a=Args();a.stage="pilot2000";a.dense_promotion_receipt=Path("/nonexistent")
  with self.assertRaises(RuntimeError):run(a)
if __name__=="__main__":unittest.main()
