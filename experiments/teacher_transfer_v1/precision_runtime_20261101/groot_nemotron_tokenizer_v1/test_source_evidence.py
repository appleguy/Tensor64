"""No GPU: source-hash and single-card policy regression for teacher tokenizer pilots."""
from __future__ import annotations
import copy,hashlib,json,unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SHAS={
"GROOT_TEACHER_ORDER_16K_UNTRAINED.tokenizer.json":"91df451838cce424d6f0658741865e5295a85a49f0884fe57c52857a572e4ed0",
"NEMOTRON_TEACHER_ORDER_16K_UNTRAINED.tokenizer.json":"0cddf3256a707375640c1947f29080f94127514af6dcb177c4ebd54c4a187f1f",
"OVERLAP_COMPARISON_V1.json":"f1585d9a380da1eedb312c090f6993c3c1e387e47c0c0092c1996a6fc17223da",
"TEACHER_ULTRA_NATIVE_BPE_OVERLAP_V1.json":"4c9982a7c1f9641ab68cc24feb8d6adc01f515d1cd5fa1b27ace768107481947",
"EXISTING_ICLR26_STRUCTURAL_AND_BOUNDARY_V1.json":"a0651bf3c44d9ce0d22db720fd27a8dfd6d02c57ff782c76365bfe0fed3f644c",
"TEXT_ONLY_SUBSET_GATE_V2.json":"773fccc03e3bf0750c7436d39190377981a1b11d202102a534f96d941d36181a",
"SINGLE_24GB_GPU_QUANT_FEASIBILITY_V2.json":"7a303ab2163a72dcc2195cc487e57e8e60dcc9ffe17b665e577430daa9874959",
"PINNED_NO_THINK_TOKENIZER_AUDIT_V1.json":"9a1ea64fee47d79be341aceaa6453917721256188ed2c2cc8723cc25cdc496fa",
}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def contents(filename):
 path=ROOT/filename
 if sha(path)!=SHAS[filename]:raise AssertionError(f"Source receipt drift: {filename}")
 return json.loads(path.read_text(encoding="utf8"))
def special_shape(candidate):
 vocab=candidate["model"]["vocab"]
 if len(vocab)!=16384:raise ValueError("model head/tokenizer output width no longer 16384")
 if vocab.get("<|endoftext|>")!=0 or vocab.get("<|pad|>")!=1:
  raise ValueError("native student EOS/PAD IDs moved")
 added=candidate.get("added_tokens",[])
 if len(added)!=2 or {a["content"] for a in added}!={"<|endoftext|>","<|pad|>"}:
  raise ValueError("unexpected teacher-native special tokens included in student")
 if any(a["id"] not in (0,1) for a in added):raise ValueError("added token collides with ordinary student output")
 return True

class SourceBoundCandidateTests(unittest.TestCase):
 def test_untrained_tokenizers_exactly_16k_with_real_student_specials(self):
  for label in ("GROOT","NEMOTRON"):
   filename=f"{label}_TEACHER_ORDER_16K_UNTRAINED.tokenizer.json"
   d=contents(filename)
   self.assertTrue(special_shape(d))
   self.assertEqual(d["model"]["type"],"BPE")
   self.assertEqual(len(d["model"]["merges"]),16126)
   bad=copy.deepcopy(d);bad["model"]["vocab"]["<|pad|>"]=4
   with self.assertRaises(ValueError):special_shape(bad)
 def test_groot_candidate_has_better_synthetic_alignment(self):
  x=contents("OVERLAP_COMPARISON_V1.json")["models"]
  g=x["Groot"]
  self.assertTrue(g["model_topology"]["strict_teacher_merge_list_prefix"])
  self.assertTrue(g["model_topology"]["candidate_is_untrained"])
  self.assertEqual(g["synthetic_panel"]["native_student_tokens"],326)
  self.assertEqual(g["Ultra_comparison"]["native_student_tokens"],355)
  self.assertGreater(g["synthetic_panel"]["share_student_endpoints_at_teacher_boundaries"],
                     g["Ultra_comparison"]["share_student_endpoints_at_teacher_boundaries"])
  self.assertEqual(g["synthetic_panel"]["decoded_exact_input_count"],24)
  n=x["Nemotron"]
  self.assertFalse(n["model_topology"]["strict_teacher_merge_list_prefix"])
  self.assertLess(n["synthetic_panel"]["share_student_endpoints_at_teacher_boundaries"],
                  n["Ultra_comparison"]["share_student_endpoints_at_teacher_boundaries"])
 def test_existing_iclr_subset_gate_is_text_only(self):
  gate=contents("TEXT_ONLY_SUBSET_GATE_V2.json")["results"]
  g=gate["Groot"]
  self.assertTrue(g["strict_subset_ordinary_text_fast_path_structurally_eligible"])
  self.assertTrue(g["merge_prefix"])
  self.assertFalse(g["can_use_paper_as_production_exact_teacher_scoring_now"])
  self.assertTrue(g["real_specials_mismatch"])
  self.assertFalse(gate["Nemotron"]["strict_subset_ordinary_text_fast_path_structurally_eligible"])
  x=contents("EXISTING_ICLR26_STRUCTURAL_AND_BOUNDARY_V1.json")["models"]
  for k in ("Groot","Nemotron"):
   self.assertEqual(x[k]["public_deterministic_synthetic_texts"],200)
   self.assertEqual(x[k]["target_roundtrip_exact"],200)
   self.assertEqual(x[k]["source_endpoints_covered_by_candidate_share"],1.0)
 def test_native_ultra_existing_overlap(self):
  x=contents("TEACHER_ULTRA_NATIVE_BPE_OVERLAP_V1.json")["teacher"]
  self.assertEqual(x["Groot"]["matching_ordinary_piece_strings"],16174)
  self.assertEqual(x["Nemotron"]["matching_ordinary_piece_strings"],16382)
  self.assertTrue(x["Nemotron"]["pretokenizer_byte_encoding_identical"])
  self.assertTrue(x["Nemotron"]["normalizer_identical"])
  self.assertFalse(x["Groot"]["pretokenizer_byte_encoding_identical"])
  self.assertTrue(x["Groot"]["direct_token_id_compatibility"] is False)
 def test_q8_fullgpu_reserve_fail_closed(self):
  x=contents("SINGLE_24GB_GPU_QUANT_FEASIBILITY_V2.json")
  self.assertEqual(x["required_minimum_free_after_all_runtime_MiB"],6144)
  self.assertLess(x["weight_only_max_GiB"],18)
  groot=x["models"]["Groot"]["quant_files"]
  q8=next(a for a in groot if "Q8_0.gguf" in a["name"])
  q6=next(a for a in groot if "Q6_K.gguf" in a["name"])
  self.assertFalse(q8["6GiB_weight_only_reserve_eligible"])
  self.assertTrue(q6["6GiB_weight_only_reserve_eligible"])
  self.assertFalse(q6["measured_runtime_reserve_pass"])
  nemo=x["models"]["Nemotron"]["quant_files"]
  self.assertFalse(any(a["6GiB_weight_only_reserve_eligible"] for a in nemo))
  self.assertTrue(all(a["one_gpu_no_split"] for a in groot+nemo))
 def test_no_thinking_is_real_template_change_not_generation_quality(self):
  d=contents("PINNED_NO_THINK_TOKENIZER_AUDIT_V1.json")
  for m in ("Groot_BF16","Nemotron_3_5_BF16"):
   e=d["candidate_experiments"][m]
   self.assertTrue(e["modes_template_differ"])
   self.assertTrue(e["no_actual_model_logits"])
   # This version of the audit stores only explicit no-model evidence.
   self.assertTrue(e["no_sample_outputs_generated"])
 def test_all_evidence_files_have_exact_sha256(self):
  for k,v in SHAS.items():
   self.assertEqual(sha(ROOT/k),v)
if __name__=="__main__":unittest.main()
