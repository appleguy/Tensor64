"""CPU-only pinned aggregate tests for new Qwen3.6 vs Nemotron ASCII experiment."""
import copy,hashlib,json,unittest
from pathlib import Path

R=Path(__file__).resolve().parent
SOURCE_PINS={
 "COMMON_ASCII_713_ALIGNED_COMPARISON_V1.json":"6df6fac3bc21a2bcaa8739345319b463598c15241cd47d6348bae8b109b5ccf7",
 "QWEN36_PUBLISHED_TOKENIZER_SOURCES.json":"a1e35d8dedecb5e42cfbdb9a38b66eac4c8452fef1be9674050861abb17e7f06",
}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(name):
 if sha(R/name)!=SOURCE_PINS[name]:raise ValueError("upstream source-drift: "+name)
 return json.loads((R/name).read_text(encoding="utf8"))

class Qwen36ComparedWithExistingStudy(unittest.TestCase):
 def test_original_public_model_source_and_byte_equal_groot(self):
  x=load("QWEN36_PUBLISHED_TOKENIZER_SOURCES.json")
  self.assertEqual(x["repo"],"Qwen/Qwen3.6-35B-A3B")
  self.assertEqual(x["revision"],"995ad96eacd98c81ed38be0c5b274b04031597b0")
  self.assertEqual(x["files"]["tokenizer.json"]["bytes"],12807982)
  self.assertEqual(x["files"]["tokenizer.json"]["sha256"],
                   "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42")
  self.assertFalse(x["downloaded_weights"])
 def test_no_duplicate_tokenizer_ordinary_bpe(self):
  x=load("COMMON_ASCII_713_ALIGNED_COMPARISON_V1.json")
  self.assertTrue(x["Qwen36_v_Groot_byte_for_byte_same"])
  self.assertTrue(x["Qwen38_same_ordinary_BPE_model_as_Qwen36"])
  self.assertTrue(x["Qwen38_same_pretokenizer"])
  self.assertTrue(x["Qwen38_same_normalizer"])
  self.assertTrue(x["Qwen38_same_decoder"])
  a=x["measures"]["Groot-19B-A3B"]
  b=x["measures"]["Qwen3.6-35B-A3B"]
  c=x["measures"]["Qwen3.8-27B"]
  self.assertEqual(a["groups"],b["groups"])
  self.assertEqual(a["groups"],c["groups"])
 def test_same_strictly_ASCII_and_train_role_cohort_for_every_model(self):
  x=load("COMMON_ASCII_713_ALIGNED_COMPARISON_V1.json")
  self.assertEqual(x["source_file_sha256"],
       "d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00")
  self.assertEqual(x["candidate_student_sha256"],
      "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98")
  self.assertTrue(x["all_input_excerpts_ASCII"])
  self.assertTrue(x["none_contains_CJK"])
  self.assertEqual(x["original_source_713"],713)
  self.assertEqual(x["common_strictly_comparable"],713)
  self.assertEqual(x["excluded_source_rows_count"],0)
  self.assertFalse(x["source_training_approved"])
  self.assertFalse(x["new_GPU_inference"])
  self.assertTrue(x["no_raw_text_or_token_ids_in_report"])
  for name,r in x["measures"].items():
   self.assertEqual(r["groups"]["all"]["docs"],713)
   self.assertEqual(r["groups"]["design"]["docs"],567)
   self.assertEqual(r["groups"]["holdout"]["docs"],146)
   self.assertEqual(r["groups"]["all"]["ASCII_bytes"],701433)
   self.assertGreater(r["groups"]["all"]["teacher_tokens"],0)
   self.assertGreater(r["groups"]["all"]["Ultra_student_tokens"],0)
   self.assertLessEqual(r["groups"]["all"]["aligned_shared_endpoints"],
      min(r["groups"]["all"]["teacher_tokens"],r["groups"]["all"]["Ultra_student_tokens"]))
 def test_nemotron_best_boundary_on_original_ultra(self):
  x=load("COMMON_ASCII_713_ALIGNED_COMPARISON_V1.json")
  m=x["measures"]
  n=m["Nemotron3.5-Lightning"]["groups"]["all"]
  q=m["Qwen3.6-35B-A3B"]["groups"]["all"]
  l=m["LFM2.5-8B"]["groups"]["all"]
  t=m["Ling3.0-tiny"]["groups"]["all"]
  self.assertAlmostEqual(n["boundary_coverage"],0.917844962784098,places=12)
  self.assertAlmostEqual(q["boundary_coverage"],0.9016952527943044,places=12)
  self.assertAlmostEqual(l["boundary_coverage"],0.9037054093749222,places=12)
  self.assertAlmostEqual(t["boundary_coverage"],0.8970961638993303,places=12)
  self.assertGreater(n["boundary_coverage"],max(q["boundary_coverage"],l["boundary_coverage"],t["boundary_coverage"]))
  self.assertGreater(n["teacher_end_retention"],0.998)
  self.assertGreater(n["teacher_occurrence_exact_student_piece"],q["teacher_occurrence_exact_student_piece"])
  self.assertLess(l["teacher_tokens_per_Ultra_token"],n["teacher_tokens_per_Ultra_token"])
 def test_paired_bootstrap_and_diagnostic_split_are_conditional(self):
  x=load("COMMON_ASCII_713_ALIGNED_COMPARISON_V1.json")
  d=x["Qwen36_vs_Nemotron_paired_differences"]
  all_=d["all"];h=d["holdout"]
  self.assertAlmostEqual(all_["Qwen36_minus_Nemotron_student_end_coverage"],
                          -0.01614970998979363,places=12)
  self.assertEqual([all_["Qwen36_wins_on_docs"],all_["Nemotron_wins_on_docs"],all_["tied_docs"]],[87,569,57])
  self.assertEqual([h["Qwen36_wins_on_docs"],h["Nemotron_wins_on_docs"],h["tied_docs"]],[22,113,11])
  self.assertEqual(x["bootstrap_draws"],5000)
  self.assertLess(all_["paired_doc_boot95"][1],0)
  self.assertLess(h["paired_doc_boot95"][1],0)
  self.assertIn("not",x["uncertainty"].lower())

if __name__=="__main__":unittest.main()
