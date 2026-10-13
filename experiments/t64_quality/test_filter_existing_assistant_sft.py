"""Regression tests for persona-free, existing-data assistant filtering."""
import unittest
from experiments.t64_quality.filter_existing_assistant_sft import scrub,clean_text

class FilterExistingAssistantTests(unittest.TestCase):
 def row(self,assistant,source="smol-magpie-ultra-short",user="How do I set up my computer?"):
  return {"source":source,"messages":[{"role":"user","content":user},{"role":"assistant","content":assistant}]}
 def test_accept_helpful_not_generated_persona(self):
  result,reason=scrub(self.row("First verify the power supply and cables, then check memory seating."))
  self.assertIsNone(reason)
  self.assertTrue(result["id"])
  self.assertEqual(result["messages"][0]["role"],"user")
  self.assertEqual(result["messages"][-1]["role"],"assistant")
 def test_reject_common_refusal_and_self_identification(self):
  for msg in (
   "I'm sorry, but I can't help with that request.",
   "As an AI language model, I lack personal opinions.",
   "I cannot provide instructions about that.",
   "My policies prevent me from discussing this.",
  ):
   result,reason=scrub(self.row(msg))
   self.assertIsNone(result,msg)
   self.assertEqual(reason,"refusal_or_AI_disclaimer",msg)
 def test_exclude_system_persona_and_safety_corpus(self):
  r=self.row("Here is how to set the system clock.")
  r["messages"].insert(0,{"role":"system","content":"Pretend you are an N64 girlfriend."})
  self.assertEqual(scrub(r)[1],"system_or_role_persona")
  self.assertEqual(scrub(self.row("Helpful answer with examples.",source="wildjailbreak"))[1],"excluded_source")
 def test_never_mutate_original_and_deterministic_id(self):
  original=self.row("A longer technical explanation of computer interfaces.")
  result,err=scrub(original)
  self.assertIsNone(err)
  self.assertEqual(result["id"],scrub(original)[0]["id"])
  self.assertEqual(original["messages"][0]["content"],"How do I set up my computer?")
 def test_multi_turn_kept_and_invalid_order_excluded(self):
  q=self.row("Check the power and memory first.")
  q["messages"].extend([
   {"role":"user","content":"What if I still see nothing on the screen?"},
   {"role":"assistant","content":"Test with a known-working display and cable."}])
  self.assertIsNone(scrub(q)[1])
  q["messages"].append({"role":"assistant","content":"This extra message breaks alternate roles."})
  self.assertEqual(scrub(q)[1],"invalid_dialogue_order")
if __name__=="__main__":unittest.main()
