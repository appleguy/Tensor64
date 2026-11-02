"""No-GPU/ no-source-data regression fixtures for matched-generation analysis."""
import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from audit import EXPECTED,HOLDER,GPU2,PROMPT_SHA,compare,repetition_rate,audit_model

def example():
 panel=[{"id":f"p{i:02d}","text":f"public artificial prompt {i}"} for i in range(20)]
 data={}
 for name in ("CE","KD","BASE8K"):
  inputs=[]
  for i,p in enumerate(panel):
   for condition in ("greedy","temperature_0.7"):
    tokens=[1,2,3,4]*8 if name!="BASE8K" else list(range(1,33))
    if name=="BASE8K" and i==0:tokens=[1,2,3,0]
    inputs.append({"prompt_id":p["id"],"prompt":p["text"],"condition":condition,"seed":339000+i,
                   "token_ids":tokens,"text":"synthetic UTF-8 ☕","ended_eos":tokens[-1]==0})
  data[name]={"arm":name,"label":"UNCLEAN","max_new_tokens":128,"temperature":.7,
              "prompt_format":"raw prompt text; no chat template","prompt_rubric_sha256":PROMPT_SHA,
              "checkpoint_sha256":EXPECTED[name]["checkpoint_sha"],
              "tokenizer_sha256":EXPECTED[name]["tokenizer_sha"],
              "top_k":None,"top_p":None,"results":inputs}
 return panel,data

class Original8KSourceVerifiedAnalysisTests(unittest.TestCase):
 def test_4gram_exact_definition(self):
  self.assertEqual(repetition_rate([1,2,3]),0.)
  self.assertEqual(repetition_rate([1,2,3,4]),0.)
  self.assertAlmostEqual(repetition_rate([1,2,3,4,1,2,3,4]),.2)
 def test_full_matching_synthetic_panel(self):
  panel,d=example()
  ex={"holder":HOLDER,"gpu_uuid":GPU2,"exit_code":0,"output_count":40,
      "output_sha256":"c"*64,"lease_release_sha256":"f"*64}
  r=compare(panel,d["CE"],d["KD"],d["BASE8K"],{"BASE8K":"c"*64,"CE":"a"*64,"KD":"b"*64},ex)
  self.assertTrue(r["neither_tokenizer_causal_nor_training_exposure_matched"])
  self.assertTrue(r["no_raw_prompt_or_generated_text_emitted"])
  self.assertNotIn("synthetic UTF",str(r))
  self.assertNotIn("p00",str(r))
  self.assertEqual(r["summary"]["BASE8K"]["greedy"]["severe_4gram_repetition"],0)
  self.assertEqual(r["summary"]["CE"]["greedy"]["severe_4gram_repetition"],20)
  self.assertEqual(r["summary"]["BASE8K"]["greedy"]["native_eos"],1)
  self.assertEqual(r["paired_cases"]["BASE8K_vs_CE"]["greedy"]["8K_nonsevere_where_16K_severe"],20)
 def test_wrong_checkpoint_tokenizer_and_seed_denied(self):
  panel,d=example();p={x["id"]:(x["text"],i) for i,x in enumerate(panel)}
  for arm,key,badvalue in (("BASE8K","tokenizer_sha256","bad"),("CE","checkpoint_sha256","bad")):
   x=copy.deepcopy(d[arm]);x[key]=badvalue
   with self.assertRaises(ValueError):audit_model(arm,x,p)
  x=copy.deepcopy(d["BASE8K"]);x["results"][0]["seed"]=42
  with self.assertRaises(ValueError):audit_model("BASE8K",x,p)
  x=copy.deepcopy(d["BASE8K"]);x["results"][0]["token_ids"]=[8192,1,2,3]
  with self.assertRaises(ValueError):audit_model("BASE8K",x,p)
  x=copy.deepcopy(d["BASE8K"]);x["results"][0]["token_ids"]=[True,1,2,3]
  with self.assertRaises(ValueError):audit_model("BASE8K",x,p)
 def test_missing_output_and_held_lease_denied(self):
  panel,d=example();shas={"BASE8K":"c"*64,"CE":"a"*64,"KD":"b"*64}
  ex={"holder":HOLDER,"gpu_uuid":GPU2,"exit_code":0,"output_count":40,
      "output_sha256":"c"*64,"lease_release_sha256":"f"*64}
  for attr,bad in (("lease_release_sha256",None),("output_count",39),("exit_code",1),("gpu_uuid","wrong"),("output_sha256","wrong")):
   e=dict(ex);e[attr]=bad
   with self.assertRaises(ValueError):compare(panel,d["CE"],d["KD"],d["BASE8K"],shas,e)
  x=copy.deepcopy(d["BASE8K"]);x["results"].pop()
  with self.assertRaises(ValueError):compare(panel,d["CE"],d["KD"],x,shas,ex)
if __name__=="__main__":unittest.main()
