"""Independent no-dependency readback of synthetic original LFM2 probability tests."""
import argparse,hashlib,json
from pathlib import Path
EXPECTED="69a30cca60e4bc4afc10c831eff9afaf6a2ca73d885e07e4b9885fc6170f678f"
MAP_SHA="ebcf4772daf340c6f1715fdd2fa6804625d4ab4a913b233c68ab474fe12a2ec4"
PLAN_SHA="38f3d9df68ddd067a09f034371d125e11a7c0213d6ff6e086acd6b93e3bac244"
def run():
 ap=argparse.ArgumentParser()
 ap.add_argument("--input",type=Path,required=True)
 a=ap.parse_args()
 if hashlib.sha256(a.input.read_bytes()).hexdigest()!=EXPECTED:
  raise ValueError("Numerical test source SHA changed")
 v=json.loads(a.input.read_text(encoding="utf8"))
 if (v["source_map_sha256"]!=MAP_SHA or v["frozen_plan_sha256"]!=PLAN_SHA or
     v["model_weights_used"] or v["teacher_logits_used"] or v["GPU_used"] or
     v["student_training_authorized"] or v["case_count"]!=13 or
     v["full_source_softmax_before_any_topK"] is not True):
  raise ValueError("Original proof scope/number changed")
 if len(v["cases"])!=13:
  raise ValueError("Case coverage mismatch")
 for name,r in v["cases"].items():
  if (r["full_classes"]!=65536 or r["target_classes_including_residual"]!=16385 or
      r["student_PAD1_mass"]!=0 or
      abs(r["source_sum"]-1)>2e-12 or
      abs(r["output_sum"]-1)>2e-12 or
      r["max_independent_abs_error"]>1e-11):
   raise ValueError("Mass conservation/row domain changed: "+name)
 for name,key in (("EOS7_mass","UltraEOS0_mass"),
                  ("native_PAD0_residual","explicit_residual_mass"),
                  ("orphan_residual","explicit_residual_mass")):
  if v["cases"][name][key]<.999:
   raise ValueError("Special/source residual contract failed: "+name)
 print("OLDER_LFM2_SYNTHETIC_PROJECTION_INDEPENDENT_OK",json.dumps({
  "input_sha256":EXPECTED,"cases":13,
  "max_source_output_mass_error":max(abs(x["output_sum"]-1) for x in v["cases"].values()),
  "max_independent_projection_error":max(x["max_independent_abs_error"] for x in v["cases"].values()),
  "gpu_used":False,"teacher_model_weights_loaded":False},sort_keys=True))
if __name__=="__main__":run()
