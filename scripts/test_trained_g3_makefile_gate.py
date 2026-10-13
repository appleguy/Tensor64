"""Build-only fail-closed Makefile tests, no ROM or SC64 access."""
from pathlib import Path
import os,shutil,subprocess,unittest
ROOT=Path(__file__).resolve().parents[1]
N64=Path.home()/".local/share/n64-toolchain"
class N64TrainedG3MakeGate(unittest.TestCase):
 def runmake(self,extras:dict[str,str]):
  if not shutil.which("make") or not (N64/"include/n64.mk").exists():
   self.skipTest("N64 toolchain unavailable")
  args=["make","--no-print-directory","-C",str(ROOT/"benchmarks/n64"),"-n",
        "MODEL_HARDWARE_TELEMETRY=1","MODEL_GROUPED_STREAM_PROBE=1",
        *[f"{k}={v}" for k,v in extras.items()],"tensor64_bench.z64"]
  env=dict(os.environ,N64_INST=str(N64))
  return subprocess.run(args,env=env,capture_output=True,text=True)
 def test_trained_requires_256kv_mode(self):
  r=self.runmake({"MODEL_GROUPED_TRAINED_I4":"1"})
  self.assertNotEqual(r.returncode,0)
  self.assertIn("requires 256 hot KV",r.stderr)
 def test_trained_requires_real_rsp_overlap(self):
  r=self.runmake({"MODEL_GROUPED_TRAINED_I4":"1","MODEL_GROUPED_MEM256":"1"})
  self.assertNotEqual(r.returncode,0)
  self.assertIn("production RSP INT4 overlap",r.stderr)
 def test_trained_requires_private_asset_and_hash(self):
  base={"MODEL_GROUPED_TRAINED_I4":"1","MODEL_GROUPED_MEM256":"1","MODEL_GROUPED_I4_PI":"1"}
  r=self.runmake(base)
  self.assertNotEqual(r.returncode,0)
  self.assertIn("private learned",r.stderr)
  r=self.runmake(dict(base,MODEL_GROUPED_TRAINED_ASSET_PATH="/private/not-existing.bin"))
  self.assertNotEqual(r.returncode,0)
  self.assertIn("bundle manifest",r.stderr)
  r=self.runmake(dict(base,
       MODEL_GROUPED_TRAINED_ASSET_PATH="/private/not-existing.bin",
       MODEL_GROUPED_TRAINED_MANIFEST_PATH="/private/not-existing.json"))
  self.assertNotEqual(r.returncode,0)
  self.assertIn("expected SHA-256",r.stderr)
 def test_default_synthetic_source_remains_unchanged(self):
  content=(ROOT/"benchmarks/n64/Makefile").read_text()
  self.assertIn("MODEL_GROUPED_TRAINED_I4 ?= 0",content)
  self.assertIn("$(CODESIGN_EXPERT_ASSET): gen_pi_payload.py $(BUILD_CONFIG_STAMP)",content)
  self.assertIn("$(BUILD_DIR)/g3_int4_tile_decode.o",content)
if __name__=="__main__":unittest.main()
