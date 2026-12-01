import json,hashlib,tempfile,unittest
from pathlib import Path
import dcx

class TransportTests(unittest.TestCase):
 def test_atomic_roundtrip(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td); content=("RSP SIMD /// DMA cache line\n"*600)
   msg={"v":1,"ops":[{"path":"source/rsp.S","text":content,
        "sha256":hashlib.sha256(content.encode()).hexdigest(),
        "previous_sha256":None}]}
   req=root/"request.json";req.write_text(json.dumps(msg))
   encoded=dcx.pack(req)
   self.assertLess(len(encoded),len(content)//4)
   result=dcx.apply(root,encoded)
   self.assertTrue(result[0]["changed"])
   self.assertEqual((root/"source/rsp.S").read_text(),content)
   msg["ops"][0]["previous_sha256"]=hashlib.sha256(content.encode()).hexdigest()
   req.write_text(json.dumps(msg))
   self.assertFalse(dcx.apply(root,dcx.pack(req))[0]["changed"])
   msg["ops"][0]["previous_sha256"]="0"*64
   req.write_text(json.dumps(msg))
   with self.assertRaises(ValueError):
    dcx.apply(root,dcx.pack(req))
 def test_reject_traversal(self):
  with tempfile.TemporaryDirectory() as td:
   for path in ("../escape.txt","/tmp/escape.txt"):
    msg={"v":1,"ops":[{"path":path,"text":"x",
         "sha256":hashlib.sha256(b"x").hexdigest()}]}
    req=Path(td)/"request.json";req.write_text(json.dumps(msg))
    with self.assertRaises(ValueError):
     dcx.apply(td,dcx.pack(req))
if __name__=="__main__":unittest.main()

class RecipeTests(unittest.TestCase):
 def test_fixed_dispatch_and_reject_unknown(self):
  import subprocess
  with tempfile.TemporaryDirectory() as td:
   subprocess.run(["git","init","-q",td],check=True)
   req=Path(td)/"request.json"
   msg={"v":1,"ops":[{"op":"run","task":"status"},
                     {"op":"run","task":"diff-check"}]}
   req.write_text(json.dumps(msg))
   result=dcx.apply(td,dcx.pack(req))
   self.assertEqual([r["exit"] for r in result],[0,0])
   msg["ops"]=[{"op":"run","task":"arbitrary-shell"}]
   req.write_text(json.dumps(msg))
   with self.assertRaises(ValueError):
    dcx.apply(td,dcx.pack(req))
