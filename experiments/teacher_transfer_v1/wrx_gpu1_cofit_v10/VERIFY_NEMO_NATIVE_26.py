"""Exact post-trained Nemotron GGUF vs pinned official HF tokenizer 26 C1 contexts.

CPU vocabulary-only, CUDA hidden; no teacher weights loaded or GPU lease.
"""
from pathlib import Path
import hashlib,ast,json,os,subprocess,time
root=Path(r"F:\Tensor64-TeacherEval\C1-Nemotron-Posttrained-Parity-20261101")
model=Path(r"F:\Tensor64-TeacherModels\Nemotron35-Lightning30B-POST-IQ4NL-bartowski-f0eec226\NVIDIA-Nemotron-3.5-Lightning-30B-A3B-IQ4_NL.gguf")
meta=json.loads((root/"MANIFEST.json").read_text())
raw=(root/"PREFIXES.jsonl").read_bytes()
if hashlib.sha256(raw).hexdigest()!=meta["prefix_jsonl_sha256"]:raise RuntimeError("HF source copied incorrectly")
rows=[json.loads(s) for s in raw.splitlines() if s]
if len(rows)!=26 or not all(x["source_roundtrip"] for x in rows):raise RuntimeError("HF source roundtrip not qualified")
exe=r"E:\z-tools\llama-b11716-win-cuda12\bin\llama-tokenize.exe"
env=os.environ.copy();env.update({"CUDA_VISIBLE_DEVICES":"-1","GGML_CUDA_VISIBLE_DEVICES":"-1"})
results=[]
started=time.monotonic()
for i,row in enumerate(rows):
 p=root/"PARITY_INPUT.txt"
 p.write_bytes(row["text"].encode("utf8"))
 result=subprocess.run([exe,"-m",str(model),"-f",str(p),"--ids","--no-bos","-ngl","0"],env=env,capture_output=True,timeout=30)
 if result.returncode!=0:
  raise RuntimeError("Nemotron GGUF vocab parser did not run at row "+str(i)+": "+result.stderr.decode("utf8","replace")[-550:])
 ids=ast.literal_eval(result.stdout.decode("utf8").strip())
 mismatch=next((k for k in range(min(len(ids),len(row["ids"]))) if ids[k]!=row["ids"][k]),None)
 if mismatch is None and len(ids)!=len(row["ids"]):mismatch=min(len(ids),len(row["ids"]))
 results.append({"sample_id":row["sample_id"],"equal":ids==row["ids"],
                 "hf_tokens":len(row["ids"]),"gguf_tokens":len(ids),"first_difference":mismatch})
report={"schema":"tensor64-official-Nemotron35-posttrained-bartowski-IQ4NL-GGUF-vs-HF-C1-parity-v1",
 "HF_source_tokenizer_sha256":meta["source_teacher_tokenizer_sha256"],
 "HF_source_native_request_sha256":meta["C1_request_sha256"],
 "official_bartowski_checkpoint_sha256":"8dff96e952e119bf2abf4cbce9b31611afc66a0c7f4ad7ed423b54cf000384cc",
 "source_contexts":len(results),"exact_equal":sum(x["equal"] for x in results),
 "mismatch_count":sum(not x["equal"] for x in results),
 "wall_seconds":time.monotonic()-started,"no_GPU_model_load":True,"rows":results}
out=root/"PARITY_RECEIPT.json"
with out.open("x") as f:json.dump(report,f,indent=2)
if json.loads(out.read_text())!=report:raise IOError("receipt readback fail")
print(json.dumps({"contexts":len(results),"matches":report["exact_equal"],"mismatches":report["mismatch_count"],"time":round(report["wall_seconds"],2),"receipt_sha256":hashlib.sha256(out.read_bytes()).hexdigest(),"mismatch_indices":[r["first_difference"] for r in results if not r["equal"]][:5]}))
