from pathlib import Path
import hashlib,json,subprocess,ast,os,time
ROOT=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101")
SRC=ROOT/"PREFIXES.jsonl"
GGUF=Path(r"F:\Tensor64-TeacherModels\LFM2.5-8B-A1B-POST-Q8_0-49c14831\LFM2.5-8B-A1B-Q8_0.gguf")
OUT=ROOT/"Q8_POSTTRAINED_TOKENIZER_PARITY_001"
EXPECTED="33ab3b8ce6a964fb8ebac89360c9b3cf72c4fa418d5e4c0a94d46883124d5c02"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(16*1024*1024),b""):h.update(b)
 return h.hexdigest()
def main():
 if OUT.exists():raise FileExistsError("Q6 parity already measured")
 if sha(GGUF)!=EXPECTED:raise ValueError("official Q6 source SHA missing/mismatch")
 rows=[json.loads(s) for s in SRC.read_text().splitlines() if s.strip()]
 if len(rows)!=26:raise ValueError("native source C1 templates changed")
 OUT.mkdir()
 env=os.environ.copy()
 env.update({"CUDA_VISIBLE_DEVICES":"-1","GGML_CUDA_VISIBLE_DEVICES":"-1","OMP_NUM_THREADS":"2"})
 exe=r"E:\z-tools\llama-b11716-win-cuda12\bin\llama-tokenize.exe"
 fails=[];scored=[]
 for i,row in enumerate(rows):
  p=OUT/"INPUT.txt"
  p.write_bytes(row["text"].encode("utf8"))
  result=subprocess.run([exe,"-m",str(GGUF),"-f",str(p),"--ids","--no-bos","-ngl","0"],env=env,capture_output=True,timeout=22)
  if result.returncode!=0:raise RuntimeError("official Q6 tokenization failure")
  ids=ast.literal_eval(result.stdout.decode().strip())
  ok=(ids==row["ids"])
  if not ok:fails.append(row["sample_id"])
  scored.append({"sample_id":row["sample_id"],"native_HF_token_length":len(row["ids"]),
     "Q8_matches_posttrained_HF_IDs":ok})
 p=OUT/"RECEIPT.json"
 rec={"schema":"tensor64-official-LFMpost-Q8_0-GGUF-HF-native-C1-parity-v1",
      "official_Q8_SHA256":EXPECTED,"HF_posttrained_tokenizer_SHA256":"695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41",
      "C1_native_context_count":26,"exact_matches":sum(x["Q8_matches_posttrained_HF_IDs"] for x in scored),
      "mismatches":fails,"no_GPU_use":True,"source_role":"approved C1 teacher scoring only",
      "rows":scored}
 with p.open("x") as f:json.dump(rec,f,indent=2)
 if json.loads(p.read_text())!=rec:raise IOError("Q6 native parity receipt readback changed")
 if fails:raise ValueError("official Q6 token-ID parity not exact")
 print(json.dumps({"native_contexts":26,"exact_matches":26,
                   "receipt_sha256":sha(p),"no_GPU_use":True}))
if __name__=="__main__":main()
