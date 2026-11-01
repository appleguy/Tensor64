"""C1 complete official post-trained HF vs official GGUF tokenizer parity on WRX80.

Vocab-only CLI. CUDA inaccessible. No model inference, training, or GPU admission.
Read-only input; output create-only private receipt with no prompt text.
"""
from pathlib import Path
import subprocess,json,os,hashlib,time,ast
root=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101")
model=Path(r"F:\Tensor64-TeacherModels\LFM2.5-8B-A1B-POST-Q4_K_M-49c14831\LFM2.5-8B-A1B-Q4_K_M.gguf")
exe=Path(r"E:\z-tools\llama-b11716-win-cuda12\bin\llama-tokenize.exe")
inp=root/"PREFIXES.jsonl"
manifest=json.loads((root/"MANIFEST.json").read_text())
actual=hashlib.sha256(inp.read_bytes()).hexdigest()
if actual!=manifest["prefix_jsonl_sha256"] or actual!="0deb2a38fa46ef7f914ffd35e9fb260b644232a7abeb742d20262a2b1d99775b":
 raise ValueError("canonical C1 HF prefix payload drift")
rows=[json.loads(s) for s in inp.read_text(encoding="utf8").splitlines() if s.strip()]
if len(rows)!=26:raise ValueError("C1 request count not 26")
env=os.environ.copy()
env.update({"CUDA_VISIBLE_DEVICES":"-1","GGML_CUDA_VISIBLE_DEVICES":"-1","LLAMA_ARG_N_GPU_LAYERS":"0"})
details=[]
start=time.monotonic()
for idx,row in enumerate(rows):
 path=root/"TOKENIZE_INPUT.txt"
 path.write_bytes(row["text"].encode("utf8"))
 argv=[str(exe),"-m",str(model),"-f",str(path),"--ids","--no-bos","-ngl","0"]
 res=subprocess.run(argv,env=env,capture_output=True,timeout=20)
 if res.returncode:
  raise RuntimeError("GGUF vocabulary-only tokenize failed at row "+str(idx)+" exit="+str(res.returncode))
 observed=ast.literal_eval(res.stdout.decode("utf8","strict").strip())
 expected=row["ids"]
 if not isinstance(observed,list) or any(not isinstance(x,int) for x in observed):
  raise ValueError("invalid GGUF tokenizer output")
 first=next((i for i in range(min(len(expected),len(observed))) if expected[i]!=observed[i]),None)
 if first is None and len(expected)!=len(observed):first=min(len(expected),len(observed))
 details.append({"sample_id":row["sample_id"],"canonical_HF_input_id_count":len(expected),
                 "official_GGUF_input_id_count":len(observed),"exact_ids_match":observed==expected,
                 "first_mismatch_index":first,
                 "canonical_HF_id_sequence_sha256":hashlib.sha256(json.dumps(expected,separators=(',',':')).encode()).hexdigest(),
                 "official_GGUF_id_sequence_sha256":hashlib.sha256(json.dumps(observed,separators=(',',':')).encode()).hexdigest()})
receipt={"schema":"tensor64-posttrained-LFM-C1-native-gguf-hf-parity-v1","checkpoint_type":"official post-trained Q4_K_M","GGUF_repo":"LiquidAI/LFM2.5-8B-A1B-GGUF","GGUF_revision":"49c14831707011e64d70b2ebd8462ba08d608434","GGUF_file_sha256":"4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0","official_HF_tokenizer_sha256":"695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41","C1_immutable_source_manifest_sha256":manifest["source_immutable_c1_manifest_sha256"],"source_prefixes_jsonl_sha256":actual,"source_rows":len(details),"exact_equal":sum(x["exact_ids_match"] for x in details),"mismatch_count":sum(not x["exact_ids_match"] for x in details),"seconds":round(time.monotonic()-start,3),"no_GPU_model_load":True,"no_inference":True,"tokenizer_tool":"llama-tokenize b11716 --no-bos --ids --ngl 0 CUDA_VISIBLE_DEVICES=-1","samples":details}
out=root/"PARITY_RECEIPT.json"
with out.open("x",encoding="utf8") as f:json.dump(receipt,f,indent=2)
if json.loads(out.read_text())!=receipt:raise IOError("readback mismatch")
print(json.dumps({"source_rows":receipt["source_rows"],"exact_match":receipt["exact_equal"],"mismatch":receipt["mismatch_count"],"seconds":receipt["seconds"],"receipt_sha256":hashlib.sha256(out.read_bytes()).hexdigest(),"first_mismatches":[{"id":x["sample_id"],"index":x["first_mismatch_index"]} for x in details if not x["exact_ids_match"]][:8]}))
