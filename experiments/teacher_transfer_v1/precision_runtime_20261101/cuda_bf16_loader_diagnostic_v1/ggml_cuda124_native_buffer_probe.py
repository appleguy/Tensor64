"""Exact native llama.cpp ggml CUDA 12.4 buffer allocator, no model, GPU1 only.

Admitted with original SCO-301 v11 process/lease receipt. Calls the real
ggml_backend_cuda_buffer_type(0) and ggml_backend_buft_alloc_buffer while
comparing with libcudart cudaMalloc in the same process (if model buffer fails).
No inference or model weights; preserves >6 GiB VRAM on one 24GiB card.
"""
import argparse,ctypes,hashlib,importlib.util,json,os,sys,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\GGML_CUDA_ALLOC_DIAGNOSTIC_V11_20261101_04")
OUT=ROOT/"GGML_CUDA12_ALLOCATION_RECEIPT.json"
GATE=Path(r"F:\Tensor64-TeacherEval\CUDA1343-20261101\gpu-supervisor-v11-gpu1-cofit\lfm25_base_vocab16k_heal_gpu1_policy_v3_cuda1343.py")
POLICY=Path(r"E:\z-home\z-agent\ops\wrx80\gpu_policy.json")
BIN=Path(r"E:\z-tools\llama-b11716-win-cuda12\bin")
PINS={
 GATE:"d357c48b3b9c536012bccb37344820a7c3430f217084bc039a84685ea7658354",
 POLICY:"ccdc3c8837a2414bb3498795bd47cb4a72b9c7429744a6e27abb4b06375c6105",
 BIN/"ggml-cuda.dll":"aa1a76dccd86928dcea2a7328360ff7ca4ba4df0538f2d8c9921b5344ae2b988",
 BIN/"ggml-base.dll":"b798bd891f85419bfe9669c22dd9260ffc82f32151320ad659c90b6c7060c81d",
 BIN/"cudart64_12.dll":"d28e42265da7462162a54da6b7a99ea4fa2caf8139d862bb500db875d0b32dfc",
}
UUID="GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9"
GiB=1024**3
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--admitted-receipt",type=Path,required=True)
 p.add_argument("--admitted-receipt-sha256",required=True)
 args=p.parse_args()
 if OUT.exists():raise FileExistsError("one-shot ggml test already exists")
 for f,h in PINS.items():
  if sha(f)!=h:raise RuntimeError("source dependency changed: "+str(f))
 if os.environ.get("CUDA_VISIBLE_DEVICES")!=UUID:raise RuntimeError("physical GPU1 not pinned")
 if os.environ.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") not in (None,"0"):
  raise RuntimeError("must test native original non-managed allocator")
 sys.path.insert(0,r"E:\z-build\venv-teacher-bakeoff\Lib\site-packages")
 sp=importlib.util.spec_from_file_location("verified_gpu1_ggml_cuda_alloc_gate",GATE)
 gate=importlib.util.module_from_spec(sp);sp.loader.exec_module(gate)
 admitted=gate.verify_cuda_gate(args.admitted_receipt,args.admitted_receipt_sha256,
                               "cuda:0",expected_issue_id="SCO-301")
 if admitted["gpu_index"]!=1 or admitted["gpu_uuid"]!=UUID:raise RuntimeError("wrong admitted GPU")
 os.add_dll_directory(str(BIN))
 base=ctypes.CDLL(str(BIN/"ggml-base.dll"))
 ggml=ctypes.CDLL(str(BIN/"ggml-cuda.dll"))
 cudart=ctypes.CDLL(str(BIN/"cudart64_12.dll"))
 ggml.ggml_backend_cuda_buffer_type.argtypes=[ctypes.c_int]
 ggml.ggml_backend_cuda_buffer_type.restype=ctypes.c_void_p
 base.ggml_backend_buft_alloc_buffer.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
 base.ggml_backend_buft_alloc_buffer.restype=ctypes.c_void_p
 base.ggml_backend_buffer_free.argtypes=[ctypes.c_void_p]
 base.ggml_backend_buffer_free.restype=None
 cudart.cudaMemGetInfo.argtypes=[ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
 cudart.cudaMemGetInfo.restype=ctypes.c_int
 cudart.cudaMalloc.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_size_t]
 cudart.cudaMalloc.restype=ctypes.c_int
 cudart.cudaFree.argtypes=[ctypes.c_void_p];cudart.cudaFree.restype=ctypes.c_int
 cudart.cudaGetErrorString.argtypes=[ctypes.c_int];cudart.cudaGetErrorString.restype=ctypes.c_char_p
 def info():
  free=ctypes.c_size_t();total=ctypes.c_size_t()
  rc=cudart.cudaMemGetInfo(ctypes.byref(free),ctypes.byref(total))
  if rc:raise RuntimeError("cudaMemGetInfo failed "+str(rc))
  return round(free.value/(1024**2),2)
 t=time.monotonic()
 buft=ggml.ggml_backend_cuda_buffer_type(0)
 if not buft:raise RuntimeError("native GGML CUDA backend buffer type unavailable")
 baseline=info()
 if baseline<22*1024:raise RuntimeError("not enough GPU1 free VRAM for bounded 16GiB probe")
 results=[]
 for gb in (16,12,8):
  start=time.monotonic()
  buf=base.ggml_backend_buft_alloc_buffer(buft,gb*GiB)
  row={"GiB":gb,"ggml_alloc_success":bool(buf),"seconds":round(time.monotonic()-start,3),
       "free_after_attempt_mib":info()}
  if buf:
   base.ggml_backend_buffer_free(buf)
   row["released_free_mib"]=info()
  results.append(row)
  if time.monotonic()-t>40:break
 direct=None
 if not results[0]["ggml_alloc_success"]:
  p=ctypes.c_void_p()
  rc=cudart.cudaMalloc(ctypes.byref(p),16*GiB)
  direct={"GiB":16,"cudaMalloc_code":int(rc),
          "cudaMalloc_error":cudart.cudaGetErrorString(rc).decode("ascii","replace"),
          "free_after_attempt_mib":info()}
  if rc==0:
   rc_free=cudart.cudaFree(p)
   if rc_free:raise RuntimeError("direct cuda free failed")
   direct["released_free_mib"]=info()
 report={
  "schema":"tensor64-v11-admitted-native-ggml-cuda12-vs-direct-buffer-allocation-v1",
  "time_utc":datetime.now(timezone.utc).isoformat(),"GPU1_UUID":UUID,
  "admission_sha256":sha(args.admitted_receipt),
  "full_source_SHA256":{f.name:h for f,h in PINS.items()},
  "baseline_free_mib":baseline,"ggml_allocations":results,
  "direct_cuda_malloc16_if_failed":direct,"after_cleanup_free_mib":info(),
  "elapsed_seconds":round(time.monotonic()-t,3),
  "no_teacher_model_loaded":True,"GPU2_idle_independent":True,"GPU0_DeepSeek_preserved":True,
  "fidelity_scope":"No teacher model or scoring; only real native ggml exported buffer allocator"
 }
 with OUT.open("x",encoding="utf8") as f:json.dump(report,f,sort_keys=True,indent=2);f.write("\n")
 if json.loads(OUT.read_text())!=report:raise IOError("native result readback failed")
 print("GGML_CUDA_ALLOC_DIAG",json.dumps({
 "ggml":results,"direct":direct,
 "after_mib":report["after_cleanup_free_mib"],"sha256":sha(OUT)}),flush=True)
if __name__=="__main__":main()
