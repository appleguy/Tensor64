"""One-shot admitted GPU1 cudaMalloc shape diagnostic, CUDA runtime 12.9.

Runs only as a direct SCO-301 v11 supervisor child with a verified authentic
lease/UUID. Does not load any model or modify the CUDA driver/Maya. A 16-GiB
maximum allocation deliberately preserves >6-GiB VRAM headroom at baseline.
"""
import argparse,ctypes,hashlib,importlib.util,json,os,sys,time
from pathlib import Path
from datetime import datetime,timezone

ROOT=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\CUDA_ALLOC_DIAGNOSTIC_V11_20261101_03_MANAGED_DIRECT")
OUT=ROOT/"CUDA12_ALLOC_SHAPE_RECEIPT.json"
GATE=Path(r"F:\Tensor64-TeacherEval\CUDA1343-20261101\gpu-supervisor-v11-gpu1-cofit\lfm25_base_vocab16k_heal_gpu1_policy_v3_cuda1343.py")
GATE_SHA="d357c48b3b9c536012bccb37344820a7c3430f217084bc039a84685ea7658354"
POLICY=Path(r"E:\z-home\z-agent\ops\wrx80\gpu_policy.json")
POLICY_SHA="ccdc3c8837a2414bb3498795bd47cb4a72b9c7429744a6e27abb4b06375c6105"
DLL=Path(r"E:\z-tools\llama-b11716-win-cuda12\bin\cudart64_12.dll")
DLL_SHA="d28e42265da7462162a54da6b7a99ea4fa2caf8139d862bb500db875d0b32dfc"
UUID="GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9"
GIB=1024**3
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--admitted-receipt",type=Path,required=True)
    p.add_argument("--admitted-receipt-sha256",required=True)
    args=p.parse_args()
    if OUT.exists():raise FileExistsError("one-shot receipt already exists")
    for path,check in ((GATE,GATE_SHA),(POLICY,POLICY_SHA),(DLL,DLL_SHA)):
        if sha(path)!=check:raise RuntimeError("policy or runtime source has changed: "+str(path))
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=UUID:raise RuntimeError("wrong physical GPU visible")
    sys.path.insert(0,r"E:\z-build\venv-teacher-bakeoff\Lib\site-packages")
    sp=importlib.util.spec_from_file_location("verified_gpu1_inprocess_gate_cuda_malloc",GATE)
    gate=importlib.util.module_from_spec(sp);sp.loader.exec_module(gate)
    granted=gate.verify_cuda_gate(args.admitted_receipt,args.admitted_receipt_sha256,
                                  "cuda:0",expected_issue_id="SCO-301")
    if granted["gpu_index"]!=1 or granted["gpu_uuid"]!=UUID:
        raise RuntimeError("admission GPU does not match")
    cd=ctypes.CDLL(str(DLL))
    cd.cudaSetDevice.argtypes=[ctypes.c_int];cd.cudaSetDevice.restype=ctypes.c_int
    cd.cudaMemGetInfo.argtypes=[ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)];cd.cudaMemGetInfo.restype=ctypes.c_int
    cd.cudaMallocManaged.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_size_t,ctypes.c_uint];cd.cudaMallocManaged.restype=ctypes.c_int
    cd.cudaFree.argtypes=[ctypes.c_void_p];cd.cudaFree.restype=ctypes.c_int
    cd.cudaMemset.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_size_t];cd.cudaMemset.restype=ctypes.c_int
    cd.cudaDeviceSynchronize.argtypes=[];cd.cudaDeviceSynchronize.restype=ctypes.c_int
    cd.cudaGetErrorString.argtypes=[ctypes.c_int];cd.cudaGetErrorString.restype=ctypes.c_char_p
    def error(rc):
        return cd.cudaGetErrorString(rc).decode("ascii","replace") if rc else "cudaSuccess"
    def info():
        free=ctypes.c_size_t();total=ctypes.c_size_t()
        rc=cd.cudaMemGetInfo(ctypes.byref(free),ctypes.byref(total))
        if rc:raise RuntimeError("cudaMemGetInfo: "+error(rc))
        return {"free_mib":round(free.value/1048576,2),"total_mib":round(total.value/1048576,2)}
    rc=cd.cudaSetDevice(0)
    if rc:raise RuntimeError("cudaSetDevice failed: "+error(rc))
    baseline=info()
    if baseline["free_mib"]<22*1024:
        raise RuntimeError("GPU1 needs >22GiB free before allocation-shape diagnosis")
    rows=[];t=time.monotonic()
    for gb in (16,12,8):
        x=ctypes.c_void_p()
        start=time.monotonic()
        rc=cd.cudaMallocManaged(ctypes.byref(x),gb*GIB,1)
        row={"kind":"single_cudaMallocManaged","GiB":gb,"code":int(rc),
             "error":error(rc),"elapsed_s":round(time.monotonic()-start,3),
             "available_before_mib":baseline["free_mib"]}
        if rc==0:
            touch=cd.cudaMemset(x,0xA5,4096)
            row["first_page_memset_code"]=int(touch)
            row["free_during_mib"]=info()["free_mib"]
            rc_free=cd.cudaFree(x)
            row["cudaFree_code"]=int(rc_free)
            if rc_free:raise RuntimeError("single allocation CUDA free failed")
            if touch:raise RuntimeError("single allocation CUDA memset failed")
        rows.append(row)
        # Stop probing bigger than safe resource and never run the same size twice.
        if time.monotonic()-t>40:break
    contiguous_pass=any(r["GiB"]==16 and r["code"]==0 for r in rows)
    chunks=[]
    if not contiguous_pass:
        allocated=[]
        try:
            for i in range(16):
                if time.monotonic()-t>50:break
                x=ctypes.c_void_p()
                rc=cd.cudaMallocManaged(ctypes.byref(x),1*GIB,1)
                chunks.append({"part":i,"GiB":1,"code":int(rc),"error":error(rc)})
                if rc:break
                allocated.append(x)
                touch=cd.cudaMemset(x,0xA5,4096)
                if touch:raise RuntimeError("chunk cudaMemset failed "+error(touch))
            if allocated:
                rc_sync=cd.cudaDeviceSynchronize()
                if rc_sync:raise RuntimeError("chunk sync "+error(rc_sync))
            chunk_free=info()
        finally:
            free_errors=[cd.cudaFree(x) for x in allocated]
            if any(free_errors):raise RuntimeError("chunk cleanup failed: "+str(free_errors))
    else:
        chunk_free=None
    result={
      "schema":"tensor64-cuda12.9-native-GPU1-managed-single-vs-chunk-allocation-v1",
      "time_utc":datetime.now(timezone.utc).isoformat(),
      "GPU_UUID":UUID,"admission_receipt_sha256":sha(args.admitted_receipt),
      "policy_sha256":POLICY_SHA,"runtime_dll_sha256":DLL_SHA,
      "baseline":baseline,"single_trials":rows,
      "chunks_1GiB":chunks,"chunks_16GiB_success":len(chunks)==16 and all(z["code"]==0 for z in chunks),
      "chunks_during":chunk_free,"after_all_cleanup":info(),
      "elapsed_s":round(time.monotonic()-t,3),
      "model_loaded":False,"GPU2_used":False,"DeepSeek_GPU0_preserved":True,
      "scope":"only CUDA12 cudaMallocManaged allocation shape, no conclusion on WDDM causality or GGUF correctness",
    }
    with OUT.open("x",encoding="utf8") as f:json.dump(result,f,sort_keys=True,indent=2);f.write("\n")
    if json.loads(OUT.read_text())!=result:raise IOError("result readback changed")
    print("CUDA12_ALLOCATION_SHAPE_COMPLETED",json.dumps({
      "single_trials":rows,
      "chunks_completed":len(chunks),"chunks_16GiB_success":result["chunks_16GiB_success"],
      "baseline":baseline,"after_cleanup":result["after_all_cleanup"],
      "receipt_sha256":sha(OUT)}),flush=True)
if __name__=="__main__":main()
