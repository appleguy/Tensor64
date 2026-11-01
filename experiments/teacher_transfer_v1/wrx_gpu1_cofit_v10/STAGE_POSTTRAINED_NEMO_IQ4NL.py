from huggingface_hub import hf_hub_download
from pathlib import Path
import hashlib,json,time
ROOT=Path(r"F:\Tensor64-TeacherModels\Nemotron35-Lightning30B-POST-IQ4NL-bartowski-f0eec226")
REPO="bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF"
REV="f0eec2267ae843d9eb21ea3926ab0046da0a8628"
FILE="NVIDIA-Nemotron-3.5-Lightning-30B-A3B-IQ4_NL.gguf"
SHA="8dff96e952e119bf2abf4cbce9b31611afc66a0c7f4ad7ed423b54cf000384cc"
path=Path(hf_hub_download(repo_id=REPO,revision=REV,filename=FILE,local_dir=str(ROOT)))
h=hashlib.sha256()
with path.open("rb") as f:
 for part in iter(lambda:f.read(16*1024*1024),b""):h.update(part)
if h.hexdigest()!=SHA or not 18_000_000_000<path.stat().st_size<20_500_000_000:
 raise ValueError("posttrained Nemotron IQ4_NL source identity mismatch")
rec={"schema":"tensor64-nemotron35-official-posttrained-quant-generic-IQ4NL-source-v1",
     "repo":REPO,"revision":REV,"model":"nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 derived",
     "model_file_sha256":SHA,"model_bytes":path.stat().st_size,
     "runtime_not_yet_qualified":True,"gpu_model_loaded":False,"cloud_spend_usd":0,
     "timestamp_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
out=ROOT/"STAGED_RECEIPT.json"
with out.open("x") as f:json.dump(rec,f,indent=2)
if json.loads(out.read_text())!=rec:raise IOError("source receipt readback mismatch")
print("NEMOTRON_POSTTRAINED_QUANT_STAGED",json.dumps({"sha256":SHA,"bytes":path.stat().st_size,
        "receipt_sha256":hashlib.sha256(out.read_bytes()).hexdigest()}))
