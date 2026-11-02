"""One-shot official public LFM2-24B Q4_K_M GGUF staging on authorized WRX.

No model load/inference/paid API/source-data use, no GPU lease.
Download byte SHA-verified public GGUF from pinned revision; create-only receipt.
"""
from __future__ import annotations
import argparse,hashlib,json,os
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download

REPO="LiquidAI/LFM2-24B-A2B-GGUF"
REVISION="6247d03b87c27c05a258feb5acdfb4d5efbf0bd8"
FILE="LFM2-24B-A2B-Q4_K_M.gguf"
EXPECTED_SIZE=14415473952
EXPECTED_SHA="eb4d2d4d4e61b795726c2f526c4434ca6bc725ad7a783691b58681f025cf58f2"
TARGET=Path(r"F:\Tensor64-TeacherModels\LFM2-24B-A2B-OLD-OFFICIAL-Q4_K_M-6247d03b")

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""):
            h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--metadata-only",action="store_true")
    args=ap.parse_args()
    api=HfApi()
    info=api.model_info(REPO,revision=REVISION,files_metadata=True,token=False)
    if info.sha!=REVISION:
        raise RuntimeError("Public source revision not pinned")
    entries=[x for x in info.siblings if x.rfilename==FILE]
    if len(entries)!=1 or entries[0].size!=EXPECTED_SIZE:
        raise RuntimeError("Public source size not exactly pinned")
    observed=entries[0].lfs.sha256 if entries[0].lfs else None
    if observed!=EXPECTED_SHA:
        raise RuntimeError("Official published LFS SHA changed")
    print("PUBLIC_GGUF_SOURCE_VERIFIED",json.dumps({
        "repo":REPO,"commit":REVISION,"filename":FILE,
        "expected_bytes":EXPECTED_SIZE,"expected_sha256":EXPECTED_SHA,
        "no_model_loaded":True,"public_no_paid_service":True},sort_keys=True),flush=True)
    if args.metadata_only:return
    if TARGET.exists():
        raise FileExistsError("Do not overwrite/restart prior staged model folder")
    TARGET.mkdir(parents=True)
    path=Path(hf_hub_download(REPO,filename=FILE,revision=REVISION,
         local_dir=str(TARGET),token=False))
    if path.stat().st_size!=EXPECTED_SIZE:
        raise RuntimeError("Source file length differs")
    actual=sha(path)
    if actual!=EXPECTED_SHA:
        raise RuntimeError("Downloaded original public GGUF SHA mismatch")
    receipt=TARGET/"VERIFIED_PUBLIC_SOURCE.json"
    summary={
       "schema":"tensor64-lfm2-24b-official-gguf-q4km-staged-v1",
       "source_repo":REPO,"source_revision":REVISION,"source_file":FILE,
       "file_sha256":actual,"bytes":EXPECTED_SIZE,"host":"WRX80",
       "public_weights_only":True,"model_inference_qualified":False,
       "model_quality_measured":False,"native_eos_unverified_with_gguf":True,
       "GPU_loaded":False,"GPU_lease_acquired":False,
       "data_role":"NO_TRAINING_DATA_READ",
       "requires_supervisor":"GPU1 per-run CAS, hardware event/PAUSE/SC64 and >=6GiB post-load VRAM",
       "retention":"Preserve public source GGUF and receipt through Nov 30 2026; no auto-delete",
    }
    with receipt.open("x",encoding="utf8") as out:
        json.dump(summary,out,indent=2,sort_keys=True)
        out.write("\n")
    if json.loads(receipt.read_text(encoding="utf8"))!=summary:
        raise RuntimeError("Public staging receipt changed on readback")
    print("LFM2_24B_Q4_STAGE_COMPLETE",json.dumps({
        "model_sha256":actual,
        "receipt_sha256":sha(receipt),
        "bytes":EXPECTED_SIZE,
        "model_inference_qualified":False},sort_keys=True),flush=True)
if __name__=="__main__": main()
