#!/usr/bin/env python3
"""Native WRX80 CUDA, persona/code-free English SFT, immutable v4 data.

Fresh 48-step canary then 2,000-step study from the SAME historical G11
initialization, with new checkpoint directories. Strict resource admission
protects inference: 16 GiB free GPU, E: 40 GiB protected, T: 13 GiB
checkpoint+reserve, no competing CUDA trainer. The script may safely be
invoked before resources are free; it will terminate without training.
No model data or persona is generated or copied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time

R = Path(r"T:\z-scratch\t64q1")
REPO = R / "repo"
CORPUS = R / "data_sft_english_ef128_disjoint_v4"
MODEL = R / "runs" / "overnight_streamed_group_sections_20261012_v4" / "study80k_G11_2groups3layers2passes_f1792" / "final.pt"
DEST = R / "runs" / "persona_free_english_sft_v4_cuda_20261013_v11"
MANIFEST_SHA = "a6f3c769fbbad19aa33ee77d3133d603df90b174f5f669a38a2c54a1dc407163"
TOKENIZER_SHA = "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"
MODEL_SHA = "972e0eee7fd2e9eac2cf3ddb4a713c622bb542fbfa9b70973400ab0163406322"
MIB = 1024 ** 2
GIB = 1024 ** 3

def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for x in iter(lambda: f.read(8 * MIB), b""):
            h.update(x)
    return h.hexdigest()

def data_audit() -> dict:
    if sys.platform != "win32":
        raise RuntimeError("model training is Windows CUDA only")
    if not CORPUS.is_dir() or CORPUS.is_symlink():
        raise RuntimeError("v4 clean corpus unavailable")
    manifest = CORPUS / "build_manifest.json"
    if sha(manifest) != MANIFEST_SHA:
        raise RuntimeError("clean SFT v4 manifest pin changed")
    a = json.loads(manifest.read_text())
    req = {
        "schema": "t64-private-document-disjoint-corpus-v2",
        "programming_dialogue_quarantine": True,
        "source_group_split_verified": True,
        "external_test_exact_prompt_disjoint": True,
        "training_tokenizer_changed": False,
        "semantic_near_dup_certified": False,
    }
    for key, value in req.items():
        if a.get(key) != value:
            raise RuntimeError(f"v4 source policy failed: {key}")
    if a["docs_by_family_split"] != {"dialogue:train": 252888, "dialogue:val": 7797}:
        raise RuntimeError("v4 train/val doc count changed")
    if a["token_counts"] != {"dialogue:train": 270420253, "dialogue:val": 8398370}:
        raise RuntimeError("v4 token counts changed")
    if a["tokenizer_sha256"] != TOKENIZER_SHA or sha(R / "data_nr" / "tokenizer" / "tokenizer.json") != TOKENIZER_SHA:
        raise RuntimeError("frozen tokenizer changed")
    if sha(MODEL) != MODEL_SHA:
        raise RuntimeError("G11 initialization checkpoint changed")
    checked = {}
    for name, record in a["files"].items():
        if Path(name).name != name:
            raise RuntimeError("unsafe source manifest entry")
        p = CORPUS / name
        if p.is_symlink() or not p.is_file() or p.stat().st_size != record["bytes"]:
            raise RuntimeError("source file absent or changed: " + name)
        digest = sha(p)
        if digest != record["sha256"]:
            raise RuntimeError("source SHA mismatch: " + name)
        checked[name] = digest
    # Locked 48-prompt fixture and post-quarantine manifest remain immutable.
    fixture = REPO / "experiments" / "t64_quality" / "eval_english_facts_128_v1.jsonl"
    # Git on native Windows core.autocrlf=true may materialize a byte-identical
    # LF-pinned evaluation JSONL as CRLF. Verify only that exact reversible
    # transformation; reject changed text, lone CR, unexpected line count.
    fixture_bytes = fixture.read_bytes()
    if b"\r" in fixture_bytes.replace(b"\r\n", b""):
        raise RuntimeError("frozen eval has unexpected carriage returns")
    normalized_fixture = fixture_bytes.replace(b"\r\n", b"\n")
    if (hashlib.sha256(normalized_fixture).hexdigest() !=
        "d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5"
        or normalized_fixture.count(b"\n") != 48):
        raise RuntimeError("frozen 48-item English/facts eval content mutated")
    return {"manifest_sha256": MANIFEST_SHA, "tokenizer_sha256": TOKENIZER_SHA,
            "checkpoint_sha256": MODEL_SHA, "verified_files": checked}

def resource_audit() -> dict:
    if subprocess.check_output(["git","-C",str(REPO),"branch","--show-current"],text=True).strip() != "main":
        raise RuntimeError("main-only checkout")
    if shutil.disk_usage(Path("E:/")).free < 40 * GIB:
        raise RuntimeError("protected E: corpus reserve below 40GiB")
    if shutil.disk_usage(R).free < 13 * GIB:
        raise RuntimeError("T: checkpoint budget 8GiB + reserve 5GiB unavailable")
    r = subprocess.check_output(["nvidia-smi","--query-gpu=memory.free,utilization.gpu","--format=csv,noheader,nounits"],
                                text=True,timeout=20).strip().splitlines()
    if len(r)!=1:
        raise RuntimeError("ambiguous CUDA GPUs")
    free,util=[int(float(x)) for x in r[0].split(",")]
    if free < 16384 or util >= 60:
        raise RuntimeError(f"GPU serving inference or otherwise allocated: {free}MiB free, {util}% util; need >=16384MiB free")
    cmd = ("Get-CimInstance Win32_Process | Where-Object {"
           "$_.Name -eq 'python.exe' -and $_.CommandLine -match "
           "'train_existing_assistant_sft_v2.py|train_t64cs.py|train_collision_aware_engram_lm_pilot.py'} | "
           "Select-Object -ExpandProperty ProcessId")
    running=subprocess.check_output(["powershell.exe","-NoProfile","-Command",cmd],text=True,timeout=30).strip()
    if running:
        raise RuntimeError("another heavy CUDA training process is active: "+running)
    return {"gpu_free_mib":free,"gpu_util_pct":util,
            "E_free_gib":round(shutil.disk_usage(Path("E:/")).free/GIB,3),
            "T_free_gib":round(shutil.disk_usage(R).free/GIB,3)}

def main() -> None:
    global DEST
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="persona_free_english_sft_v4_cuda_20261013_v11",
                        help="New create-only experiment name under the private WRX80 runs directory")
    args = parser.parse_args()
    if (not re.fullmatch(r"persona_free_english_sft_v4_cuda_20261013_v[0-9]{2}", args.run_name)
        or args.run_name.endswith(("_v10", "_v11")) and args.run_name != DEST.name):
        raise ValueError("run name must be a versioned clean SFT experiment identifier")
    DEST = R / "runs" / args.run_name
    if DEST.exists() or DEST.is_symlink():
        raise RuntimeError("create-only output root occupied, never resume/replace")
    # Reject without allocating any CUDA memory, checkpoint, or disk before audit.
    # On denied resources write only a small journal and exit safely.
    DEST.mkdir(parents=True,mode=0o700,exist_ok=False)
    with (DEST/"events.jsonl").open("x",buffering=1) as log:
        def emit(event:str,**kwargs):
            log.write(json.dumps(dict(epoch=time.time(),event=event,**kwargs),sort_keys=True)+"\n")
            print("V10",event,kwargs,flush=True)
        try:
            source=data_audit()
            git=subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip()
            resources=resource_audit()
            emit("SOURCE_GPU_ADMITTED",source=source,resource=resources,repo_commit=git,persona_training_share=0)
            for phase,steps,accum in (("canary48",48,2),("study2000",2000,4)):
                if data_audit()!=source:raise RuntimeError("source pins changed during training")
                if resource_audit()["gpu_free_mib"]<16384:raise RuntimeError("CUDA admission dropped")
                if subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip()!=git:
                    raise RuntimeError("checkout changed mid-sequence")
                output=DEST/phase
                if output.exists() or output.is_symlink():raise RuntimeError("stage already occupied")
                argv=[sys.executable,"-u",str(REPO/"experiments/t64_quality/train_existing_assistant_sft_v2.py"),
                      "--data-root",str(CORPUS),"--pretrained-checkpoint",str(MODEL),
                      "--pretrained-sha256",MODEL_SHA,"--output",str(output),
                      "--steps",str(steps),"--batch-size","8","--grad-accum",str(accum),
                      "--seq-len","128","--lr","0.0001","--qat-start-frac","0.75","--seed","1996"]
                if "--mix" in argv or "--persona" in argv:raise RuntimeError("persona training forbidden")
                env=dict(os.environ,PYTHONPATH=str(REPO),OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",TOKENIZERS_PARALLELISM="false")
                emit("STAGE_START",phase=phase,steps=steps,code_training=False)
                with (DEST/(phase+".log")).open("x") as f:
                    p=subprocess.run(argv,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT)
                if p.returncode:raise RuntimeError(f"{phase} CUDA trainer failed: {p.returncode}")
                rec=json.loads((output/"receipt.json").read_text())
                if not (rec.get("state")=="COMPLETE" and rec.get("steps_target")==steps
                    and rec.get("persona_training_share")==0 and rec.get("train_persona_bin") is False
                    and rec.get("data_manifest_sha256")==MANIFEST_SHA
                    and sha(output/"final.pt")==rec.get("final_checkpoint_sha256")):
                    raise RuntimeError("fresh model receipt/checkpoint mismatch")
                emit("STAGE_VERIFIED",phase=phase,checkpoint_sha256=rec["final_checkpoint_sha256"],
                     heldout_assistant_nll=rec["final_heldout_nll"],
                     supervised_tokens=rec["train_supervised_tokens"])
            emit("SERIES_COMPLETE",all_train_source_clean_v4=True,persona_training_share=0)
        except BaseException as exc:
            emit("SERIES_HALTED",reason=repr(exc),models_started=(DEST/"canary48").exists())
            raise

if __name__=="__main__":
    main()
