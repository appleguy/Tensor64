#!/usr/bin/env python3
"""Native Windows, code-free SFT v5: create-only, 48-step canary only.

The initial model is the HISTORICAL mixed-data G11 checkpoint (prior
2% authored-persona exposure). SFT source itself adds no authored persona.
No 2000-step auto-promotion. Zero output directories before GPU/disk admission.
Never stop inference, agents, tape, or console work.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(r"T:\z-scratch\t64q1")
REPO = ROOT / "repo"
DATA = ROOT / "data_sft_english_ef128_disjoint_v5"
AUDIT = ROOT / "evals" / "english_facts_compiled_SFT_v5_48prompt_subsequence_20261013_v1.json"
TOKENIZER = Path(r"E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1\tokenizer.json")
CHECKPOINT = (ROOT / "runs" / "overnight_streamed_group_sections_20261012_v4"
              / "study80k_G11_2groups3layers2passes_f1792" / "final.pt")
GENERIC_TRAINER = REPO / "experiments" / "t64_quality" / "train_existing_assistant_sft_v2.py"
FIXTURE = REPO / "experiments" / "t64_quality" / "eval_english_facts_128_v1.jsonl"
MANIFEST_SHA = "807cd323a739988ed76ee2438bdf66eea0207b0a84166723bb2bb37f0b92ab70"
AUDIT_SHA = "f32150723c65e97b3fc7a5ad3c304c0a515f51b6633a57bd3adc7868cbdc5ce5"
TOKENIZER_SHA = "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"
CHECKPOINT_SHA = "972e0eee7fd2e9eac2cf3ddb4a713c622bb542fbfa9b70973400ab0163406322"
FIXTURE_SHA = "d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5"
GENERIC_TRAINER_SHA = "81b646da2d35a4e368a4fa4a4187086f396e980f18b357f74e76259e526fb7b2"
EXPECTED_TRAIN = {"dialogue:train": 252886, "dialogue:val": 7797}
EXPECTED_TOKENS = {"dialogue:train": 270419449, "dialogue:val": 8398370}
GIB = 1024**3
GPU_ADMIT_FREE_MIB = 16384
TRAINERS = ("train_existing_assistant_sft_v2.py", "train_t64cs.py",
            "train_collision_aware_engram_lm_pilot.py",
            "train_english_facts_matched_v1.py",
            "train_moe32_english_facts_qat_cuda_v1.py",
            "run_clean_english_sft_cuda_v11.py",
            "run_clean_english_sft_cuda_v12.py")


def sha(path: Path, *, source: bool = False) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        if source:
            h.update(f.read().replace(b"\r\n", b"\n"))
        else:
            for chunk in iter(lambda: f.read(4*1024*1024), b""):
                h.update(chunk)
    return h.hexdigest()


def locked_fixture_sha(path: Path) -> str:
    data = path.read_bytes()
    if b"\r" in data.replace(b"\r\n", b""):
        raise RuntimeError("Unexpected carriage return in 48-question frozen fixture")
    normalized = data.replace(b"\r\n", b"\n")
    if normalized.count(b"\n") != 48:
        raise RuntimeError("Wrong frozen fixture line count")
    return hashlib.sha256(normalized).hexdigest()


def verify_source_artifacts() -> dict:
    """Full independent SHA checks, including all six SFT v5 data files."""
    required = [(DATA/"build_manifest.json", MANIFEST_SHA),
                (AUDIT, AUDIT_SHA),
                (TOKENIZER, TOKENIZER_SHA),
                (CHECKPOINT, CHECKPOINT_SHA)]
    if any(not p.is_file() or p.is_symlink() or sha(p) != expected
           for p,expected in required):
        raise RuntimeError("Pinned SFT v5, exact-match audit, tokenizer, or G11 SHA failed")
    if sha(GENERIC_TRAINER, source=True) != GENERIC_TRAINER_SHA:
        raise RuntimeError("Historical assistant-only trainer code SHA changed")
    if locked_fixture_sha(FIXTURE) != FIXTURE_SHA:
        raise RuntimeError("Frozen 48-question evaluation fixture changed")

    manifest = json.loads((DATA/"build_manifest.json").read_text(encoding="utf-8"))
    for key,expected in {
        "schema": "t64-private-document-disjoint-corpus-v2",
        "programming_dialogue_quarantine": True,
        "source_group_split_verified": True,
        "external_test_exact_prompt_disjoint": True,
        "english_facts_eval_exact_prompt_disjoint": True,
        "semantic_near_dup_certified": False,
        "training_tokenizer_changed": False,
        "compiled_eval_exact_subsequence_removed_docs": 2,
        "compiled_eval_exact_subsequence_removed_positions": 804,
        "compiled_eval_exact_subsequence_removed_assistant_targets": 695,
        "source_compiled_sha256": "a6f3c769fbbad19aa33ee77d3133d603df90b174f5f669a38a2c54a1dc407163",
        "source_compiled_eval_exact_subsequence_audit_sha256": "8d3fe311a5a37f17b6c6d623a1b0a17516bc46004d35915ee99c759cb5c43a2e",
    }.items():
        if manifest.get(key) != expected:
            raise RuntimeError(f"SFT v5 policy mismatch: {key}")
    if manifest.get("docs_by_family_split") != EXPECTED_TRAIN:
        raise RuntimeError("SFT v5 dialogue counts changed")
    if manifest.get("token_counts") != EXPECTED_TOKENS:
        raise RuntimeError("SFT v5 token counts changed")
    if manifest.get("tokenizer_sha256") != TOKENIZER_SHA:
        raise RuntimeError("SFT v5 frozen tokenizer mismatch")
    file_hashes = {}
    if len(manifest["files"]) != 6:
        raise RuntimeError("SFT v5 expected exactly six token/mask/span files")
    for filename, info in manifest["files"].items():
        if Path(filename).name != filename or filename in (".", ".."):
            raise RuntimeError("Unsafe compiled filename")
        path = DATA/filename
        if (not path.is_file() or path.is_symlink() or
            path.stat().st_size != info["bytes"] or sha(path) != info["sha256"]):
            raise RuntimeError(f"SFT v5 compiled file changed: {filename}")
        file_hashes[filename] = info["sha256"]

    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    if (audit.get("schema") != "t64-compiled-english-facts-eval-exact-subsequence-audit-v1"
        or audit.get("corpus_type") != "sft_v5"
        or audit.get("corpus_manifest_sha256") != MANIFEST_SHA
        or audit.get("eval_fixture_sha256") != FIXTURE_SHA
        or audit.get("tokenizer_sha256") != TOKENIZER_SHA
        or audit.get("prompt_count") != 48
        or audit.get("unique_encoded_variants") != 288
        or audit.get("total_exact_hits") != 0
        or audit.get("distinct_docs_with_hits") != 0
        or audit.get("distinct_eval_ids_with_hits") != []
        or audit.get("result") != "NO_EXACT_TOKEN_SUBSEQUENCE_MATCHES"):
        raise RuntimeError("SFT v5 exact 48-question exclusion audit failed")
    scans = {(x["split"], x["family"]): x for x in audit.get("scan_targets", [])}
    if set(scans) != {("train","dialogue"), ("val","dialogue")}:
        raise RuntimeError("SFT v5 audit missing train or validation scan")
    for (split,_),row in scans.items():
        if row.get("patterns_checked") != 288 or row.get("exact_hit_count") != 0:
            raise RuntimeError("SFT v5 audit did not complete all exact prompt checks")
        key = f"dialogue:{split}"
        if row.get("positions_checked") != EXPECTED_TOKENS[key]:
            raise RuntimeError("SFT v5 audit did not cover all token positions")
        if row.get("binary_sha256") != file_hashes[f"{split}_dialogue.bin"]:
            raise RuntimeError("Audited SFT binary differs from current verified source")
    if audit.get("exact_hits"):
        raise RuntimeError("SFT v5 audit contains leaked locked prompts")
    return {
        "data_manifest_sha256": MANIFEST_SHA,
        "exclusion_audit_sha256": AUDIT_SHA,
        "frozen_fixture_sha256": FIXTURE_SHA,
        "tokenizer_sha256": TOKENIZER_SHA,
        "initial_checkpoint_sha256": CHECKPOINT_SHA,
        "historical_checkpoint_had_authored_persona": True,
        "sft_added_authored_persona": False,
        "binary_files_sha_verified": len(file_hashes),
        "exact_48_questions_in_compiled_source": 0,
        "semantic_paraphrase_disjoint_certified": False,
        "generic_trainer_sha256": GENERIC_TRAINER_SHA,
    }


def check_resources() -> tuple[dict, list[str]]:
    if sys.platform != "win32" or os.name != "nt":
        raise RuntimeError("SFT v5 canary is native-Windows-CUDA-only")
    if subprocess.check_output(["git","-C",str(REPO),"branch","--show-current"],
                               text=True,timeout=15).strip() != "main":
        raise RuntimeError("WRX80 checkout must be main")
    cache = shutil.disk_usage(Path("E:/"))
    outputs = shutil.disk_usage(ROOT)
    gpu = subprocess.check_output(
        ["nvidia-smi","--query-gpu=memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"],text=True,timeout=20).splitlines()
    if len(gpu) != 1:
        raise RuntimeError("Expected a single CUDA-capable GPU")
    free_mib, util = [int(float(x.strip())) for x in gpu[0].split(",")]
    probe = (
        "Get-CimInstance Win32_Process | Where-Object {$_.Name -eq 'python.exe'} | "
        "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    )
    result = subprocess.run(["powershell","-NoProfile","-Command",probe],
                            capture_output=True,text=True,check=True,timeout=20)
    entries = json.loads(result.stdout) if result.stdout.strip() else []
    if isinstance(entries,dict): entries = [entries]
    own = {os.getpid(),os.getppid()}
    live = []
    for p in entries:
        if int(p["ProcessId"]) in own:
            continue
        command = str(p.get("CommandLine") or "").casefold()
        if any(t.casefold() in command for t in TRAINERS):
            live.append(int(p["ProcessId"]))
    checks = {
        "gpu_free_mib":free_mib,"gpu_util_pct":util,
        "e_free_gib":round(cache.free/GIB,3),
        "t_free_gib":round(outputs.free/GIB,3),
        "competing_trainers_pids":live,
        "checkpoint_budget_gib":8,"t_reserve_gib":5,
    }
    blockers = []
    if free_mib < GPU_ADMIT_FREE_MIB:
        blockers.append(f"GPU {free_mib} MiB available, {GPU_ADMIT_FREE_MIB} MiB required")
    if util >= 60:
        blockers.append(f"GPU utilization {util}% >= protected 60%")
    if cache.free < 40*GIB:
        blockers.append("E: below protected 40 GiB corpus floor")
    if outputs.free < 13*GIB:
        blockers.append("T: lacks 8 GiB checkpoint budget + 5 GiB reserve")
    if live:
        blockers.append(f"Competing CUDA trainers exist: {live}")
    return checks, blockers


def stage_parameters(run_name: str) -> list[str]:
    if not re.fullmatch(r"persona_free_english_sft_v5_cuda_20261013_v(?:1[2-9]|[2-9][0-9])",run_name):
        raise ValueError("Run name must be a new v5-only, v12-or-higher experiment")
    return ["--data-root",str(DATA),
            "--pretrained-checkpoint",str(CHECKPOINT),
            "--pretrained-sha256",CHECKPOINT_SHA,
            "--steps","48","--batch-size","8","--grad-accum","2",
            "--seq-len","128","--lr","0.0001","--qat-start-frac","0.75",
            "--seed","1996"]


def launch(args) -> int:
    dest = ROOT / "runs" / args.run_name
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("SFT v5 output must be create-only; never resume or replace")
    stage = stage_parameters(args.run_name)
    sources = verify_source_artifacts()
    resources, blockers = check_resources()
    report = {
        "schema":"t64-native-wrx80-sft-v5-admission-v12",
        "admitted":not blockers,"blockers":blockers,
        "resources":resources,"sources":sources,
        "run_name":args.run_name,"training_started":False,
        "evaluation_gate":"Full frozen EF128 48x128 generations and human review required before 2k study",
    }
    print(json.dumps(report,sort_keys=True,indent=2),flush=True)
    if args.check_only:
        return 0 if not blockers else 2
    if blockers:
        raise RuntimeError("Refusing SFT v5 CUDA training: "+"; ".join(blockers))
    head = subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],
                                   text=True,timeout=15).strip()
    if verify_source_artifacts() != sources:
        raise RuntimeError("Sources changed after GPU admission")
    final_resources, blockers = check_resources()
    if blockers:
        raise RuntimeError("Admission changed immediately before launch: "+"; ".join(blockers))
    dest.mkdir(mode=0o700,parents=False,exist_ok=False)
    canary = dest / "canary48"
    argv = [sys.executable,"-u",str(GENERIC_TRAINER),
            *stage[:6],"--output",str(canary),*stage[6:]]
    if any("persona" in s.casefold() and s.startswith("--") for s in argv):
        raise RuntimeError("Authored-persona controls forbidden")
    events = dest/"events.jsonl"
    def emit(event,**extra):
        with events.open("a",encoding="utf-8") as f:
            f.write(json.dumps({"epoch":time.time(),"event":event,**extra},sort_keys=True)+"\n")
    emit("SOURCE_AND_RESOURCES_ADMITTED",git_head=head,sources=sources,resources=final_resources)
    env={**os.environ,"PYTHONPATH":str(REPO),"OMP_NUM_THREADS":"4",
         "MKL_NUM_THREADS":"4","TOKENIZERS_PARALLELISM":"false"}
    emit("CANARY_START",steps=48,training_persona_data=False,checkpoint_init_historical=True)
    with (dest/"canary48.log").open("x",encoding="utf-8") as log:
        outcome = subprocess.run(argv,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
    if outcome.returncode != 0:
        emit("CANARY_FAILED",exit_code=outcome.returncode)
        raise RuntimeError(f"SFT v5 canary exited with {outcome.returncode}")
    receipt = json.loads((canary/"receipt.json").read_text(encoding="utf-8"))
    if (receipt.get("state") != "COMPLETE" or receipt.get("steps_target") != 48
        or receipt.get("data_manifest_sha256") != MANIFEST_SHA
        or receipt.get("persona_training_share") != 0
        or receipt.get("train_persona_bin") is not False
        or receipt.get("init_checkpoint_sha256") != CHECKPOINT_SHA
        or sha(canary/"final.pt") != receipt.get("final_checkpoint_sha256")):
        emit("CANARY_RECEIPT_FAILED")
        raise RuntimeError("SFT v5 complete model/receipt integrity check failed")
    emit("CANARY_VERIFIED",checkpoint_sha256=receipt["final_checkpoint_sha256"],
         supervised_tokens=receipt["train_supervised_tokens"])
    print(json.dumps({"canary_verified":True,"final_checkpoint_sha256":receipt["final_checkpoint_sha256"],
                      "further_training_admitted":False},sort_keys=True),flush=True)
    return 0


def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-name",default="persona_free_english_sft_v5_cuda_20261013_v12")
    ap.add_argument("--check-only",action="store_true",
                    help="Read-only artifacts/resources audit; NEVER start CUDA or write run dir")
    args=ap.parse_args()
    raise SystemExit(launch(args))


if __name__=="__main__":
    main()
