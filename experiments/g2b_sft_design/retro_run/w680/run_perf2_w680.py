"""Run isolated D640 performance arms on W680 GPU0 and collect step/GPU metrics."""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import threading
from pathlib import Path

GPU_UUID = "GPU-a2f24189-1da3-8b2b-db58-abba5a12904c"
REMOTE_ROOT = r"D:\w680\d640-perf2-20261116"
REMOTE_BAT = REMOTE_ROOT + r"\code\experiments\g2b_sft_design\retro_run\w680\run_d640_perf_w680.bat"
LOG_DIR = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/t64-train-perf-w680")
OUT = LOG_DIR / "perf2_measurements.jsonl"

PERF2 = ["--perf-q15-cache", "--perf-route-fullgraph", "--perf-async-save", "--perf-cudagraphs"]
W680_SHARED_COUNTER = r"\GPU Adapter Memory(luid_0x00000000_0x0001219b_phys_0)\Shared Usage"
SHARED_GROWTH_LIMIT_BYTES = 128 * 1024**2
SHARED_IDLE_LIMIT_BYTES = 256 * 1024**2


def ps_quote(value: str) -> str:
    if "'" in value:
        raise ValueError("PowerShell literal contains apostrophe")
    return "'" + value + "'"


def encoded_ssh_script(script: str) -> list[str]:
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "w680",
            "powershell.exe", "-NoProfile", "-EncodedCommand", encoded]


def kill_own_trainer(name: str) -> None:
    run_dir = REMOTE_ROOT + "\\runs\\" + name
    script = f"""
$needle = {ps_quote(run_dir)}
$p = Get-CimInstance Win32_Process | Where-Object {{ $_.Name -ieq 'python.exe' -and $_.CommandLine -like ('*' + $needle + '*') -and $_.CommandLine -like '*train_t64cs_d640_perf2.py*' }} | Select-Object -First 1
if ($p) {{ Stop-Process -Id $p.ProcessId -Force; Write-Output ('SAFETY_KILLED_TRAINER:' + $p.ProcessId) }}
else {{ Write-Output 'SAFETY_TRAINER_NOT_FOUND' }}
"""
    subprocess.run(encoded_ssh_script(script), check=False, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=10)


def stop_shared_monitor(stop_file: str) -> None:
    script = f"New-Item -ItemType File -Force -Path {ps_quote(stop_file)} | Out-Null"
    subprocess.run(encoded_ssh_script(script), check=False, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=15)


def invoke(name: str, extra: list[str], *, batch: int = 16, accum: int = 32,
           moe: str = "compact", allow_batch_scale: bool = False) -> dict:
    run_dir = REMOTE_ROOT + "\\runs\\" + name
    args = "@(" + ",".join(ps_quote(arg) for arg in extra) + ")"
    script = f"""
$ErrorActionPreference = 'Stop'
$env:T64_RUN_NAME = {ps_quote(name)}
$env:T64_BATCH_SIZE = {ps_quote(str(batch))}
$env:T64_GRAD_ACCUM = {ps_quote(str(accum))}
$env:T64_MOE_FAST = {ps_quote(moe)}
$env:T64_ALLOW_BATCH_SCALE = {ps_quote('1' if allow_batch_scale else '0')}
$run = {ps_quote(run_dir)}
New-Item -ItemType Directory -Force -Path $run | Out-Null
$csv = Join-Path $run 'gpu.csv'
$gpu = Start-Process -FilePath 'nvidia-smi.exe' -ArgumentList @('--id={GPU_UUID}', '--query-gpu=timestamp,utilization.gpu,memory.used', '--format=csv,noheader,nounits', '--loop=1') -RedirectStandardOutput $csv -RedirectStandardError (Join-Path $run 'gpu.err') -PassThru -WindowStyle Hidden
$bat = {ps_quote(REMOTE_BAT)}
$trainerArgs = {args}
& $bat @trainerArgs
$rc = $LASTEXITCODE
if ($gpu -and -not $gpu.HasExited) {{ Stop-Process -Id $gpu.Id -Force }}
if (Test-Path $csv) {{ Get-Content $csv | ForEach-Object {{ Write-Output ('GPUCSV:' + $_) }} }}
Write-Output ('RUN_RC:' + $rc)
exit $rc
"""
    cmd = encoded_ssh_script(script)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / (name + ".log")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    print(f"START {name}: batch={batch} accum={accum} moe={moe} allow_batch_scale={allow_batch_scale} args={' '.join(extra)}", flush=True)
    # The remote loop must end with the run: killing the local ssh does not stop it (no tty), so it
    # exits on a stop file (written in the finally below) or after a hard 3 h deadline.
    stop_file = run_dir + "\\shared_monitor.stop"
    shared_script = (f"$stop = {ps_quote(stop_file)}; Remove-Item -Force -ErrorAction SilentlyContinue $stop; "
                     f"$end = (Get-Date).AddHours(3); "
                     f"while (-not (Test-Path $stop) -and (Get-Date) -lt $end) {{ $v = (Get-Counter {ps_quote(W680_SHARED_COUNTER)}).CounterSamples[0].CookedValue; "
                     f"Write-Output ('SHARED_BYTES:' + [long]$v); Start-Sleep -Seconds 1 }}")
    shared_proc = subprocess.Popen(encoded_ssh_script(shared_script), stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, text=True, errors="replace", bufsize=1)
    shared_samples: list[int] = []
    shared_triggered = threading.Event()

    def monitor_shared() -> None:
        assert shared_proc.stdout is not None
        for sample_line in shared_proc.stdout:
            if not sample_line.startswith("SHARED_BYTES:"):
                continue
            try:
                value = int(sample_line.split(":", 1)[1].strip())
            except ValueError:
                continue
            shared_samples.append(value)
            growth = value - shared_samples[0]
            if ((len(shared_samples) == 1 and value > SHARED_IDLE_LIMIT_BYTES)
                    or (len(shared_samples) > 1 and growth > SHARED_GROWTH_LIMIT_BYTES)):
                if not shared_triggered.is_set():
                    shared_triggered.set()
                    print(f"SAFETY STOP {name}: W680 3090 shared baseline={shared_samples[0] / 1024**2:.1f} MiB growth={growth / 1024**2:.1f} MiB", flush=True)
                kill_own_trainer(name)

    shared_thread = threading.Thread(target=monitor_shared, name=f"shared-monitor-{name}", daemon=True)
    shared_thread.start()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", bufsize=1, env=env)
    steps: dict[int, dict] = {}
    gpu_samples: list[tuple[int, int]] = []
    rc_marker = None
    trainer_rc = None
    training_complete = False
    with log_path.open("w", encoding="utf-8") as log:
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            line = line.rstrip("\r\n")
            if line.startswith("GPUCSV:"):
                fields = [part.strip() for part in line.removeprefix("GPUCSV:").split(",")]
                if len(fields) >= 3:
                    try:
                        gpu_samples.append((int(fields[1]), int(fields[2])))
                    except ValueError:
                        pass
            elif line.startswith("RUN_RC:"):
                try:
                    rc_marker = int(line.split(":", 1)[1])
                except ValueError:
                    pass
            elif line.startswith("T64_TRAINER_RC:"):
                try:
                    trainer_rc = int(line.split(":", 1)[1])
                except ValueError:
                    pass
            elif line.startswith("[+] Training complete:"):
                training_complete = True
            elif line.startswith("{"):
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                step = item.get("step")
                if step in (50, 100, 150, 200) and "loss" in item:
                    steps[int(step)] = item
                    print(f"{name} step={step} loss={item.get('loss')} tok_s={item.get('tok_s')} gpu_peak_gb={item.get('gpu_peak_gb')}", flush=True)
    wait_rc = proc.wait()
    stop_shared_monitor(stop_file)
    shared_proc.terminate()
    shared_thread.join(timeout=3)
    if shared_proc.poll() is None:
        shared_proc.kill()
    shared_proc.wait(timeout=3)
    rc = rc_marker if rc_marker is not None else wait_rc
    result = {
        "name": name, "exit_code": rc, "trainer_exit_code": trainer_rc,
        "training_complete": training_complete, "batch_size_input": batch, "grad_accum_input": accum,
        "effective_tokens_per_update": batch * 256 * accum,
        "moe_fast": moe, "extra_args": extra,
        "step_metrics": {str(k): steps[k] for k in sorted(steps)},
        "gpu_samples": len(gpu_samples),
        "gpu_util_avg_pct": round(sum(x[0] for x in gpu_samples) / len(gpu_samples), 1) if gpu_samples else None,
        "gpu_util_max_pct": max((x[0] for x in gpu_samples), default=None),
        "dedicated_memory_peak_mib": max((x[1] for x in gpu_samples), default=None),
        "dedicated_memory_samples": [x[1] for x in gpu_samples],
        "shared_memory_samples": len(shared_samples),
        "shared_memory_initial_bytes": shared_samples[0] if shared_samples else None,
        "shared_memory_peak_bytes": max(shared_samples, default=None),
        "shared_growth_peak_mib": round((max(shared_samples) - shared_samples[0]) / 1024**2, 1) if shared_samples else None,
        "shared_guard_triggered": shared_triggered.is_set(),
        "log_path": str(log_path),
    }
    with OUT.open("a", encoding="utf-8") as out:
        out.write(json.dumps(result, sort_keys=True) + "\n")
    print(f"END {name}: rc={rc} samples={len(gpu_samples)} gpu_avg={result['gpu_util_avg_pct']}% dedicated_peak={result['dedicated_memory_peak_mib']}MiB", flush=True)
    return result


def completed_names() -> set[str]:
    if not OUT.exists():
        return set()
    found = set()
    for line in OUT.read_text(encoding="utf-8").splitlines():
        try:
            found.add(json.loads(line)["name"])
        except (json.JSONDecodeError, KeyError):
            continue
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--remaining", action="store_true", help="Reuse prior baseline and run only remaining arms")
    parser.add_argument("--tag", default="", help="Prefix new run names to preserve previous run artifacts")
    parser.add_argument("--only", choices=("baseline", "perf2", "perf2_nocg", "pin_compile_block", "pin_compile_model", "pin_telemetry_logonly", "grouped_mm", "perf2_grouped_mm", "qat_fused"))
    args = parser.parse_args()
    done = completed_names() if args.resume else set()
    if not args.resume and OUT.exists():
        raise SystemExit(f"{OUT} exists; use --resume or archive it first")

    arms = [
        ("baseline", [], 16, 32, "compact"),
        ("perf2", PERF2, 16, 32, "compact"),
        # perf2 without --perf-cudagraphs: r8 perf2 OOMed with 8 GiB of CUDA-graph private pools on the 24 GiB card
        ("perf2_nocg", [a for a in PERF2 if a != "--perf-cudagraphs"], 16, 32, "compact"),
        # D640 compile x telemetry factorial on the P-core-pinned baseline (M1_GAPS.md rank 1)
        ("pin_compile_block", ["--pin-p-cores", "--compile", "block"], 16, 32, "compact"),
        ("pin_compile_model", ["--pin-p-cores", "--compile", "model"], 16, 32, "compact"),
        ("pin_telemetry_logonly", ["--pin-p-cores", "--moe-telemetry-log-only"], 16, 32, "compact"),
        ("grouped_mm", [], 16, 32, "grouped_mm"),
        ("perf2_grouped_mm", PERF2, 16, 32, "grouped_mm"),
        ("qat_fused", ["--qat-fused"], 16, 32, "compact"),
    ]
    if args.remaining:
        arms = arms[1:]
    if args.only:
        arms = [arm for arm in arms if arm[0] == args.only]
    if args.tag:
        arms = [(args.tag + "_" + name, extra, batch, accum, moe)
                for name, extra, batch, accum, moe in arms]
    def tagged(name: str) -> str:
        return args.tag + "_" + name if args.tag else name
    results: dict[str, dict] = {}
    for name, extra, batch, accum, moe in arms:
        if name in done:
            print(f"SKIP completed {name}", flush=True)
            continue
        results[name] = invoke(name, extra, batch=batch, accum=accum, moe=moe)

    if args.only and args.only.startswith("pin_"):
        return  # factorial arms only; skip the best-flag-set analysis and pinning/batch scale-up
    prior = []
    if OUT.exists():
        prior = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_name = {item["name"]: item for item in prior}
    baseline = by_name.get("baseline" if args.remaining else tagged("baseline"), {})
    base_steps = baseline.get("step_metrics", {})
    candidates = []
    candidate_names = ["baseline" if args.remaining else tagged("baseline"),
                       tagged("perf2"), tagged("grouped_mm"), tagged("perf2_grouped_mm"),
                       tagged("qat_fused")]
    for name in candidate_names:
        item = by_name.get(name)
        if (not item or (item.get("exit_code") != 0 and item.get("trainer_exit_code") != 0)
                or not (item.get("training_complete") or item.get("training_complete_marker"))
                or item.get("shared_guard_triggered")
                or len(item.get("step_metrics", {})) != 4):
            continue
        losses_equal = all(abs(item["step_metrics"][s]["loss"] - base_steps.get(s, {}).get("loss", 1e9)) <= 1e-3
                           for s in ("50", "100", "150", "200"))
        item["loss_equal_to_baseline"] = losses_equal
        candidates.append(item)
    if not candidates:
        print("NO completed core flag set; skipping pinning and batch scale-up", flush=True)
        return
    best = max(candidates, key=lambda item: item["step_metrics"]["200"].get("tok_s", 0))
    print(f"BEST {best['name']} tok_s={best['step_metrics']['200'].get('tok_s')}", flush=True)

    extra = PERF2 if "perf2" in best["name"] else []
    if best["name"] == tagged("qat_fused"):
        extra = [*extra, "--qat-fused"]
    moe = "grouped_mm" if "grouped_mm" in best["name"] else "compact"
    unpinned = invoke(tagged("best_unpinned"), [*extra, "--no-pin-p-cores"], moe=moe)
    unpinned["loss_equal_to_baseline"] = all(
        abs(unpinned.get("step_metrics", {}).get(s, {}).get("loss", 1e9) - base_steps.get(s, {}).get("loss", -1e9)) <= 1e-3
        for s in ("50", "100", "150", "200"))
    pinned = invoke(tagged("best_pinned"), [*extra, "--pin-p-cores"], moe=moe)
    pinned["loss_equal_to_baseline"] = all(
        abs(pinned.get("step_metrics", {}).get(s, {}).get("loss", 1e9) - base_steps.get(s, {}).get("loss", -1e9)) <= 1e-3
        for s in ("50", "100", "150", "200"))

    allocated_gb = best["step_metrics"]["200"].get("gpu_peak_gb")
    dedicated_mib = best.get("dedicated_memory_peak_mib")
    if (allocated_gb is None or allocated_gb > 18.0 or dedicated_mib is None or dedicated_mib > 20000):
        print(f"SKIP batch-size 2x/4x: insufficient headroom (allocated_peak_gb={allocated_gb}, dedicated_peak_mib={dedicated_mib}); shared-memory spill forbidden", flush=True)
        with OUT.open("a", encoding="utf-8") as out:
            for name in ("best_batch_2x", "best_batch_4x"):
                out.write(json.dumps({"name": tagged(name), "status": "skipped-safety-headroom", "allocated_peak_gb": allocated_gb,
                                      "dedicated_memory_peak_mib": dedicated_mib}) + "\n")
        return
    scale2 = invoke(tagged("best_batch_2x"), extra, batch=32, accum=16, moe=moe, allow_batch_scale=True)
    scale2["loss_equal_to_baseline"] = all(
        abs(scale2.get("step_metrics", {}).get(s, {}).get("loss", 1e9) - base_steps.get(s, {}).get("loss", -1e9)) <= 1e-3
        for s in ("50", "100", "150", "200"))
    # Leave at least 4 GiB dedicated headroom before attempting the 4x micro-batch.
    if scale2.get("exit_code") == 0 and scale2.get("dedicated_memory_peak_mib", 999999) <= 20000:
        scale4 = invoke(tagged("best_batch_4x"), extra, batch=64, accum=8, moe=moe, allow_batch_scale=True)
        scale4["loss_equal_to_baseline"] = all(
            abs(scale4.get("step_metrics", {}).get(s, {}).get("loss", 1e9) - base_steps.get(s, {}).get("loss", -1e9)) <= 1e-3
            for s in ("50", "100", "150", "200"))
    else:
        print("SKIP best_batch_4x: 2x arm failed or dedicated GPU peak exceeded 20000 MiB safety bound", flush=True)


if __name__ == "__main__":
    main()
