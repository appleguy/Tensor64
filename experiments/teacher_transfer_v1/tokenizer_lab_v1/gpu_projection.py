#!/usr/bin/env python3
"""Bounded native-Windows CUDA full-head synthetic projection, GPU1 or GPU2.

For SCO-396: source-head -> student-head scatter math only, never real teacher
likelihood or a student-quality result. Requires live GPU ownership and exact
canonical exclusive-file CAS lease. Historical Windows event logs are NOT a
GPU-launch veto; diagnose device-specific faults separately from active state.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
from ctypes import wintypes
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

GPU_UUIDS = {
    1: "GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9",  # RTX 4090
    2: "GPU-67dee5f9-d668-a5de-60c4-44fc348051f3",  # RTX 3090
}
GPU_INDEX = 1
GPU_UUID = GPU_UUIDS[1]
LEASE = Path(r"\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv")
STUDENT_WIDTH = 16384
RESIDUAL = 16384
EXPECTED_SOURCE_HEADS = {"Mellum2": 98304, "Gemma4": 262144, "Xing4": 131072}

# Windows WDDM registers GUI processes under nvidia-smi's "compute-apps".
# These are permitted only if they have an unreported (N/A) CUDA allocation.
# Everything else is a foreign process and stops a lease acquisition.
WDDM_GUI_NAMES = frozenset({
    "dwm.exe", "shellhost.exe", "windowsterminal.exe",
    "crossdeviceresume.exe", "startmenuexperiencehost.exe",
    "searchhost.exe", "explorer.exe", "shellexperiencehost.exe",
    "phoneexperiencehost.exe", "microsoft.cmdpal.ui.exe",
    "textinputhost.exe", "powertoys.peek.ui.exe",
    "systemsettings.exe", "taskmgr.exe",
})

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def smi(*args):
    return subprocess.run(["nvidia-smi", *args], capture_output=True,
                          text=True, timeout=15, check=True).stdout.strip()

def gpu_state():
    fields = [x.strip() for x in smi("-i", str(GPU_INDEX),
        "--query-gpu=uuid,memory.used,memory.free,utilization.gpu,temperature.gpu,power.limit",
        "--format=csv,noheader,nounits").split(",")]
    if len(fields) != 6:
        raise RuntimeError("Invalid NVIDIA device state")
    return {"uuid": fields[0], "memory_used_mib": int(fields[1]),
            "memory_free_mib": int(fields[2]), "utilization": int(fields[3]),
            "temperature_c": int(fields[4]), "power_limit_w": float(fields[5])}

def other_compute_users():
    raw = smi("-i", str(GPU_INDEX),
        "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
        "--format=csv,noheader")
    blocked, desktop = [], []
    for row in csv.reader(raw.splitlines()):
        if not row or row[0].strip() != GPU_UUID:
            continue
        if len(row) != 4:
            raise RuntimeError("Unrecognized process-list row")
        name = row[2].strip().replace("/", "\\").rsplit("\\", 1)[-1].lower()
        allocation = row[3].strip().lower()
        if name in WDDM_GUI_NAMES and allocation in ("[n/a]", "n/a"):
            desktop.append({"pid": row[1].strip(), "name": name})
        else:
            blocked.append({"pid": row[1].strip(), "name": name,
                            "reported_allocation": allocation})
    return blocked, desktop

def gpu_preflight():
    if os.name != "nt":
        raise RuntimeError("Run native Windows CUDA, never WSL/Mac")
    for queue in (Path(r"T:\z-scratch\t64q1\queue\pending"),
                  Path(r"T:\z-scratch\t64q1\queue\running")):
        if not queue.is_dir() or next(queue.iterdir(), None) is not None:
            raise RuntimeError(f"Tensor64 queue occupied or inaccessible: {queue}")
    if Path(r"E:\Tensor64\runs\PAUSE_ALL").exists():
        raise RuntimeError("Tensor64 PAUSE_ALL")
    if shutil.disk_usage("E:\\").free < 20 * (1 << 30):
        raise RuntimeError("E: 20 GiB reserve floor failed")
    state = gpu_state()
    if (state["uuid"] != GPU_UUID or state["memory_used_mib"] > 256 or
        state["memory_free_mib"] < 8192 or state["utilization"] > 5 or
        state["temperature_c"] > 65):
        raise RuntimeError(f"GPU{GPU_INDEX} identity/occupancy/thermal failed: {state}")
    busy, desktop = other_compute_users()
    if busy:
        raise RuntimeError(f"GPU{GPU_INDEX} has foreign compute owners: {busy}")
    return {"utc": now(), "gpu": state, "wddm_graphics_process_count": len(desktop),
            "gpu_queues_empty": True, "pause_absent": True,
            "e_free_gib": round(shutil.disk_usage("E:\\").free / (1 << 30), 2),
            "event_log_does_not_block_launch": True}

def atomic_lease(expected, next_holder, notes, purpose):
    import msvcrt
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD,
        wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
        wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    handle = kernel.CreateFileW(str(LEASE), 0xC0000000, 0, None, 3, 0x80, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    fd = msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY)
    with os.fdopen(fd, "r+b", buffering=0) as f:
        lines = f.read().decode("utf-8-sig").splitlines()
        matched = [i for i, line in enumerate(lines)
                   if line.split("\t")[0] == str(GPU_INDEX)]
        if len(matched) != 1:
            raise RuntimeError("Canonical GPU row missing or duplicated")
        i = matched[0]
        prior = lines[i].split("\t")
        if len(prior) != 5 or prior[1] != expected:
            raise RuntimeError("Canonical exclusive-file CAS owner mismatch")
        lines[i] = "\t".join([str(GPU_INDEX), next_holder,
                 purpose if next_holder != "free" else "", now(), notes])
        f.seek(0)
        f.truncate(0)
        f.write(("\n".join(lines) + "\n").encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    readback = LEASE.read_text(encoding="utf-8-sig").splitlines()
    if sum(x.startswith(f"{GPU_INDEX}\t{next_holder}\t") for x in readback) != 1:
        raise RuntimeError("Canonical lease readback mismatch")

def cpu_probability_oracle(logits, dest, temp):
    """Independent Python float64 log-sum-exp and per-student scatter.

    Input is the full float32-valued CUDA logits copied to the host,
    NEVER GPU softmax probabilities or a truncated top-K head.
    """
    values = [x / temp for x in logits]
    vmax = max(values)
    exps = [math.exp(x - vmax) for x in values]
    denom = math.fsum(exps)
    output = [0.0] * (STUDENT_WIDTH + 1)
    for index, x in enumerate(exps):
        output[dest[index]] += x / denom
    return output

def projection_case(torch, map_ids, model, temp, seed):
    width = len(map_ids)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    logits = torch.randn(width, device="cuda", generator=gen,
                         dtype=torch.float32) * 2.7
    mapping = torch.tensor(map_ids, device="cuda", dtype=torch.long)
    # float64 keeps the scatter/softmax comparison sensitive to real errors.
    torch.cuda.synchronize()
    started = time.perf_counter()
    probabilities = torch.nn.functional.softmax(logits.double() / temp, dim=0)
    projected = torch.zeros(STUDENT_WIDTH + 1, device="cuda",
                            dtype=torch.float64)
    projected.scatter_add_(0, mapping, probabilities)
    torch.cuda.synchronize()
    cuda_ms = (time.perf_counter() - started) * 1000
    projected_host = projected.cpu().tolist()
    independent_host = cpu_probability_oracle(
        logits.cpu().tolist(), map_ids, temp)
    max_err = max(abs(a-b) for a, b in zip(projected_host, independent_host))
    full_mass = math.fsum(projected_host)
    residual = projected_host[RESIDUAL]
    if (abs(full_mass-1.0) > 1e-9 or max_err > 1e-9 or
        projected_host[0] != 0 or projected_host[1] != 0 or residual <= 0):
        raise RuntimeError(f"Independent complete CPU/GPU projection mismatch {max_err}")
    return {"model": model, "native_width": width, "temperature": temp,
            "seed": seed, "cuda_projection_ms": round(cuda_ms, 3),
            "max_abs_error_vs_independent_cpu": max_err,
            "total_mass": full_mass, "residual_mass": residual,
            "unqualified_student_eos_mass": projected_host[0],
            "student_pad_mass": projected_host[1]}

def run(maps_dir, output):
    if output.exists():
        raise FileExistsError("Never overwrite an experiment receipt")
    maps = json.loads((maps_dir / "AGGREGATE.json").read_text(encoding="utf-8"))
    if (set(maps["models"]) != set(EXPECTED_SOURCE_HEADS) or
        maps["real_teacher_logits_used"]):
        raise RuntimeError("Incorrect source structural map provenance")
    preflight = gpu_preflight()
    holder = f"t64-sco396-gpu{GPU_INDEX}-synthetic-{os.getpid()}"
    atomic_lease("free", holder, "bounded full-head CUDA synthetic/CPU oracle",
                 "SCO-396 tokenizer full-head numerical research")
    try:
        if not any(x.startswith(f"{GPU_INDEX}\t{holder}\t")
                   for x in LEASE.read_text(encoding="utf-8-sig").splitlines()):
            raise RuntimeError("CAS lease lost before compute")
        state = gpu_state()
        busy, _ = other_compute_users()
        if state["uuid"] != GPU_UUID or state["memory_used_mib"] > 256 or busy:
            raise RuntimeError("GPU headroom or exclusive ownership changed")
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Target UUID is not an isolated CUDA device")
        torch.cuda.set_per_process_memory_fraction(0.08, device=0)
        properties = torch.cuda.get_device_properties(0)
        cases = []
        for model, width in EXPECTED_SOURCE_HEADS.items():
            filename = maps_dir / (model + "_PRIVATE_FULL_NATIVE_HEAD_MAP_V1.json")
            if sha(filename) != maps["models"][model]["mapping_sha256"]:
                raise RuntimeError(f"Source SHA mismatch: {model}")
            ids = json.loads(filename.read_text(encoding="utf-8"))["native_to_student_or_residual"]
            if len(ids) != width or any(x < 2 or x > RESIDUAL for x in ids):
                raise RuntimeError(f"Source mapping invalid: {model}")
            for temp in (0.7, 1.0, 2.0):
                for trial in (0, 1):
                    cases.append(projection_case(torch, ids, model, temp,
                                 seed=20261102 + trial + width))
        receipt = {
            "schema": "t64-synthetic-native-head-cuda-v2",
            "host": "WRX80 native Windows",
            "source_pins": {m: v["mapping_sha256"] for m, v in maps["models"].items()},
            "gpu_index": GPU_INDEX, "gpu_uuid": GPU_UUID,
            "gpu_name": properties.name, "cuda_version": torch.version.cuda,
            "torch_version": torch.__version__,
            "preflight": preflight, "finished_utc": now(),
            "post_gpu_state_before_release": gpu_state(),
            "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved()/1048576, 3),
            "cases": cases, "comparisons_passed": len(cases),
            "teacher_weights_loaded": False,
            "real_native_logits_used": False,
            "student_embedding_or_head_trained": False,
            "residual_not_eos": True,
            "independent_cpu_oracle_full_source_head": True,
            "device_event_log_veto": False,
            "conclusion": "Only bounded synthetic full-head CUDA scatter/softmax math verified.",
        }
        output.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n",
                          encoding="utf-8")
        print("GPU_SYNTHETIC_PROJECTION_OK", json.dumps({
            "cases": len(cases),
            "max_abs_error": max(x["max_abs_error_vs_independent_cpu"] for x in cases),
            "gpu": properties.name,
            "peak_reserved_mib": receipt["torch_peak_reserved_mib"],
            "sha256": sha(output)}, sort_keys=True), flush=True)
    finally:
        atomic_lease(holder, "free", "SCO-396 bounded CUDA test finished", "")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-index", type=int, choices=sorted(GPU_UUIDS),
                        default=1)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    GPU_INDEX = args.gpu_index
    GPU_UUID = GPU_UUIDS[args.gpu_index]
    run(args.maps, args.output)
