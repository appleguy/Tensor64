"""CUDA 13.4.3 native CUDA SM89 test, only under SCO-301 supervisor.
The CUDA executable is NEVER run until the original in-process lease gate
validates the SHA-pinned admitted receipt and exact physical GPU UUID.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

BASE = Path(r"F:\Tensor64-TeacherEval\CUDA1343-20261101\SMOKE1343-20261101-01")
SDK = Path(r"F:\Tensor64-TeacherEval\CUDA1343-20261101\cuda-13.4.3-isolated-v2")
EXE = BASE / "cuda1343_smoke.exe"
SOURCE = BASE / "cuda1343_smoke.cu"
OUTPUT = Path(r"F:\Tensor64-TeacherEval\CUDA1343-20261101\SMOKE1343-20261101-02") / "CUDA_DEVICE_SMOKE_RECEIPT.json"
GATE = Path(r"F:\Tensor64-TeacherEval\CUDA1343-20261101\gpu-supervisor-v11-gpu1-cofit\lfm25_base_vocab16k_heal_gpu1_policy_v3_cuda1343.py")
EXPECTED_GATE = "d357c48b3b9c536012bccb37344820a7c3430f217084bc039a84685ea7658354"
EXPECTED_EXE = "a0b566666a2b0e387094a09f3bb71cc3889165b80bbe6a8e305f154a7bf7109c"
EXPECTED_SOURCE = "9e2b9a3575a9eba0d972273fafa5acdb5f4b1cabdf1da3423264fb592d63d134"
GPU_UUID = "GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--admitted-receipt", type=Path, required=True)
    ap.add_argument("--admitted-receipt-sha256", required=True)
    args = ap.parse_args()
    if OUTPUT.exists():
        raise RuntimeError("refusing to overwrite existing GPU result")
    for path, expected in ((GATE, EXPECTED_GATE), (EXE, EXPECTED_EXE),
                           (SOURCE, EXPECTED_SOURCE)):
        if digest(path) != expected:
            raise RuntimeError("pinned source or gate changed: " + str(path))
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUID:
        raise RuntimeError("GPU1 physical UUID not pinned")
    # Existing gate imports torch, but CUDA device code is not invoked until
    # its native SCO-301 receipt/process ancestry/lease checks succeed.
    sys.path.insert(0, r"E:\z-build\venv-teacher-bakeoff\Lib\site-packages")
    sp = importlib.util.spec_from_file_location("t64_original_gpu_admission_gate", GATE)
    gate = importlib.util.module_from_spec(sp)
    assert sp.loader is not None
    sp.loader.exec_module(gate)
    admitted = gate.verify_cuda_gate(args.admitted_receipt,
                                     args.admitted_receipt_sha256,
                                     "cuda:0", expected_issue_id="SCO-301")
    if admitted["gpu_index"] != 1 or admitted["gpu_uuid"] != GPU_UUID:
        raise RuntimeError("admitted physical GPU identity mismatch")
    child_env = os.environ.copy()
    child_env["PATH"] = (str(SDK / "bin" / "x64") + os.pathsep
                         + str(SDK / "bin") + os.pathsep + child_env["PATH"])
    child = subprocess.run([str(EXE), "--device"], env=child_env,
                           capture_output=True, text=True, timeout=30)
    receipt = {
        "schema": "tensor64-cuda1343-isolated-sm89-device-smoke-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "physical_gpu_uuid": GPU_UUID,
        "device_index_in_cuda_visible_devices": 0,
        "supervisor_receipt_sha256": digest(args.admitted_receipt),
        "compiler": "CUDA 13.4 nvcc 13.4.92, VS2022 MSVC 14.44",
        "source_sha256": EXPECTED_SOURCE,
        "executable_sha256": EXPECTED_EXE,
        "runtime_DLL": str(SDK / "bin" / "x64" / "cudart64_13.dll"),
        "exit_code": child.returncode,
        "stdout": child.stdout[:800],
        "stderr": child.stderr[:800],
        "any_teacher_model_loaded": False,
        "any_model_quantized": False,
        "production_maya_changed": False,
        "fidelity_scope": "1-element BF16-to-FP8 conversion only",
    }
    with OUTPUT.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, sort_keys=True, indent=2)
        f.write("\n")
    if child.returncode:
        raise RuntimeError("admitted native CUDA smoke failed; result retained: "
                           + str(OUTPUT))
    print("CUDA1343_ADMITTED_DEVICE_SMOKE_PASS", json.dumps({
        "stdout": child.stdout.strip(),
        "receipt_sha256": digest(OUTPUT)}, sort_keys=True), flush=True)

if __name__ == "__main__":
    main()
