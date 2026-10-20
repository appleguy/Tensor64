"""Offline host tests for W7's schedule helpers and strict capture contract."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CASES_A = ["ctrl_resident", "p1_head_pipe", "p2_ffn_chunk", "p3_cpu_share", "p6_head_ffn", "p3_cpu_rows32"]
PLAN_A = {
    "ctrl_resident": {"gemv_cmds": 66, "head_cmds": 1, "key_cmds": 96, "val_cmds": 96, "rsp_waits": 91},
    "p1_head_pipe": {"gemv_cmds": 66, "head_cmds": 1, "key_cmds": 96, "val_cmds": 96, "rsp_waits": 259},
    "p2_ffn_chunk": {"gemv_cmds": 138, "head_cmds": 1, "key_cmds": 96, "val_cmds": 96, "rsp_waits": 115},
    "p3_cpu_share": {"gemv_cmds": 90, "head_cmds": 1, "key_cmds": 96, "val_cmds": 96, "rsp_waits": 115, "cpu_rows": 1344},
    "p6_head_ffn": {"gemv_cmds": 138, "head_cmds": 1, "key_cmds": 96, "val_cmds": 96, "rsp_waits": 283},
    "p3_cpu_rows32": {"gemv_cmds": 66, "head_cmds": 1, "key_cmds": 96, "val_cmds": 96, "rsp_waits": 91, "cpu_rows": 2112},
}


def manifest_a() -> dict:
    return {"schema": "tensor64-w7-overlap-build-v1", "rom": "a", "case_ids": CASES_A,
            "expected": {c: {"token_id": 7, "logits_crc32": "deadbeef"} for c in CASES_A},
            "plan": PLAN_A, "rdram_limit_bytes": 7597480}


def good_log_a() -> str:
    out = ["META,schema=w7_overlap_v1_a", "STATUS,w7_overlap_a,passed", "T64BENCH,W7A_DONE,1"]
    for case, plan in PLAN_A.items():
        fields = ",".join(f"{k}={v}" for k, v in plan.items())
        out.append(f"T64BENCH,E2E_TOK,case={case},rep=0,i=0,id=7,crc=deadbeef")
        out.append(f"T64BENCH,W7_CASE,case={case},rep=0,scope=decode,tokens=1,{fields},window_prints=0,rdram_highwater_bytes=7000000")
    return "\n".join(out) + "\n"


def manifest_b() -> dict:
    cases = ["x5g3_ring_cr", "p5_ring_irq"]
    return {"schema": "tensor64-w7-overlap-build-v1", "rom": "b", "case_ids": cases,
            "expected": {c: {"token_id": 8, "logits_crc32": "cafebabe"} for c in cases},
            "plan": {c: {"transfers": 768, "pi_bytes": 1200, "max_dma_in_flight": 1} for c in cases}}


def good_log_b() -> str:
    out = ["STATUS,w7_overlap_b,passed", "T64BENCH,W7B_DONE,1"]
    for case in ("x5g3_ring_cr", "p5_ring_irq"):
        out.append(f"T64BENCH,E2E_TOK,case={case},rep=0,i=0,id=8,crc=cafebabe")
    out.append("T64BENCH,X5_CASE_IO,case=x5g3_ring_cr,rep=0,transfers=768,pi_bytes=1200,kernel_cache_ticks=10,pre_dma_cache_ticks=0,post_fence_cache_ticks=20,isr_issued=0,max_dma_in_flight=1,rdram_highwater_bytes=7000000,window_prints=0")
    out.append("T64BENCH,X5_CASE_IO,case=p5_ring_irq,rep=0,transfers=768,pi_bytes=1200,kernel_cache_ticks=10,pre_dma_cache_ticks=0,post_fence_cache_ticks=20,isr_issued=2,max_dma_in_flight=1,rdram_highwater_bytes=7000000,window_prints=0")
    masks = {"R": (1, 0, 0), "Cm": (0, 1, 0), "P": (0, 0, 1), "R+Cm": (1, 1, 0),
             "R+P": (1, 0, 1), "Cm+P": (0, 1, 1), "R+Cm+P": (1, 1, 1)}
    for combo, (r, cm, p) in masks.items():
        for win in range(5):
            out.append(f"T64BENCH,W7_P4_WIN,combo={combo},win={win},r_on={r},cm_on={cm},p_on={p},ticks=1000,r_cmds={100 if r else 0},cm_passes={10 if cm else 0},p_bytes={1000 if p else 0},window_prints=0")
    out.append("T64BENCH,W7_P4_DONE,combos=7,windows=5,window_prints=0")
    return "\n".join(out) + "\n"


def test_schedule_helpers_compile_and_run(tmp_path: Path) -> None:
    src = ROOT / "benchmarks/n64/w7_overlap_v1/test_w7_sched.c"
    binary = tmp_path / "w7-sched"
    subprocess.run(["cc", "-std=c11", "-O2", "-fno-fast-math", "-ffp-contract=off",
                    "-I" + str(ROOT / "benchmarks/n64/e2e_decoder_v1"),
                    "-I" + str(ROOT / "benchmarks/n64/kernels"), "-I" + str(src.parent),
                    str(src), "-lm", "-o", str(binary)], check=True)
    cp = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    assert "w7 schedule tests: PASS" in cp.stdout


def test_rom_a_verifier_checks_all_cases_and_plan() -> None:
    from experiments.t64_quality.verify_w7_overlap_v1 import validate_capture
    manifest = manifest_a()
    ok, errors = validate_capture(manifest, "STATUS,w7_overlap_a,passed\nT64BENCH,W7A_DONE,1\n")
    assert not ok and any("missing cases" in e for e in errors)
    ok, errors = validate_capture(manifest, good_log_a())
    assert ok, errors
    bad_crc = good_log_a().replace("crc=deadbeef", "crc=00000000", 1)
    assert any("wrong logits CRC" in e for e in validate_capture(manifest, bad_crc)[1])
    bad_count = good_log_a().replace("gemv_cmds=138", "gemv_cmds=137", 1)
    assert any("gemv_cmds" in e for e in validate_capture(manifest, bad_count)[1])
    bad_print = good_log_a().replace("window_prints=0", "window_prints=1", 1)
    assert any("timed window" in e for e in validate_capture(manifest, bad_print)[1])


def test_rom_b_requires_single_dma_and_all_p4_windows() -> None:
    from experiments.t64_quality.verify_w7_overlap_v1 import p4_summary, records, validate_capture
    manifest, log = manifest_b(), good_log_b()
    ok, errors = validate_capture(manifest, log)
    assert ok, errors
    reduced = p4_summary(records(log, "T64BENCH,W7_P4_WIN,"))
    assert reduced["rates_percent_of_single_component"]["R_with_P"]["median_percent_of_alone"] == 100.0
    two_dma = log.replace("max_dma_in_flight=1", "max_dma_in_flight=2")
    assert any("max_dma_in_flight" in e for e in validate_capture(manifest, two_dma)[1])
    missing_window = log.replace("combo=R+Cm+P,win=4", "combo=R+Cm+P,win=3", 1)
    assert any("distinct windows" in e for e in validate_capture(manifest, missing_window)[1])
    timed_print = log.replace("window_prints=0", "window_prints=1", 1)
    assert any("timed window" in e for e in validate_capture(manifest, timed_print)[1])
    no_cache_metric = log.replace("kernel_cache_ticks=10,", "", 1)
    assert any("kernel_cache_ticks" in e for e in validate_capture(manifest, no_cache_metric)[1])


def test_verifier_rejects_truncation_and_unknown_manifest_case() -> None:
    from experiments.t64_quality.verify_w7_overlap_v1 import validate_capture
    manifest = manifest_a()
    assert any("truncated" in e for e in validate_capture(manifest, good_log_a() + "T64HW,TRUNCATED\n")[1])
    assert any("unexpected case" in e for e in validate_capture(manifest, good_log_a() +
               "T64BENCH,E2E_TOK,case=surprise,rep=0,i=0,id=7,crc=deadbeef\n")[1])


def test_builder_locates_full_assets_with_shared_prefixes() -> None:
    from scripts.build_w7_overlap_v1 import find_asset_layout
    common = b"W7 shared embedding prefix" * 12
    a, b = common + b"control tail", common + b"repacked tail"
    rom = b"rom-header" + a + b"padding" + b
    layout = find_asset_layout(rom, {"weights.bin": a, "weights_p2.bin": b})
    assert layout["weights.bin"]["rom_offset"] == len(b"rom-header")
    assert layout["weights_p2.bin"]["rom_offset"] == len(b"rom-header") + len(a) + len(b"padding")
