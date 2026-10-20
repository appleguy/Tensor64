"""Offline host tests for W7's schedule helpers and strict capture contract."""
from __future__ import annotations

import subprocess
import sys
import json
import struct
import zlib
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
        out.append(f"T64BENCH,E2E_TOK,case={case},rep=0,i=0,id=7,crc=deadbeef,ticks=468750,compute_ticks=234375")
        out.append(f"T64BENCH,W7_CASE,case={case},rep=0,scope=decode,tokens=1,{fields},ticks_per_sec=46875000,wait_gemv_ticks=46875,wait_head_ticks=0,wait_key_ticks=0,wait_val_ticks=0,wait_ffn_ticks=0,cache_ticks=93750,cpu_rows_ticks=0,window_prints=0,rdram_highwater_bytes=7000000")
    return "\n".join(out) + "\n"


def manifest_b() -> dict:
    cases = ["x5g3_ring_cr", "p5_ring_irq"]
    return {"schema": "tensor64-w7-overlap-build-v1", "rom": "b", "case_ids": cases,
            "expected": {c: {"token_id": 8, "logits_crc32": "cafebabe"} for c in cases},
            "plan": {c: {"transfers": 768, "pi_bytes": 1200, "max_dma_in_flight": 1} for c in cases}}


def good_log_b() -> str:
    out = ["STATUS,w7_overlap_b,passed", "T64BENCH,W7B_DONE,1"]
    for case in ("x5g3_ring_cr", "p5_ring_irq"):
        out.append(f"T64BENCH,E2E_TOK,case={case},rep=0,i=0,id=8,crc=cafebabe,ticks=937500,compute_ticks=468750")
    out.append("T64BENCH,X5_CASE_IO,case=x5g3_ring_cr,rep=0,transfers=768,pi_bytes=1200,ticks_per_sec=46875000,pi_wait_ticks=46875,pi_window_ticks=93750,map_ticks=23437,kernel_cache_ticks=10,pre_dma_cache_ticks=0,post_fence_cache_ticks=20,isr_issued=0,poll_issued=768,isr_completed=0,poll_completed=768,isr_stale=0,max_dma_in_flight=1,rdram_highwater_bytes=7000000,window_prints=0")
    out.append("T64BENCH,X5_CASE_IO,case=p5_ring_irq,rep=0,transfers=768,pi_bytes=1200,ticks_per_sec=46875000,pi_wait_ticks=0,pi_window_ticks=93750,map_ticks=23437,kernel_cache_ticks=10,pre_dma_cache_ticks=0,post_fence_cache_ticks=20,isr_issued=2,poll_issued=766,isr_completed=2,poll_completed=766,isr_stale=0,max_dma_in_flight=1,rdram_highwater_bytes=7000000,window_prints=0")
    masks = {"R": (1, 0, 0), "Cm": (0, 1, 0), "P": (0, 0, 1), "R+Cm": (1, 1, 0),
             "R+P": (1, 0, 1), "Cm+P": (0, 1, 1), "R+Cm+P": (1, 1, 1)}
    for combo, (r, cm, p) in masks.items():
        for win in range(5):
            out.append(f"T64BENCH,W7_P4_WIN,combo={combo},win={win},r_on={r},cm_on={cm},p_on={p},ticks=1000,r_cmds={100 if r else 0},cm_passes={10 if cm else 0},p_bytes={1000 if p else 0},window_prints=0")
    out.append("T64BENCH,W7_P4_DONE,combos=7,windows=5,window_prints=0")
    return "\n".join(out) + "\n"


def sram_image(text: str, *, flip_payload: bool = False) -> bytes:
    from scripts.verify_grouped_stream_physical import DONE, IMAGE_BYTES, PAYLOAD_START
    payload = text.encode("utf-8")
    image = bytearray(IMAGE_BYTES)
    image[:8] = b"T64HW02\x00"
    struct.pack_into(">6I", image, 8, len(payload), zlib.crc32(payload) & 0xffffffff,
                     DONE, 1, 46_875_000, 0)
    image[PAYLOAD_START:PAYLOAD_START + len(payload)] = payload
    if flip_payload:
        image[PAYLOAD_START] ^= 1
    return bytes(image)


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


def test_sram_cli_crc_and_usb_only_rejection(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_a()))
    image_path = tmp_path / "telemetry.sav"
    image_path.write_bytes(sram_image(good_log_a()))
    command = [sys.executable, str(ROOT / "experiments/t64_quality/verify_w7_overlap_v1.py"),
               "--manifest", str(manifest_path)]
    cp = subprocess.run(command + ["--sram", str(image_path)], check=True, capture_output=True, text=True)
    assert '"passed": true' in cp.stdout
    assert '"sram_meta"' in cp.stdout
    usb_path = tmp_path / "usb.txt"
    usb_path.write_text("STATUS,w7_overlap_a,passed\nERROR,none\n")
    cp = subprocess.run(command + ["--text", str(usb_path)], capture_output=True, text=True)
    assert cp.returncode != 0
    assert "missing cases" in cp.stdout
    image_path.write_bytes(sram_image(good_log_a(), flip_payload=True))
    cp = subprocess.run(command + ["--sram", str(image_path)], capture_output=True, text=True)
    assert cp.returncode != 0
    assert "CRC32 mismatch" in cp.stderr


def test_case_summary_rates_and_control_delta() -> None:
    from experiments.t64_quality.verify_w7_overlap_v1 import case_summary
    log = good_log_a().replace("case=p1_head_pipe,rep=0,i=0,id=7,crc=deadbeef,ticks=468750,compute_ticks=234375",
                               "case=p1_head_pipe,rep=0,i=0,id=7,crc=deadbeef,ticks=937500,compute_ticks=234375")
    result = case_summary(log, "a")
    assert result["ctrl_resident"]["ms_per_decoded_token"] == 10.0
    assert result["p1_head_pipe"]["ms_per_decoded_token"] == 20.0
    assert result["p1_head_pipe"]["delta_ms_vs_control"] == 10.0
    assert result["p1_head_pipe"]["compute_ticks"] == 234375
    assert result["p1_head_pipe"]["decode"]["wait_gemv_ms"] == 1.0
    assert result["p1_head_pipe"]["decode"]["commands"]["gemv_cmds"] == 66


def test_aggregate_three_sessions_and_failed_capture_refusal(tmp_path: Path) -> None:
    from experiments.t64_quality.verify_w7_overlap_v1 import aggregate
    paths = []
    for index, ticks in enumerate((468750, 937500, 1406250)):
        directory = tmp_path / f"s{index}"
        directory.mkdir()
        log = good_log_a().replace("ticks=468750", f"ticks={ticks}", 1)
        (directory / "manifest.json").write_text(json.dumps(manifest_a()))
        (directory / "telemetry.txt").write_text(log)
        (directory / "strict.json").write_text(json.dumps({"passed": True}))
        paths.append(directory)
    result = aggregate(paths)
    assert result["evidence"] == "MEASURED-PHYS"
    assert result["cases"]["ctrl_resident"]["session_ms_per_decoded_token"] == [10.0, 20.0, 30.0]
    assert result["cases"]["ctrl_resident"]["median_ms_per_decoded_token"] == 20.0
    assert result["cases"]["ctrl_resident"]["spread_ms_per_decoded_token"] == 20.0
    (paths[1] / "strict.json").write_text(json.dumps({"passed": False}))
    try:
        aggregate(paths)
    except ValueError as exc:
        assert "does not pass" in str(exc)
    else:
        raise AssertionError("aggregate accepted a failed capture")


def test_runner_preserves_guest_error_after_sram_capture() -> None:
    from scripts.run_w7_overlap_v1_physical import apply_guest_errors, write_capture_failure_artifacts
    ok, errors = apply_guest_errors(True, [], ["ERROR,X5_STEP,step=p5_wait_timeout,k=1441"])
    assert not ok
    assert errors == ["ERROR,X5_STEP,step=p5_wait_timeout,k=1441"]
    ok, errors = apply_guest_errors(False, ["missing terminal status"], ["ERROR,X5_STEP,step=x"])
    assert not ok and len(errors) == 2


def test_runner_writes_strict_failure_when_sram_capture_fails(tmp_path: Path) -> None:
    from scripts.run_w7_overlap_v1_physical import write_capture_failure_artifacts
    (tmp_path / "manifest.json").write_text(json.dumps({"rom": "b"}))
    write_capture_failure_artifacts(tmp_path, ["ERROR,X5_STEP,step=p5_wait_timeout", "SRAM capture failed"])
    strict = json.loads((tmp_path / "strict.json").read_text())
    assert strict["passed"] is False
    assert strict["errors"] == ["ERROR,X5_STEP,step=p5_wait_timeout", "SRAM capture failed"]
    assert strict["p4"] == {}
    assert (tmp_path / "telemetry.txt").read_text() == ""


def test_builder_locates_full_assets_with_shared_prefixes() -> None:
    from scripts.build_w7_overlap_v1 import find_asset_layout
    common = b"W7 shared embedding prefix" * 12
    a, b = common + b"control tail", common + b"repacked tail"
    rom = b"rom-header" + a + b"padding" + b
    layout = find_asset_layout(rom, {"weights.bin": a, "weights_p2.bin": b})
    assert layout["weights.bin"]["rom_offset"] == len(b"rom-header")
    assert layout["weights_p2.bin"]["rom_offset"] == len(b"rom-header") + len(a) + len(b"padding")
