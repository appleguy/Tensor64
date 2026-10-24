"""Host tests for PI DOM1 timing sweep probe payload, verifier, and runner."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "benchmarks/n64/pi_timing_sweep_probe"))

import gen_payload  # noqa: E402
import verify_pi_timing_sweep as v  # noqa: E402


def synth_log(
    sweep_set: str = "A",
    build_id: str = "pi-timing-sweep-v1",
    done_pass: int = 1,
    dom1_bad: int = 0,
    control_bad_words: int = 0,
    non_control_bad_words: int = 0,
    missing_config: bool = False,
    missing_done: bool = False,
    missing_meta: bool = False,
) -> str:
    lines: list[str] = ["noise before log"]
    tuples = v.SETS[sweep_set]
    if not missing_meta:
        lines.append(
            f"T64BENCH,PI_SWEEP_META,rom_build_id={build_id},set={sweep_set},"
            f"configs={len(tuples)},chunks=64,chunk_bytes=65536,passes=8,payload_seed=0x9E3779B9"
        )

    emit_tuples = tuples[:-1] if missing_config else tuples
    for idx, (lat, pwd, pgs, rls) in enumerate(emit_tuples):
        is_ctrl = v.is_control_tuple((lat, pwd, pgs, rls))
        bad_w = control_bad_words if is_ctrl else non_control_bad_words
        bad_c = 1 if bad_w > 0 else 0
        first_c = 0 if bad_w > 0 else -1
        first_w = 4 if bad_w > 0 else -1
        bad_bits = "0x00000004" if bad_w > 0 else "0x00000000"
        shift_like = 1 if bad_w > 0 else 0
        readback_ok = 1
        dmas = 512
        bytes_trans = 33554432
        # ~20 MB/s: 33554432 * 46.875e6 / 78643200 ticks
        ticks_total = 78643200
        ticks_min = 150000
        ticks_med = 153600
        ticks_max = 160000
        lines.append(
            f"T64BENCH,PI_SWEEP,cfg={idx},lat={lat},pwd={pwd},pgs={pgs},rls={rls},"
            f"readback_ok={readback_ok},dmas={dmas},timeouts=0,ticks_total={ticks_total},"
            f"ticks_min={ticks_min},ticks_med={ticks_med},ticks_max={ticks_max},"
            f"bytes={bytes_trans},bad_words={bad_w},bad_chunks={bad_c},"
            f"first_bad_chunk={first_c},first_bad_word={first_w},"
            f"bad_bits_or={bad_bits},shift_like={shift_like}"
        )

    if not missing_done:
        lines.append(f"T64BENCH,PI_SWEEP_DONE,pass={done_pass},dom1_bad={dom1_bad}")

    lines.append("noise after log")
    return "\n".join(lines)


def test_payload_determinism():
    """Verify pinned first words for chunk 0 and chunk 63."""
    words0 = gen_payload.generate_chunk_words(0)
    assert len(words0) == 16384
    assert words0[0] == 0x510C4619, f"chunk 0 word 0 mismatch: {hex(words0[0])}"

    words63 = gen_payload.generate_chunk_words(63)
    assert len(words63) == 16384
    assert words63[0] == 0x42DF872B, f"chunk 63 word 0 mismatch: {hex(words63[0])}"

    # Also check full payload generation size
    payload = gen_payload.generate_payload()
    assert len(payload) == 4 * 1024 * 1024


def test_verifier_pass_synthetic_all_sets():
    """Verify PASS on synthetic clean logs for sets A, B, and C."""
    for s in ("A", "B", "C"):
        rep = v.verify(synth_log(sweep_set=s))
        assert rep["verdict"] == "PASS", f"set {s} failed: {rep['reasons']}"
        assert len(rep["configs"]) == len(v.SETS[s])
        for c in rep["configs"]:
            assert c["rate_mb_s"] > 10.0
            assert c["parsed"]["bad_words"] == 0


def test_control_bad_words_fails():
    """Verification fails if a control config has bad_words > 0."""
    rep = v.verify(synth_log(sweep_set="A", control_bad_words=5))
    assert rep["verdict"] == "FAIL"
    assert any("control config" in r and "bad_words" in r for r in rep["reasons"])


def test_missing_config_fails():
    """Verification fails if any config from the set is missing."""
    rep = v.verify(synth_log(sweep_set="A", missing_config=True))
    assert rep["verdict"] == "FAIL"
    assert any("config count mismatch" in r for r in rep["reasons"])


def test_missing_done_fails():
    """Verification fails if PI_SWEEP_DONE is missing or pass!=1."""
    rep_missing = v.verify(synth_log(sweep_set="A", missing_done=True))
    assert rep_missing["verdict"] == "FAIL"
    assert any("PI_SWEEP_DONE" in r for r in rep_missing["reasons"])

    rep_pass0 = v.verify(synth_log(sweep_set="A", done_pass=0))
    assert rep_pass0["verdict"] == "FAIL"
    assert any("pass='0'" in r for r in rep_pass0["reasons"])


def test_missing_meta_fails():
    """Verification fails if PI_SWEEP_META is missing."""
    rep = v.verify(synth_log(sweep_set="A", missing_meta=True))
    assert rep["verdict"] == "FAIL"
    assert any("PI_SWEEP_META" in r for r in rep["reasons"])


def test_non_control_error_still_passes():
    """Errors in non-control configs are DATA, so verifier still passes."""
    rep = v.verify(synth_log(sweep_set="A", non_control_bad_words=100))
    assert rep["verdict"] == "PASS", f"expected PASS, got {rep['verdict']}: {rep['reasons']}"
    # Verify non-control config has error reported
    non_ctrl = [c for c in rep["configs"] if not c.get("is_control")][0]
    assert non_ctrl["parsed"]["bad_words"] == 100
    assert non_ctrl.get("has_timing_errors") is True


def test_runner_imports_and_marker():
    """Verify runner imports cleanly and has expected DONE_MARKER."""
    runner_path = ROOT / "scripts" / "run_pi_timing_sweep_physical.py"
    spec = importlib.util.spec_from_file_location("runner", runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.DONE_MARKER == "T64BENCH,PI_SWEEP_DONE,"
    assert mod.DEFAULT_ROM.name == "pi_timing_sweep_probe.z64"


def test_pi_dom1_soak_verifier_accepts_expected_log_and_flags_control_errors():
    from verify_pi_dom1_soak import CAN, CTL, EXPECTED, verify

    def log(bad_ctl=0):
        lines = ["T64BENCH,PI_SWEEP_META,rom_build_id=x,set=S,configs=%d" % len(EXPECTED)]
        for i, (tim, sz, off, ld) in enumerate(EXPECTED):
            bad = bad_ctl if (i == 2 and tim == CTL) else 0
            lines.append(
                "T64BENCH,PI_SWEEP,cfg=%d,lat=%d,pwd=%d,pgs=%d,rls=%d,dma_bytes=%d,start_off=%d,load=%d,"
                "readback_ok=1,dmas=%d,timeouts=0,ticks_total=100000000,ticks_min=1,ticks_max=2,bytes=33554432,"
                "bad_words=%d,bad_dmas=0,first_bad_dma=-1,first_bad_byte=-1,bad_bits_or=0x0"
                % (i, *tim, sz, off, ld, 33554432 // sz, bad)
            )
        lines.append("T64BENCH,PI_SWEEP_DONE,pass=1,dom1_bad=0")
        return "\n".join(lines)

    assert verify(log())["verdict"] == "PASS"
    assert any("control config 2" in r for r in verify(log(bad_ctl=3))["reasons"])
    assert CAN != CTL
