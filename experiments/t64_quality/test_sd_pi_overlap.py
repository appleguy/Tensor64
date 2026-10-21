"""Host tests for verify_sd_pi_overlap and the runner's helpers (synthetic captures)."""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_sd_pi_overlap as v  # noqa: E402


def synth(missing=None, bad_integ=None, error=None, done_pass=1) -> str:
    lines = ["noise line", "T64BENCH,OVERLAP_BEGIN,1"]
    for case, n in {**v.CASES, **v.EXPLORATORY}.items():
        if case == missing:
            continue
        lines.append(f"T64BENCH,OVL_CASE,case={case},n={n},seed=0x5436F100")
        for i in range(n):
            integ = 0 if (case == bad_integ and i == 3) else 1
            extra = (",issue_rc=0,poll_rc=1,landed=1,first_poll_busy=1"
                     if case.startswith("C6") else "")
            lines.append(f"T64BENCH,OVL_TRIAL,case={case},idx={i},total_ticks={1000 + i},"
                         f"dma_ticks={500 + i}{extra},integ={integ},dom1=1")
        lines.append(f"T64BENCH,OVL_SUMMARY,case={case},done={n},integ_fail=0")
    if error:
        lines.append(f"T64BENCH,OVL_ERROR,case={error},idx=1,what=issue,rc=-2,data0=0x0,data1=0x0")
    lines.append(f"T64BENCH,OVERLAP_DONE,pass={done_pass},dom1_bad=0")
    return "\n".join(lines)


def test_parse_kv_and_percentile():
    assert v.parse_kv("case=A,idx=3,x=0x10") == {"case": "A", "idx": "3", "x": "0x10"}
    assert v.percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert v.percentile([], 0.5) != v.percentile([], 0.5)  # nan


def test_pass_and_percentiles():
    rep = v.verify(synth())
    assert rep["verdict"] == "PASS", rep["reasons"]
    c0 = rep["cases"]["C0_BLOCK"]
    assert c0["n"] == 200 and c0["integ_fail"] == 0
    p = c0["phases"]["total_us"]
    assert p["p50"] < p["p90"] < p["p99"]
    assert rep["exploratory"]["C6_SDRAM_TARGET_ALONE"]["landed"] == 20


def test_integrity_failure_fails():
    rep = v.verify(synth(bad_integ="C3_OVERLAP_BRAM_64K"))
    assert rep["verdict"] == "FAIL"
    assert any("C3_OVERLAP_BRAM_64K: 1 integrity" in r for r in rep["reasons"])


def test_missing_case_fails():
    rep = v.verify(synth(missing="C4_TOKEN8_scatter"))
    assert rep["verdict"] == "FAIL"
    assert any("C4_TOKEN8_scatter: missing" in r for r in rep["reasons"])


def test_error_outside_c6_fails_but_c6_error_is_data():
    assert v.verify(synth(error="C1_ASYNC_ALONE"))["verdict"] == "FAIL"
    assert v.verify(synth(error="C6_SDRAM_TARGET_OVERLAP"))["verdict"] == "PASS"


def test_rom_reported_failure_and_missing_done():
    assert v.verify(synth(done_pass=0))["verdict"] == "FAIL"
    text = synth().replace("T64BENCH,OVERLAP_DONE,pass=1,dom1_bad=0", "")
    assert any("OVERLAP_DONE" in r for r in v.verify(text)["reasons"])


def test_wrong_trial_count_and_dom1():
    text = synth().replace("T64BENCH,OVL_TRIAL,case=C0_BLOCK,idx=0,total_ticks=1000,"
                           "dma_ticks=500,integ=1,dom1=1\n", "", 1)
    assert any("C0_BLOCK: 199" in r for r in v.verify(text)["reasons"])
    text = synth().replace("idx=5,total_ticks=1005,dma_ticks=505,integ=1,dom1=1",
                           "idx=5,total_ticks=1005,dma_ticks=505,integ=1,dom1=0", 1)
    assert any("DOM1" in r for r in v.verify(text)["reasons"])


def test_runner_imports_and_marker():
    spec = importlib.util.spec_from_file_location(
        "runner", HERE.parents[1] / "scripts" / "run_sd_pi_overlap_physical.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(HERE.parents[1] / "scripts"))
    spec.loader.exec_module(mod)
    assert mod.DONE_MARKER == "T64BENCH,OVERLAP_DONE,"
    assert mod.ROM.name == "sd_pi_overlap_probe.z64"
