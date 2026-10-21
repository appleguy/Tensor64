"""Host tests for verify_sd_pi_overlap and the runner's helpers (synthetic captures)."""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_sd_pi_overlap as v  # noqa: E402


def synth(missing=None, bad_integ=None, error=None, done_pass=1) -> str:
    lines = ["noise line",
             "META,schema=1,kind=sd_pi_overlap_probe,build_id=sd-pi-overlap-v1,ticks_per_second=46875000"
             ",sd_path=raw_sc64_bram,read_only=1,n_block=200,n_async=200,n_dma=200,n_ovl=200,pairs=50"
             ",n_copy=100,n_sdram=20",
             "T64BENCH,OVERLAP_BEGIN,1"]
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
        bad = 1 if case == bad_integ else 0
        lines.append(f"T64BENCH,OVL_SUMMARY,case={case},done={n},integ_fail={bad}")
    if error:
        lines.append(f"T64BENCH,OVL_ERROR,case={error},idx=1,what=issue,rc=-2,data0=0x0,data1=0x0")
    lines.append(f"T64BENCH,OVERLAP_DONE,pass={done_pass},dom1_bad=0,c6_complete=1")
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
    text = synth().replace("T64BENCH,OVERLAP_DONE,pass=1,dom1_bad=0,c6_complete=1", "")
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


def test_meta_required_and_read_only():
    text = synth()
    assert v.verify(text)["verdict"] == "PASS"
    no_meta = "\n".join(l for l in text.splitlines() if not l.startswith("META,"))
    assert any("META" in r for r in v.verify(no_meta)["reasons"])
    writes = text.replace("read_only=1", "read_only=0")
    assert any("read_only" in r for r in v.verify(writes)["reasons"])
    wrong_n = text.replace("n_block=200", "n_block=20")
    assert any("n_block" in r for r in v.verify(wrong_n)["reasons"])


def test_duplicate_idx_and_summary_integ_fail():
    text = synth()
    dup = text.replace("case=C1_ASYNC_ALONE,idx=7,", "case=C1_ASYNC_ALONE,idx=6,")
    assert any("idx" in r for r in v.verify(dup)["reasons"])
    summ = text.replace("case=C5_COPY_TIMING,done=100,integ_fail=0", "case=C5_COPY_TIMING,done=100,integ_fail=2")
    assert any("integ_fail=2" in r for r in v.verify(summ)["reasons"])


def test_c6_incomplete_is_reported_not_fatal():
    text = synth().replace("c6_complete=1", "c6_complete=0")
    rep = v.verify(text)
    assert rep["verdict"] == "PASS" and rep["c6_complete"] == "0"


def _rich_log() -> str:
    t = lambda ms: str(int(ms * 46875))  # noqa: E731
    f = {
        "C0_BLOCK": lambda i: f"lba=9000,total_ticks={t(0.89)}",
        "C1_ASYNC_ALONE": lambda i: (f"lba=9000,set_ticks={t(0.02)},issue_ticks={t(0.01)},issue_all_ticks={t(0.03)},"
                                     f"busy_ticks={t(0.8)},copy_ticks={t(0.04)},total_ticks={t(0.87)},polls=9"),
        "C5_COPY_TIMING": lambda i: f"lba=9000,fast_ticks={t(0.29)},slow_ticks={t(0.9)}",
    }
    for size, d in (("4K", 0.285), ("16K", 1.12), ("64K", 4.44)):
        f[f"C2_DMA_ALONE_{size}"] = lambda i, d=d: f"chunk=0,dma_ticks={t(d)},total_ticks={t(d)}"
        busy = 1 if size == "4K" else 0
        tot = 0.87 if size == "4K" else d + 0.08
        f[f"C3_OVERLAP_BRAM_{size}"] = lambda i, d=d, busy=busy, tot=tot: (
            f"chunk=0,lba=9000,dma_ticks={t(d)},busy_at_first_poll={busy},total_ticks={t(tot)}")
    for kind in ("contig", "scatter"):
        f[f"C4_TOKEN8_{kind}"] = lambda i: (f"first=S,serial_ticks={t(78.1)},overlap_ticks={t(71.7)},"
                                            f"overlap_drain_ticks=0,overlap_issued_in_stream=8")
    f["C6_SDRAM_TARGET_ALONE"] = lambda i: "lba=9000,issue_rc=0,poll_rc=1,first_poll_busy=1,landed=1"
    f["C6_SDRAM_TARGET_OVERLAP"] = lambda i: "lba=9000,issue_rc=0,poll_rc=1,first_poll_busy=1,landed=1"
    lines = [synth().splitlines()[1], "T64BENCH,OVERLAP_BEGIN,1"]
    for case, n in {**v.CASES, **v.EXPLORATORY}.items():
        for i in range(n):
            lines.append(f"T64BENCH,OVL_TRIAL,case={case},idx={i},{f[case](i)},integ=1,dom1=1")
        lines.append(f"T64BENCH,OVL_SUMMARY,case={case},done={n},integ_fail=0")
    lines.append("T64BENCH,OVERLAP_DONE,pass=1,dom1_bad=0,c6_complete=1")
    return "\n".join(lines)


def test_scorer_runs_on_frozen_predictions():
    import json
    import score_sd_pi_overlap as s
    text = _rich_log()
    assert v.verify(text)["verdict"] == "PASS"
    m = s.metrics(text)
    preds = json.loads(s.PRED.read_text())["predictions"]
    rows = s.score(m, preds)
    assert len(rows) == len(preds) and all(r["measured"] is not None for r in rows)
    by = {r["id"]: r["verdict"] for r in rows}
    assert by["P6"] == "HIT" and by["P8a"] == "HIT" and by["P15"] == "HIT"
    assert abs(m["c4_contig_saved_p50_ms"] - 6.4) < 0.01
