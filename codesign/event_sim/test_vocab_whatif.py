"""Vocab what-if gate: V=8192 is an exact identity, only the token tail changes, brackets are ordered."""
import pytest
from .calibration import calibrate
from .capacity import run_dense
from .freeze_shape import BROOT, BSESSIONS
from .vocab_whatif import (vocab_transform, whatif_row, int4_bytes, head_resident_bytes,
                           _tail_mask, V0, probe_ratio_check, FACTOR_REQUANT_TICKS, e2e_read_path_check)


def test_int4_bytes_match_cost_table():
    # Private STUDENT_TOKENIZER_COST.json: 8K/12K/16K packed weight bytes.
    assert [int4_bytes(v, 512) for v in (8192, 12288, 16384)] == [2113536, 3170304, 4227072]
    assert head_resident_bytes(16384, "factor128") < head_resident_bytes(V0, "dense")


def test_identity_at_8192_is_run_dense():
    a = run_dense(5, 2, 1344, 1.0, "p5_sd8_hold_steady")["wall_ms"]
    b = run_dense(5, 2, 1344, 1.0, "p5_sd8_hold_steady", transform=vocab_transform(V0))["wall_ms"]
    assert a == b


def test_only_the_token_tail_changes():
    cal = calibrate("p5_sd8_hold_steady", capture_root=BROOT, sessions=BSESSIONS)
    out = vocab_transform(16384)(cal)
    mask = _tail_mask(cal.program)
    changed = [i for i, (x, y) in enumerate(zip(cal.program, out.program)) if x != y]
    assert changed and all(mask[i] for i in changed)
    assert len(out.program) == len(cal.program)
    ids = [k for k in cal.rsp_ticks if out.rsp_ticks[k] != cal.rsp_ticks[k]]
    assert 0 < len(ids) <= 4        # one head GEMV per measured token
    assert all(out.rsp_ticks[k] == round(cal.rsp_ticks[k] * 2) for k in ids)


def test_monotone_and_bracketed():
    base = whatif_row(5, 1344, 8192, 1.0)["wall_ms_token"]
    lo = whatif_row(5, 1344, 12288, 1.0, "dense", "fixed")["wall_ms_token"]
    hi = whatif_row(5, 1344, 12288, 1.0, "dense", "linear")["wall_ms_token"]
    big = whatif_row(5, 1344, 16384, 1.0, "dense", "fixed")["wall_ms_token"]
    assert base < lo <= hi < big


def test_rejects_untiled_vocab():
    with pytest.raises(ValueError):
        vocab_transform(12000)


def test_model_ratios_match_console_probe():
    # factorised_head_probe medians (ROM af1a65418e1d): RSP MAC-linear within 2% (observed 1.0-1.4% high), V-linear CPU terms within 3%.
    for r in probe_ratio_check():
        assert abs(r["rsp_probe_ratio"] / r["rsp_model_ratio"] - 1) < 0.02, r
        assert abs(r["unpack_probe_ratio"] / r["v_ratio"] - 1) < 0.03, r
        assert abs(r["epilogue_probe_ratio"] / r["v_ratio"] - 1) < 0.01, r


def _head_stage_delay(cal, out):
    mask = _tail_mask(cal.program)
    stage, got = None, []
    for i, ins in enumerate(out.program):
        if mask[i] and ins.kind == "STAGE_BEG":
            stage = ins.detail
        if mask[i] and stage == "head" and ins.kind == "STAGE_END":
            got.append(ins.delay)
        if ins.kind == "STAGE_END":
            stage = None
    return got


def test_factorised_head_cpu_does_not_shrink_with_the_head():
    cal = calibrate("p5_sd8_hold_steady", capture_root=BROOT, sessions=BSESSIONS)
    dense = _head_stage_delay(cal, vocab_transform(16384, "dense", "linear")(cal))
    fact = _head_stage_delay(cal, vocab_transform(16384, "factor128", "linear")(cal))
    fixed = _head_stage_delay(cal, vocab_transform(16384, "factor128", "fixed")(cal))
    base = _head_stage_delay(cal, cal)
    assert dense and len(dense) == len(fact) == len(fixed) == len(base)
    assert [f - d for f, d in zip(fact, dense)] == [FACTOR_REQUANT_TICKS] * len(dense)
    assert [f - b for f, b in zip(fixed, base)] == [FACTOR_REQUANT_TICKS] * len(base)


def test_tick_head_cpu_matches_console_probe_of_the_e2e_read_path():
    # Tick's head-stage CPU time comes from the e2e console trace; the probe times the same read path independently
    # (cached alias + hit-invalidate + e2e unpack_dots). Cache-set placement moves the probe +-10% between blocks.
    rows = e2e_read_path_check()
    assert len(rows) == 5
    for r in rows:
        assert abs(r["cpu_model_over_probe"] - 1) < 0.10, r
        assert abs(r["inv_model_over_probe"] - 1) < 0.06, r
