"""Vocab what-if gate: V=8192 is an exact identity, only the token tail changes, brackets are ordered."""
import pytest
from .calibration import calibrate
from .capacity import run_dense
from .freeze_shape import BROOT, BSESSIONS
from .vocab_whatif import (vocab_transform, whatif_row, int4_bytes, head_resident_bytes,
                           _tail_mask, V0)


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
