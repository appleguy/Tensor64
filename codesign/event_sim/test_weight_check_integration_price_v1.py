"""Tests for the production-path per-pack weight check what-if (weight_check_integration_price_v1)."""
from pathlib import Path

import pytest
from .calibration_inputs import calibration_available

from . import weight_check_integration_price_v1 as w
from .freeze_shape import BROOT


def test_tile_classes_match_matrix_shapes():
    # 32 rows x 64 cols per tile; matrices 512x512, 128x512 (x2), 512x512, 1344x512 (x2), 512x1344 (SOURCE e2e_core.c:22-23)
    rows = [512, 128, 128, 512, 1344, 1344, 512]
    cols = [512, 512, 512, 512, 512, 512, 1344]
    tiles = [r // 32 * (c // 64) for r, c in zip(rows, cols)]
    assert tiles == [128, 32, 32, 128, 336, 336, 336]
    assert sum(tiles) == 1328 and set(tiles) == set(w.TILE_CLASSES)


def test_tiles_per_token_k_and_v_only_in_loop_zero():
    # e2e_core.c e_step: Wk and Wv run only for r == 0, so 10 packs x (7 matrices + 5 matrices) = 120 commands/token
    full, no_kv = 1328, 1328 - 32 - 32
    assert 10 * (full + no_kv) == 25_920
    assert 10 * (7 + 5) == 120


def test_classify_rejects_head_and_accepts_body():
    assert w.classify(24_250) == 32
    assert w.classify(94_500) == 128
    assert w.classify(243_500) == 336
    assert w.classify(1_480_000) is None      # resident 8192-row head, not streamed


def test_cpu_inputs_in_expected_range():
    assert 28_000 < w.CPU_PACK_TICKS < 30_000      # about 0.62 ms per pack
    assert w.CPU_CMD_TICKS == 70


@pytest.mark.skipif(not calibration_available(Path(BROOT)), reason="Private captures not present")
def test_all_arm_is_about_33_ms_and_serial():
    r = w.main()
    arm = r["arms"]["all"]
    assert arm["streamed_gemv_per_token"] == 120 and arm["tiles_per_token"] == 25_920
    assert 32.0 < arm["delta_ms_per_token"] < 35.0
    assert arm["fence_block_ms_per_token"] == 0
    parts = r["arms"]["rsp_body_plus_dma"]["delta_ms_per_token"] + r["arms"]["cpu_check_only"]["delta_ms_per_token"]
    assert abs(parts - arm["delta_ms_per_token"]) < 0.2     # additive: nothing is hidden in SIM-TICK
