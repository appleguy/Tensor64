import numpy as np
import scan_precision as sp


def test_overlay_step_matches_rsp_formula():
    assert sp.overlay_step(1000, 16384, 0, 0) == 500
    assert sp.overlay_step(0, 0, 32767, 32767) == (32767 * 32767 + 0x4000) >> 15
    # tiny states of either sign stay at +-1 LSB for a slow decay (floor rounding): a noise floor, not a decay
    assert sp.overlay_step(1, 32767, 0, 0) == 1
    assert sp.overlay_step(-1, 32767, 0, 0) == -1


def test_16_bit_state_tracks_float_and_8_bit_does_not():
    rng = np.random.default_rng(7)
    H, P, N, T = 4, 8, 16, 128
    dt, r, x, B, C = sp.draw(rng, H, P, N, T)
    c = dt[:, :, None] * x
    yf, hmax = sp.float_scan(r, c, B, C, H, P, N, T)
    y16, _ = sp.fixed_scan(r, c, B, C, hmax, 0.5, 16, H, P, N, T)
    y8, _ = sp.fixed_scan(r, c, B, C, hmax, 0.5, 8, H, P, N, T)
    assert sp.rel_rms(y16, yf) < 3e-3
    assert sp.rel_rms(y8, yf) > 10 * sp.rel_rms(y16, yf)
