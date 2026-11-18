#!/usr/bin/env python3
"""Tests: vectorized RSP emulation == lane-level scalar references (b-5fbif.8).
Run: python -m pytest -q experiments/quant_sweep/test_rsp_numerics.py   (or python this_file.py)"""
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsp_numerics as R  # noqa: E402


def _lane_dot(a, w):
    return float(sum(x * y for x, y in zip(a, w)))


def test_vmulf_vd16_and_acc32_match_scalar_chain():
    rng = random.Random(1)
    edges = [-32768, -32767, -1, 0, 1, 32767]
    for trial in range(400):
        n = rng.choice([1, 2, 8, 32, 64])
        if trial % 4 == 0:
            a = [rng.choice(edges) for _ in range(n)]; w = [rng.choice(edges) for _ in range(n)]
        else:
            a = [rng.randint(-32768, 32767) for _ in range(n)]; w = [rng.randint(-32768, 32767) for _ in range(n)]
        vd, hi, _ = R.ref_vmulf_chain(a, w)
        d = torch.tensor([_lane_dot(a, w)], dtype=torch.float64)
        v, unit, sat = R.readout(d, 'vd16')
        assert int(v) == vd and unit == 32768.0
        v2, _, _ = R.readout(d, 'acc32')
        assert int(v2) == hi
        assert bool(sat) == (hi != vd)


def test_vmulf_minus_one_squared_saturates():
    vd, hi, acc = R.ref_vmulf_chain([-32768], [-32768])
    assert acc == 2 ** 31 + 0x8000 and hi == 32768 and vd == 32767
    v, _, sat = R.readout(torch.tensor([2.0 ** 30]), 'vd16')
    assert int(v) == 32767 and bool(sat)


def test_vmudh_exact_matches_scalar_and_wraps_32():
    rng = random.Random(2)
    for _ in range(300):
        n = rng.choice([1, 8, 64, 128])
        a = [rng.randint(-32768, 32767) for _ in range(n)]; w = [rng.randint(-32768, 32767) for _ in range(n)]
        vd, hi, _ = R.ref_vmudh_chain(a, w)
        v, unit, sat = R.readout(torch.tensor([_lane_dot(a, w)], dtype=torch.float64), 'exact')
        assert int(v) == hi and unit == 1.0
        assert bool(sat) == (hi != _lane_dot(a, w))


def test_48bit_accumulator_wraps():
    n = 70000  # 70000 * 2^31 > 2^47
    vd, hi, acc = R.ref_vmulf_chain([-32768] * n, [-32768] * n)
    v, _, _ = R.readout(torch.tensor([float(n) * 2 ** 30], dtype=torch.float64), 'acc32')
    assert int(v) == hi
    assert acc == R._wrap(n * 2 ** 31 + 0x8000, 48)


def test_unpack_lpv_luv_positions():
    rng = random.Random(3)
    for _ in range(1000):
        word = rng.randint(0, 0xFFFF)
        assert R.ref_unpack_nibbles(word) == [(word >> (4 * j)) & 15 for j in range(4)]
    for b in range(256):
        assert R.ref_lpv(b) == (b - 256 if b > 127 else b) * 256
        assert R.ref_luv(b) == b * 128
    # two's-complement nibble masked in place at bits 15:12 reads as code<<12
    for code in range(-8, 8):
        word = (code & 15) << 12
        assert R._wrap(word & 0xF000, 16) == code << 12


def test_production_w4_contract_floor_q6():
    torch.manual_seed(0)
    k, n, t = 256, 16, 5
    w = torch.randn(n, k)
    qw = R.quantize_rtn(w, R.FORMATS['w4_g64'])
    x = torch.randn(t, k)
    c = R.Contract(act_qmax=8191, mac='exact', headroom=0)
    y = R.rsp_gemv(x, qw, c)
    a, sx = R.quantize_act(x, 8191)
    # C reference: out[r] = sum_g floor(D[r,g]*S/512), D = sum(n*act) - 8*sum(act) with n = w+8
    nib = qw.codes + 8
    for ti in range(t):
        for r in range(n):
            tot = 0
            for g in range(k // 64):
                aa = a[ti, 64 * g:64 * g + 64]
                d = int((nib[r, 64 * g:64 * g + 64] * aa).sum() - 8 * aa.sum())
                s = int(qw.scode[r, g, 0])
                prod = d * s
                tot += prod // 512  # python floor division == floor toward -inf
            ref = tot * (512.0 / 32767.0) * float(qw.base[r, 0, 0]) * float(sx[ti, 0])
            assert abs(float(y[ti, r]) - ref) <= 1e-5 * max(1.0, abs(ref))
    yf = x @ qw.dequant().float().T
    assert torch.allclose(y, yf, rtol=0, atol=0.05 * float(yf.abs().max()))


def test_vd16_clamps_without_headroom_and_calibration_fixes_it():
    torch.manual_seed(1)
    lin = torch.nn.Linear(256, 32, bias=False)
    lin.weight.data = torch.randn(32, 256) * 0.05
    x = torch.randn(4, 256) + 2.0  # aligned activations -> large dots
    qw = R.quantize_rtn(lin.weight.data, R.FORMATS['w8_lpv_row'])
    m = R.RSPLinear(lin, qw, R.Contract(32767, 'vd16', None, None))
    m.calibrating = True; m(x); m.calibrating = False
    m.set_headroom_from_peak()
    y = m(x)
    assert m.stats['sat'] == 0
    ref = x @ qw.dequant().float().T
    assert (y - ref).abs().max() < 0.02 * ref.abs().max()


def test_gptq_beats_rtn_on_correlated_inputs():
    torch.manual_seed(2)
    k, n = 128, 64
    base = torch.randn(4096, 16)
    x = base @ torch.randn(16, k) + 0.1 * torch.randn(4096, k)
    w = torch.randn(n, k)
    h = (x.double().T @ x.double())
    for name in ('w4_g32', 'w3o_g32', 't_g32', 'bfp4_e3_g16', 'nf4_g32', 'w8_lpv_row'):
        f = R.FORMATS[name]
        e_rtn = ((x @ (R.quantize_rtn(w, f).dequant().float() - w).T) ** 2).mean()
        e_gptq = ((x @ (R.quantize_gptq(w, h, f).dequant().float() - w).T) ** 2).mean()
        assert e_gptq < e_rtn, (name, float(e_gptq), float(e_rtn))


def test_codes_on_grid_and_scale_codes():
    torch.manual_seed(3)
    w = torch.randn(8, 64)
    for name, f in R.FORMATS.items():
        qw = R.quantize_rtn(w, f)
        assert set(qw.codes.unique().tolist()) <= set(f.lv.tolist()), name
        if f.scale == 'q6':
            assert qw.scode.min() >= 1 and qw.scode.max() <= 32767
        if f.scale == 'shift':
            assert qw.scode.min() >= 0 and qw.scode.max() <= 2 ** f.ebits - 1


def test_twos_complement_grids_do_not_clip_positive_extreme():
    """Regression (b-5fbif.8): int4 -8..7 / int3 -4..3 scales must use the level usable on both sides (7 / 3),
    so a group's largest positive weight is represented exactly by min-max RTN."""
    torch.manual_seed(4)
    w = torch.randn(16, 64)
    for name in ('w4m_g32', 'w3m_g32'):
        f = R.FORMATS[name]
        qw = R.quantize_rtn(w, f)
        wg = w.double().view(16, -1, 32)
        dq = qw.dequant().view(16, -1, 32)
        pos = wg.amax(-1) == wg.abs().amax(-1)
        err = (dq.amax(-1) - wg.amax(-1)).abs() / wg.abs().amax(-1)
        assert float(err[pos].max()) < 1e-3, (name, float(err[pos].max()))


def test_near_zero_rows_quantize_to_zero_not_nan():
    """b-5fbif.11: Falcon mamba.in_proj has output rows with amax 1e-37..1e-16 (layers.11 rows 476/1244,
    layers.22 rows 99/867, lanes-854). An fp16 row base rounds those to 0; the scale must be floored
    (2**-14) and the row must dequantize to exact zeros, never NaN/inf."""
    torch.manual_seed(5)
    w = torch.randn(8, 128) * 1e-3
    w[0] = torch.randn(128) * 1e-19
    w[1] = torch.randn(128) * 1e-30
    w[2] = 0.0
    eye = torch.eye(128).double()
    for name in ('w4_g32', 'w4_g64', 'w8_g32', 'w8_lpv_row', 'bfp4_e3_g16', 'c4_g32',
                 'w3_g32', 'w2o_g16', 't_g32'):
        f = R.FORMATS[name]
        for q in ('rtn', 'gptq'):
            qw = R.quantize_rtn(w, f) if q == 'rtn' else R.quantize_gptq(w, eye, f)
            dq = qw.dequant()
            assert torch.isfinite(dq).all(), (name, q)
            assert float(dq[:3].abs().max()) < 1e-6, (name, q, float(dq[:3].abs().max()))
        # whole-matrix underflow (every row base rounds to 0 in fp16): GPTQ's up-front row base too
        tiny = torch.randn(4, 128) * 1e-20
        qw = R.quantize_gptq(tiny, eye, f)
        assert torch.isfinite(qw.dequant()).all() and float(qw.dequant().abs().max()) < 4 * R.SCALE_FLOOR, (name, 'tiny')
    st = '/Volumes/NVM/models/huggingface/hub/models--tiiuae--Falcon-H1-Tiny-90M-Instruct/snapshots/e6389502a0b12cd8da894b395ba5bf7436873b16/model.safetensors'
    if Path(st).exists():
        from safetensors import safe_open
        with safe_open(st, 'pt') as fh:
            row = fh.get_slice('model.layers.11.mamba.in_proj.weight')[476].float().unsqueeze(0)
        assert float(row.abs().max()) < 1e-10
        for name in ('w4_g64', 'w8_g32', 'c4_g32'):
            qw = R.quantize_rtn(row, R.FORMATS[name])
            assert torch.isfinite(qw.dequant()).all() and float(qw.scode.min()) >= 0, name


def test_companded_levels_are_monotone_and_zero_free():
    lv = R.FORMATS['c4_g32'].lv
    assert len(lv) == 15 and (lv[1:] > lv[:-1]).all() and float(lv[7]) == 0.0
    assert abs(float(lv[-1]) - 32767) < 2 and abs(float(lv[0]) + 32767) < 2


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
