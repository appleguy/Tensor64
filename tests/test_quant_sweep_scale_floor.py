import sys, pathlib, torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'experiments/quant_sweep'))
import quant_sweep as qs


def old_pc(w):  # pre-fix q_int8_pc: fp16 scale underflows to 0 for near-zero rows
    s = (w.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12).half().float()
    return torch.round(w / s).clamp(-128, 127) * s


def _w():
    w = torch.randn(8, 128) * 0.05
    w[3] *= 1e-16; w[3, ::2] = 0  # Falcon mamba.in_proj layers 11/22 rows (absmax 1e-16..1e-37, with exact zeros): scale -> fp16 0, 0/0 = NaN
    return w


def test_old_formula_nan():
    assert torch.isnan(old_pc(_w())).any()


def test_int8_pc_finite_and_accurate():
    w = _w(); q = qs.gq(w, 8, 0)
    assert torch.isfinite(q).all()
    assert (q[3].abs() <= 2 ** -14 * 128).all()
    assert (q - w)[[0, 1, 2]].abs().max() <= w[[0, 1, 2]].abs().amax(1).max() / 127


def test_int4_g64_and_g32_finite():
    w = _w()
    for b, g in ((4, 64), (4, 32), (8, 32)):
        assert torch.isfinite(qs.gq(w, b, g)).all()
