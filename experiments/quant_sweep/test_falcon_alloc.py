#!/usr/bin/env python3
"""b-5fbif.22: why alloc_b4 (3.98 bpw, KL 9.9) looked worse than uniform W3 (KL 1.40).

Pieces ruled out here: format pack/unpack/scale (test_formats_*), plan dispatch (alloc_b4 = 198 W2o + 18 W3 matrices
exactly as planned). Broken piece: the additive per-block KL model (test_calibrated_prediction_*), plus that a 4 bpw
total with the W8 tied head leaves only the W2o corner (uniform W3 is 4.36 bpw, not comparable).
Run: python experiments/quant_sweep/test_falcon_alloc.py   (needs torch)
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import falcon_report as FR  # noqa: E402
import tick_falcon as T  # noqa: E402

DATA = HERE / 'testdata' / 'falcon_sens'
MEASURED_B4_KL = 9.9737   # summary.A.json alloc_b4 (ctx64 rerun: 9.9229)
MEASURED_B5_KL = 0.5057   # uniform W4 g64 (alloc_b5 selects w4 everywhere)


def _setup(tmp: Path):
    out = tmp / 'run'
    shutil.copytree(DATA, out)
    return out, FR.load_sens(out)


def test_formats_roundtrip_and_rsp_match_float():
    import torch
    import rsp_numerics as R
    torch.manual_seed(0)
    w = torch.randn(48, 128) * 0.05
    x = torch.randn(3, 128) * 0.5
    errs = []
    for f in ('w8_g32', 'w4_g64', 'w3_g32', 'w2o_g16'):
        q = R.quantize_rtn(w, R.FORMATS[f])
        lv = set(q.codes.flatten().tolist())
        assert lv <= set(R.FORMATS[f].lv.tolist()), f          # codes are on the format grid
        d = q.dequant().float()
        errs.append(float((d - w).norm() / w.norm()))
        y = R.rsp_gemv(x, q, R.Contract(32767, 'exact', None, 0), 2, {})   # packed RSP path == dequantized matmul
        yf = torch.nn.functional.linear(x, d)
        assert float((y - yf).norm() / yf.norm()) < 5e-4, f
    assert errs == sorted(errs), errs                          # W8 < W4 < W3 < W2o, no broken format


def test_calibrated_prediction_matches_measured_b4(tmp_path):
    out, sens = _setup(tmp_path)
    r = FR.allocate(out, 4.0, sens)
    assert r['formats'] == {'w2o_g16': 198, 'w3_g32': 18}, r['formats']   # the plan that was run
    assert r['predicted_dkl_additive'] < 0.5 * MEASURED_B4_KL              # additive sum is off by > 2x ...
    assert abs(r['predicted_kl'] - MEASURED_B4_KL) / MEASURED_B4_KL < 0.25  # ... the calibrated one is not
    assert r['feasible'] is False                                           # and 4 bpw cannot reach W8 quality


def test_calibrated_prediction_matches_measured_w4(tmp_path):
    out, sens = _setup(tmp_path)
    r = FR.allocate(out, 5.0, sens)
    assert r['formats'] == {'w4_g64': 216}
    assert abs(r['predicted_kl'] - MEASURED_B5_KL) / MEASURED_B5_KL < 0.25
    assert r['feasible'] is False


def test_additive_sums_disagree_between_partitions():
    d = json.loads((DATA / 'sens.w2o_g16.on.w8_g32.json').read_text())
    assert FR.additive_sum(d, 'type') > 1.4 * FR.additive_sum(d, 'block')   # same plan, two additive answers


if __name__ == '__main__':
    import tempfile
    import traceback
    fails = 0
    for name, t in sorted((k, v) for k, v in globals().items() if k.startswith('test_')):
        try:
            if 'tmp_path' in t.__code__.co_varnames[:t.__code__.co_argcount]:
                with tempfile.TemporaryDirectory() as d:
                    t(Path(d))
            else:
                t()
            print('PASS', name)
        except Exception:
            fails += 1
            print('FAIL', name, traceback.format_exc().strip().splitlines()[-1])
    sys.exit(1 if fails else 0)
