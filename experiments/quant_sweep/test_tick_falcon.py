#!/usr/bin/env python3
"""Focused analytical timing regression; no hardware timing claim."""
import tick_falcon as T
from codesign.event_sim import checkpoint_tick as C, quant_decode_cost as Q


def test_falcon_nonmatrix_prices_follow_corrected_tick():
    model = C.load_geometries()["tiiuae/Falcon-H1-Tiny-90M-Instruct"]
    events = {e["name"]: e["ms"] for e in C.predict(model, 64)["events"]}
    assert abs(T.attention_ms() - sum(v for k, v in events.items() if k.startswith("attention_"))) < 1e-9
    assert 431 < T.attention_ms() < 433
    assert T.plan_cost({"default": "w8_g32"})["token_ms"] == 5693.43


def test_each_matrix_and_tied_head_priced_once():
    assert T.SP_DMA_BYTES_PER_S == Q.SP_DMA_BYTES_PER_S
    assert T.SP_DMA_PI_SLOWDOWN == Q.SP_DMA_PI_SLOWDOWN
    assert set(T.FIXED_MS) == {'mamba'}
    for fmt in ('w4_g32', 'w8_g32'):
        result = T.plan_cost({'default': fmt})
        body = sum(T.mat_cost(fmt, out, inp)['bytes'] for _, out, inp in T.MATS) * T.LAYERS
        head = T.mat_cost('w8_lpv_row', T.HEAD[1], T.HEAD[2])['bytes']
        assert result['bytes'] == body + head
        assert abs(result['pi_ms'] - (body + head) * T.PI_TICKS_PER_BYTE / T.TICKS_PER_MS) < 0.01
        expected = result['weights_ms_overlap'] + result['attention_ms'] + T.FIXED_MS['mamba']
        assert abs(result['token_ms'] - expected) < 0.02


def test_hadamard_rotation_priced_per_matrix_input():
    assert abs(T.hadamard_ms(512) - 0.009216) < 1e-12
    assert abs(T.hadamard_ms(768) - 0.012288) < 1e-12
    baseline = T.plan_cost({'default': 'w4_g64'})
    rotated = T.plan_cost({'default': 'w4_g64'}, had=True)
    expected = round(T.LAYERS * sum(T.hadamard_ms(i) for _, _, i in T.MATS), 2)
    assert expected > 1
    assert rotated['had_ms'] == expected
    assert abs(rotated['token_ms'] - baseline['token_ms'] - expected) < 0.011


if __name__ == '__main__':
    test_each_matrix_and_tied_head_priced_once()
    print('ok test_each_matrix_and_tied_head_priced_once')
    test_hadamard_rotation_priced_per_matrix_input()
    print('ok test_hadamard_rotation_priced_per_matrix_input')


def test_partial_codebook_scope_and_serial_sum():
    w4 = T.plan_cost({'default': 'w4_g32'})
    cubic = T.plan_cost({'default': 'w4c3_g32'})
    assert cubic['bytes'] == w4['bytes'] == 58_856_576
    assert cubic['sp_ms'] == w4['sp_ms']  # no invented expanded stream
    for f in T.UNPRICED_DECODE:
        r = T.plan_cost({'default': f})
        assert r['unpriced'] == [f]
        assert r['token_ms_serial'] is None
    assert abs(w4['token_ms_serial'] - sum(w4[k] for k in (
        'pi_ms', 'sp_ms', 'rsp_ms', 'attention_ms', 'fixed_ms', 'had_ms'))) < 0.03


def test_unknown_decode_does_not_erase_already_accounted_rsp(monkeypatch):
    monkeypatch.setitem(T.PRICE, 'compute_heavy', (4, 32, 2, 2, lambda _: 10, 'synthetic', 1.0))
    r = T.plan_cost({'default': 'compute_heavy', (0, 'q_proj'): 'w4c3_g32'})
    assert r['bound'] == 'rsp_ms'
    assert r['weights_ms_overlap'] == r['rsp_ms']
    assert r['unpriced'] == ['w4c3_g32']


def test_registry_has_no_missing_falcon_layout():
    import ast
    from pathlib import Path

    doc = ast.parse(Path(T.__file__).with_name('rsp_numerics.py').read_text())
    declaration = next(s for s in doc.body if isinstance(s, ast.AnnAssign) and
                       isinstance(s.target, ast.Name) and s.target.id == 'FORMATS')
    ids = {s.args[0].value for s in declaration.value.generators[0].iter.elts}
    assert len(ids) == 27
    assert ids == T.PRICE.keys() - {'fp32', 't158_row'}
