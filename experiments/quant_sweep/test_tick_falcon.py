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
