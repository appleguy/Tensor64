#!/usr/bin/env python3
"""Focused analytical timing regression; no hardware timing claim."""
import tick_falcon as T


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
    test_hadamard_rotation_priced_per_matrix_input()
    print('ok test_hadamard_rotation_priced_per_matrix_input')
