"""Pre-register lever3/lever6 console ABBA predictions before reading outcomes.

This reads existing lane model receipts but NEVER reads new hardware results.
A completed A-B-B-A capture can later be evaluated with --observed. Numeric
zero in an incomplete Tick model must not become a physical prediction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent.parent
L3_SOURCE = BASE / 'binding_chain_750/lever3/TICK.json'
L6_SOURCE = BASE / 'binding_chain_750/lever6/SCENARIOS.json'


def preregister(l3: dict, l6: dict, *, digests: dict | None = None) -> dict:
    v = l3['rungs']['a_vsum']
    scenarios = l6['scenarios']
    return {
        'schema': 'tick-g3-heldout-prereg-v1',
        'source_sha256': digests or {},
        'console_trace_reference_ms': l3['physical_baseline_ms'],
        'lever3_vsum': {
            'reference': 'codesign/binding_chain_750/lever3/TICK.json:rungs.a_vsum',
            'variant': 'single 256-position ValueDot versus two 128-position ValueDots',
            'predicted_delta_on_minus_off_ms': v['delta_tick_ms'],
            'off_model_ms': v['off_tick_ms'],
            'on_model_ms': v['on_tick_ms'],
            'conditional_absolute_console_ms': v['physical_anchor_conditional_ms'],
            'removed_cpu_ms_if_fully_exposed': l3['v_cpu_work_removed_if_exposed_ms'],
            'unpriced_in_source_model': l3['unpriced_events_zero_diagnostic'],
            'prediction_kind': 'conditional critical-path sensitivity, not physical confidence interval',
            'uncertainty_interval_ms': None,
            'reason_interval_unavailable': l3['uncertainty'],
            'rejection_gates': ['128/128 exact token/logit CRC parity',
                                'all memory guards pass', 'no DMA fault',
                                'matched ABBA physical configuration and temperature'],
            'expected_physical_sign_is_proven': False,
        },
        'lever6_route_wakeup': {
            'reference': 'codesign/binding_chain_750/lever6/SCENARIOS.json',
            'variant': 'one guarded chain_poll_guarded after route publication',
            'predicted_delta_on_minus_off_ms': None,
            'point_price_for_extra_poll_ms': None,
            'meaning': 'unidentifiable with missing route publish, ring retirement, hardware PI idle and poll timing',
            'model_fourth_ring_slot_gain_ms': l6['tick_four_slot_cadence_gain_ms'],
            'fourth_ring_slot_is_NOT_route_wakeup': True,
            'observed_ring_nontransfer_ms': l6['observed_trace_stable_mean']['ring_nontransfer_ms'],
            'observed_nontransfer_is_NOT_PI_idle': True,
            'hypothetical_scenarios_NOT_predictions': [
                {'recovered_long_gap_fraction': s['long_gap_recovered_fraction'],
                 'assumed_extra_cpu_ms': s['new_unhidden_cpu_ms'],
                 'projected_wall_ms': s['projected_wall_ms']}
                for s in scenarios
            ],
            'uncertainty_interval_ms': None,
            'rejection_gates': ['128/128 exact token/logit CRC parity',
                                'all memory guards pass', 'no DMA fault',
                                'control/on/on/control physical ABBA in matched sessions',
                                'cause probe shows route eligibility and actual PI owner'],
        },
        'evaluation_contract': {
            'input_schema': {'lever3_vsum': [{'arm': 'A', 'token_ms': 0, 'tokens': 128, 'crc_parity': True}],
                             'lever6_route_wakeup': [{'arm': 'A', 'token_ms': 0, 'tokens': 128, 'crc_parity': True}]},
            'arm_order': ['A', 'B', 'B', 'A'],
            'A': 'baseline', 'B': 'opt-in',
            'delta': 'mean(B)-mean(A); negative = faster',
            'error_bar': 'unavailable from a single ABBA quartet; repeat independent quartets and report variation',
        }
    }


def evaluate_one(pred: dict, arms: list[dict]) -> dict:
    """Strict parity and ordering first; do not hide failing runs in averages."""
    if [x.get('arm') for x in arms] != ['A', 'B', 'B', 'A']:
        raise ValueError('expected one A-B-B-A quartet, do not reorder captures')
    if any(type(x.get('tokens')) is not int or x['tokens'] < 128 or
           x.get('crc_parity') is not True for x in arms):
        raise ValueError('incomplete 128-token parity / guard gate')
    values = [x.get('token_ms') for x in arms]
    if any(type(x) not in (int, float) or x <= 0 for x in values):
        raise ValueError('missing positive physical token_ms')
    a = mean((values[0], values[3]))
    b = mean((values[1], values[2]))
    delta = b - a
    expected = pred['predicted_delta_on_minus_off_ms']
    return {'status': 'PHYSICAL_OBSERVED_NOT_STATISTICALLY_CERTIFIED',
            'control_mean_ms': a, 'opt_in_mean_ms': b,
            'observed_delta_on_minus_off_ms': delta,
            'conditional_prediction_ms': expected,
            'model_residual_ms': (delta - expected) if expected is not None else None,
            'confidence_interval_ms': None,
            'n_abba_quartets': 1}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--observed', type=Path,
                    help='optional future A-B-B-A results; never used when making prediction')
    args = ap.parse_args()
    l3_raw, l6_raw = L3_SOURCE.read_bytes(), L6_SOURCE.read_bytes()
    pre = preregister(json.loads(l3_raw), json.loads(l6_raw), digests={
        str(L3_SOURCE.relative_to(BASE)): hashlib.sha256(l3_raw).hexdigest(),
        str(L6_SOURCE.relative_to(BASE)): hashlib.sha256(l6_raw).hexdigest(),
    })
    if args.observed:
        physical = json.loads(args.observed.read_text())
        pre['observed'] = {
            key: evaluate_one(pre[key], physical[key])
            for key in ('lever3_vsum', 'lever6_route_wakeup')
        }
    args.out.write_text(json.dumps(pre, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'vsum_delta_ms': pre['lever3_vsum']['predicted_delta_on_minus_off_ms'],
                      'route_delta_ms': pre['lever6_route_wakeup']['predicted_delta_on_minus_off_ms'],
                      'source_sha256': pre['source_sha256']}, sort_keys=True))


if __name__ == '__main__':
    main()
