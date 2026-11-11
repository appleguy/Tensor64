"""Targeted decode-budget and PI-contention sensitivity; no physical claims."""
from __future__ import annotations

import argparse
from dataclasses import replace
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from .analyze_path_2toks import (
    ROOT, fingerprints, load_scenario_file, make_context, run_scenario,
)

STUDY = ROOT / 'docs/research_notes/2026-11-11_path_to_2toks'
STRESS = Fraction(163667, 157845)


def integer_decode_limit(evaluate, *, target_ms=500, high=256):
    """Binary search a monotone sensitivity, retaining its observed bracket.

    This is an implementation budget under a model, not a physical bound.
    Sampled monotonicity is checked; unsampled scheduling anomalies are not
    ruled out. Callers expose every evaluated point for review.
    """
    observed = {}

    def value(ticks):
        if ticks not in observed:
            observed[ticks] = evaluate(ticks)
        ordered = sorted(observed)
        if any(observed[a] > observed[b] for a, b in zip(ordered, ordered[1:])):
            raise ValueError('sampled decode sensitivity is nonmonotone')
        return observed[ticks]

    if value(0) > target_ms:
        return dict(max_passing_ticks=None, first_failing_ticks=0, observed=observed)
    if value(high) <= target_ms:
        return dict(max_passing_ticks=high, first_failing_ticks=None, observed=observed,
                    note='upper search budget still passes; maximum not found')
    low = 0
    while high - low > 1:
        middle = (low + high) // 2
        if value(middle) <= target_ms:
            low = middle
        else:
            high = middle
    return dict(max_passing_ticks=low, first_failing_ticks=high,
                observed=dict(sorted(observed.items())))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    q3_file = STUDY / 'q3_residency_scenarios.json'
    lossless_file = STUDY / 'measured_encoding_scenarios.json'
    q3 = load_scenario_file(q3_file)['q3_ring_cache_decode0']
    lossless = load_scenario_file(lossless_file)['zlib_fast_cache_decode64']
    context = make_context(2)
    before = fingerprints()
    before[str(Path(__file__).resolve().relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    results = {}

    def run(scenario):
        if scenario.name not in results:
            result = run_scenario(context, scenario)
            results[scenario.name] = result
            print(json.dumps({'name': scenario.name, 'cadence_ms': result['cadence_ms']}), flush=True)
        return results[scenario.name]['cadence_ms']

    nominal = integer_decode_limit(
        lambda ticks: run(replace(q3, name=f'q3_limit_{ticks}',
                                  decode_extra_group_ticks=ticks)))
    for extra in sorted({0, 32, nominal['max_passing_ticks']} - {None}):
        run(replace(q3, name=f'q3_pi_stress_decode{extra}',
                    pi_slope=str(Fraction(q3.pi_slope) * STRESS),
                    decode_extra_group_ticks=extra))
    run(replace(lossless, name='unavailable_four_cycle_zlib_cache_decode64',
                pi_slope='2/3'))
    after = fingerprints()
    after[str(Path(__file__).resolve().relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    if changed:
        raise RuntimeError('source changed during frontier run: ' + ', '.join(changed))
    report = dict(
        schema='tensor64-path-2toks-frontier-v1',
        evidence_class='MODELED priced-only; no certified hardware or quality bound',
        command='python3 -m codesign.tick_e2e.analyze_path_2toks_frontier --output PATH',
        source_sha256=before, source_changed_during_run=changed,
        scenario_file_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (q3_file, lossless_file)},
        nominal_decode_limit=nominal,
        stress_factor=str(STRESS), stress_percent=float((STRESS-1)*100),
        stress_scope='Measured synthetic PI with SP-DMA stress / idle ratio 163667/157845; a sensitivity input, not a production contention bound. Request intercept is unchanged.',
        four_cycle_scope='Hypothetical slope2/3; no working timing-closed four-cycle gateware or demonstrated stable read aperture. Frontier only.',
        limitations=['Every baseline unpriced service remains diagnostic-zero.',
                     'Nominal decode limit assumes observed monotonic scheduling continues between sampled points.',
                     'No complete compressed-tile prefix ABI, gather cost or additional queue cost is modeled.',
                     'Q3 quality and native decoder cost remain unvalidated.',
                     'Finite two-token cadence, with selected three-token checks in tick_three_token.json.'],
        scenarios=list(results.values()))
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print('wrote ' + str(args.output), flush=True)


if __name__ == '__main__':
    main()
