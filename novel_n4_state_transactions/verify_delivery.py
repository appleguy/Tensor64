#!/usr/bin/env python3
"""Read-only result/source integrity check; does not rerun expensive decoder cases."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text())


def main():
    main = load('results.json')
    full = load('arch-width-results.json')
    reset = load('reset-results.json')
    canonical = load('canonical-state-results.json')
    memory = load('memory-analysis.json')
    for result in (main, full, reset, canonical):
        assert result['status'] == 'PASS'
    for result in (main, full):
        for filename, digest in result['sources_sha256'].items():
            assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == digest, filename
    profiles = main['profiles'] + full['profiles']
    cases = [c for p in profiles for c in p['cases']] + reset['cases']
    assert all(c['status'] == 'PASS' for c in cases)
    assert len(cases) == 618, len(cases)
    assert {c['M'] for c in reset['resets']} == {1, 2, 4, 8}
    for row in reset['resets']:
        assert row['full_ring_reset_exact'] and row['post_EOS_reset_exact']
    controls = main['profiles'][0]['falsifiers']
    assert len(controls) == 6
    for control in controls:
        name = control['fault']
        repro = load('repro-' + name + '.json')
        if name == 'cropped_prefix_is_different_semantics':
            assert repro['outcome'] == 'NOT_A_REFERENCE' and repro['max_logit_abs_error'] > 0
        else:
            assert repro['outcome'] == 'REJECT_MUTANT' and repro['next_logits_match'] is False
            assert control['bad_state_sha256'] == repro['bad_state_sha256']
            assert control['correct_state_sha256'] == repro['correct_state_sha256']
    full_peak = full['profiles'][0]['peak_payload_and_logical_copy_accounting']['transaction_bytes']
    assert full_peak > memory['strict_budget_bytes']
    assert memory['buffering_policy_verdict'] == 'REJECT_FULL_SNAPSHOT_POLICY_FOR_STRICT_TIER'
    components = [c for row in canonical['full_prefix_state_checks'] for c in row['components']]
    assert len(components) == 259
    for path in HERE.glob('*.py'):
        ast.parse(path.read_text(), filename=str(path))
    result = dict(status='PASS', claim_class='HOST_SYNTHETIC_UNCLEAN', case_records=len(cases),
        candidate_prefix_state_comparisons=sum(p['exact_candidate_state_comparisons'] for p in profiles)
            + sum(len(c['candidate_comparisons']) for c in reset['cases']),
        canonical_output_route_checks=sum(len(p['canonical_full_prefix_checks']) for p in profiles)
            + len(reset['canonical_post_transaction']),
        canonical_state_cases=len(canonical['full_prefix_state_checks']),
        canonical_state_components=len(components),
        canonical_state_max_abs_error=max(c['max_abs_error'] for c in components),
        rejected_mutant_implementations=5, negative_semantics_controls=1,
        source_integrity='all pinned sources unchanged',
        full_width_peak_extra_transaction_payload_bytes=full_peak,
        strict_buffering_policy='REJECT',
        unexpected_mismatches=0)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
