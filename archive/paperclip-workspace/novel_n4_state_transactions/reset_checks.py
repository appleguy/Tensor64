#!/usr/bin/env python3
"""All-width document resets plus independent canonical post-transaction checks."""
import hashlib
import json
from pathlib import Path
import torch
from run_fixtures import HERE, Suite, canonical_check, gold, state_equal


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    suite = Suite('arch_a_graph', None)
    old = suite.capture([257])[257]
    resets, canonical = [], []
    for width in (1, 2, 4, 8):
        suite.engine.states = [s.clone() for s in old]
        suite.engine.reset()
        for g, actual, prior in zip(suite.graphs, suite.engine.states, old):
            state_equal(actual, g.initial(prior.epoch + 1), 'full-ring-document-reset')
        suite.engine.feed([9, 18])
        fresh = [s.clone() for s in suite.engine.states]
        sequence = gold(suite.graphs[0], fresh[0], width)
        for rejection in (None, width // 2):
            after = suite.case(fresh, width, rejection,
                               name=f'document-reset/M{width}/reject{rejection}')
            committed = sequence if rejection is None else sequence[:rejection + 1]
            for lane, (g, actual) in enumerate(zip(suite.graphs, after)):
                check = canonical_check(g, [9, 18] + committed, actual)
                check.update(M=width, lane=lane, rejection=rejection,
                             phase='after-document-reset-and-transaction')
                canonical.append(check)
        # Reset is also checked after an accepted EOS for every width.
        suite.case(fresh, width, None, name=f'EOS-before-reset/M{width}', eos=True)
        ended = suite.engine.states
        assert all(s.ended for s in ended)
        suite.engine.reset()
        for g, actual, prior in zip(suite.graphs, suite.engine.states, ended):
            state_equal(actual, g.initial(prior.epoch + 1), 'post-EOS-reset')
        resets.append(dict(M=width, from_position=257, full_ring_reset_exact=True,
                           post_EOS_reset_exact=True, state_sha256=suite.engine.states[0].digests()['all']))
    result = dict(status='PASS', claim_class='HOST_SYNTHETIC_UNCLEAN',
                  resets=resets, canonical_post_transaction=canonical, cases=suite.cases,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path = HERE / 'reset-results.json'
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(dict(status='PASS', reset_widths=len(resets), transactions=len(suite.cases),
                         canonical_checks=len(canonical), output=str(path))))


if __name__ == '__main__':
    main()
