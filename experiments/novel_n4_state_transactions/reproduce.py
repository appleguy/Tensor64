#!/usr/bin/env python3
"""Small deterministic falsifiers; the unchanged implementation must reject each mutant."""
import argparse
import json
import torch
from decoder import Engine, Graph
from run_fixtures import Suite, configuration, gold, prompt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fault', required=True, choices=['early_forget', 'engram_forget',
                    'rope_rebase', 'group_alias', 'metadata_only_rollback_M2_zero_accept',
                    'cropped_prefix_is_different_semantics'])
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    suite = Suite('arch_a_graph', None)
    g = suite.graphs[0]
    n = (7 if args.fault in ('early_forget', 'engram_forget') else
         257 if args.fault == 'cropped_prefix_is_different_semantics' else 256)
    base = g.initial()
    for token in prompt(n, g.cfg.vocab_size):
        base = g.step(base, token)
    if args.fault == 'cropped_prefix_is_different_semantics':
        cropped = g.initial()
        for token in prompt(n, g.cfg.vocab_size)[-256:]:
            cropped = g.step(cropped, token)
        assert not torch.equal(base.logits, cropped.logits)
        print(json.dumps(dict(fault=args.fault, outcome='NOT_A_REFERENCE',
            claim_class='HOST_SYNTHETIC_UNCLEAN', kept_absolute_position=base.pos,
            cropped_rebased_position=cropped.pos,
            max_logit_abs_error=float((base.logits - cropped.logits).abs().max())), indent=2))
        return
    if args.fault.startswith('metadata_only'):
        repair = int(base.logits.argmax(-1))
        ids = [(repair + 1) % g.cfg.vocab_size, (repair + 2) % g.cfg.vocab_size]
        staged = g.apply(base, g.evaluate(base, ids))
        broken = base.clone()
        broken.rings = staged.rings
        actual, expected = g.step(broken, repair), g.step(base, repair)
    else:
        ids = gold(g, base, 1)
        actual = g.apply(base, g.evaluate(base, ids, fault=args.fault))
        expected = g.step(base, ids[0])
    print(json.dumps(suite.mutation(args.fault, base, ids, actual, expected), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
