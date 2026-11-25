#!/usr/bin/env python3
"""Scaffold a steered Tensor64 research lane (docs/RESEARCH_LANE_STEERING.md, b-913l.7).

Creates the lane directory the checker reads: TASK.md with a Question card, PASS_BUDGET,
LEDGER.tsv with the required header, and the STEERED marker last so a half-written lane is
never steered. Refuses to touch an existing lane unless --force, and never edits an existing
LEDGER.tsv (rows are the lane's evidence record).
"""
import argparse
import os

HEADER = 'pass\tutc\tkind\tnew_facts\tdecision_delta\tfact\tsource\tnext'
CARD = """# {title}

## Question card

- Decision it moves: {bead}
- Type: {kind}
- Options:
{options}
- Current belief and confidence: {belief}
- Finding that would flip it: {flip}
- Cheapest action that could tell the options apart: {cheapest}

## Rules

Read docs/RESEARCH_LANE_STEERING.md before pass 1. Ground truth first (our own receipts,
manifests, eval outputs and configs), then experiment, then reading. Append one row to
LEDGER.tsv per pass with `decision_delta` of none | shift | flip | resolved. At PASS_BUDGET
write `Incomplete: budget reached` plus the best answer to RESULT.md; at three consecutive
`none` rows switch to an experiment, fire the final web round, or write `Done:`.

No GPU training, no console access, no corpus or service mutation from this lane unless the
carrying Beads item authorizes it. Report results to tensor64-lead over `gc mail`.
"""


def scaffold(lanes, name, title, bead, kind, options, belief, flip, cheapest, budget, force=False):
    d = os.path.join(lanes, name)
    if os.path.isdir(d) and os.listdir(d) and not force:
        raise SystemExit(f'lane already exists and is not empty: {d} (use --force to re-write TASK.md)')
    os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(lanes)) or '.', exist_ok=True)
    card = CARD.format(title=title, bead=bead, kind=kind,
                       options='\n'.join(f'  {i}. {o}' for i, o in enumerate(options, 1)),
                       belief=belief, flip=flip, cheapest=cheapest)
    tmp = os.path.join(d, 'TASK.md.new')
    with open(tmp, 'w') as f:
        f.write(card)
    os.replace(tmp, os.path.join(d, 'TASK.md'))
    with open(os.path.join(d, 'PASS_BUDGET'), 'w') as f:
        f.write(f'{budget}\n')
    ledger = os.path.join(d, 'LEDGER.tsv')
    if not os.path.exists(ledger):
        with open(ledger, 'w') as f:
            f.write(HEADER + '\n')
    with open(os.path.join(d, 'STEERED'), 'w') as f:
        f.write(f'{bead}\t{kind}\n')
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', default='/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes')
    ap.add_argument('--name', required=True)
    ap.add_argument('--title', required=True)
    ap.add_argument('--bead', required=True, help='Beads id this lane moves')
    ap.add_argument('--kind', choices=['decision', 'survey'], default='decision')
    ap.add_argument('--option', action='append', default=[])
    ap.add_argument('--belief', default='unspecified')
    ap.add_argument('--flip', default='unspecified')
    ap.add_argument('--cheapest', default='unspecified')
    ap.add_argument('--budget', type=int, default=None)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    budget = a.budget or (40 if a.kind == 'survey' else 12)
    print(scaffold(a.lanes, a.name, a.title, a.bead, a.kind, a.option, a.belief, a.flip,
                   a.cheapest, budget, a.force))


if __name__ == '__main__':
    main()
