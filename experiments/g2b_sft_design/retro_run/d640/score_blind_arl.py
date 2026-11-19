"""Score independently supplied blinded A/B/C ratings after assignment freeze."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.blind_arl_story import ARMS, CRITERIA

FIELDS = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')


def receipted_bytes(path, receipt_path):
    """Trust a previously recorded digest only while file identity is unchanged."""
    receipt = json.loads(receipt_path.read_text(encoding='utf8'))
    digest = receipt['sha256']
    if (Path(receipt['path']).resolve() != path.resolve() or len(digest) != 64 or
            any(c not in '0123456789abcdef' for c in digest)):
        raise ValueError('invalid prior content receipt')
    before = path.stat()
    if any(getattr(before, field) != receipt['stat'][field] for field in FIELDS):
        raise ValueError('receipted file metadata changed')
    data = path.read_bytes()
    after = path.stat()
    if any(getattr(before, field) != getattr(after, field) for field in FIELDS):
        raise ValueError('receipted file changed while reading')
    return data, digest


def paired_inference(wins, losses, ties):
    """Descriptive exact discordant-pair p and conservative paired CI."""
    n = wins + losses + ties
    if n <= 0:
        raise ValueError('no paired observations')
    discordant = wins + losses
    p = (min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
             / 2 ** discordant) if discordant else 1.0)
    delta = (wins - losses) / n
    # Hoeffding bounds for independent paired differences in [-1, 1].
    radius = math.sqrt(2 * math.log(40) / n)
    return {'delta_pass_fraction': delta,
            'ci95_hoeffding': [max(-1.0, delta - radius), min(1.0, delta + radius)],
            'exact_discordant_two_sided_p': p}


def criterion_passed(values, criterion):
    if criterion == 'joint':
        return all(values.values())
    if criterion == 'coherence':
        return values['continuity'] and values['causal_progression']
    return values[criterion]


def score(assignment, ratings):
    items = assignment['items']
    if len(items) != 60 or len(ratings) != 60:
        raise ValueError('expected exactly 60 items and independent ratings')
    keys = {r['id']: r for r in ratings}
    if len(keys) != 60 or len({x['id'] for x in items}) != 60 or set(keys) != {x['id'] for x in items}:
        raise ValueError('rating IDs missing, repeated, or unexpected')
    totals = {arm: Counter() for arm in ARMS}
    paired = {anchor: Counter() for anchor in ('parent', 'control')}
    for item in items:
        order, rating = item['order'], keys[item['id']]
        if sorted(order) != sorted(ARMS) or set(rating) != {'id', 'A', 'B', 'C'}:
            raise ValueError('invalid assignment or rating shape')
        mapped = {}
        for side, arm in zip('ABC', order):
            values = rating[side]
            if set(values) != set(CRITERIA) or any(type(v) is not bool for v in values.values()):
                raise ValueError('rating criteria must be exactly three Booleans')
            mapped[arm] = values
            totals[arm].update({key: int(values[key]) for key in CRITERIA})
            totals[arm]['coherence'] += int(values['continuity'] and values['causal_progression'])
            totals[arm]['joint'] += int(all(values.values()))
        for anchor, counts in paired.items():
            for criterion in ('coherence', 'complete_ending', 'joint'):
                a, b = criterion_passed(mapped[anchor], criterion), criterion_passed(mapped['story'], criterion)
                counts[criterion + ('_win' if b and not a else '_loss' if a and not b else '_tie')] += 1
    return {'items': 60, 'checkpoint_sha256': assignment['checkpoint_sha256'],
            'arm_pass_counts': {arm: dict(totals[arm]) for arm in ARMS},
            'story_paired_vs': {arm: dict(paired[arm]) for arm in paired},
            'paired_inference': {arm: {criterion: paired_inference(
                *(paired[arm][criterion + suffix] for suffix in ('_win', '_loss', '_tie')))
                for criterion in ('coherence', 'complete_ending', 'joint')} for arm in paired}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--assignment', type=Path, required=True)
    ap.add_argument('--ratings', type=Path, required=True)
    ap.add_argument('--assignment-receipt', type=Path, required=True)
    ap.add_argument('--ratings-receipt', type=Path, required=True)
    args = ap.parse_args()
    assignment, assignment_sha = receipted_bytes(args.assignment, args.assignment_receipt)
    ratings, ratings_sha = receipted_bytes(args.ratings, args.ratings_receipt)
    result = score(json.loads(assignment), [json.loads(line) for line in ratings.splitlines() if line.strip()])
    result.update(assignment_sha256=assignment_sha, ratings_sha256=ratings_sha)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
