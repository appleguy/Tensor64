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


def stop_diagnostics(assignment, ratings, tapes):
    """Join private token stops only after independent ratings are frozen."""
    if set(tapes) != set(ARMS):
        raise ValueError('all three tapes required')
    score(assignment, ratings)  # validate complete assignments and blinded ratings first
    rating_by_id = {row['id']: row for row in ratings}
    expected = {row['source_id'] for row in assignment['items']}
    if len(expected) != 60:
        raise ValueError('duplicate source item ID')
    output = {}
    for arm in ARMS:
        rows = tapes[arm]
        by_id = {row['id']: row for row in rows}
        if len(rows) != 60 or len(by_id) != 60 or set(by_id) != expected:
            raise ValueError('tape IDs mismatch')
        counts, lengths = Counter(), []
        for item in assignment['items']:
            row = by_id[item['source_id']]
            stop, tokens = row['stop'], row['tokens']
            if stop not in ('eos', 'eot', 'cap') or type(tokens) is not int or not 1 <= tokens <= 96:
                raise ValueError('invalid generation stop or token count')
            side = 'ABC'[item['order'].index(arm)]
            completed = rating_by_id[item['id']][side]['complete_ending']
            counts[stop] += 1
            counts[stop + ('_complete' if completed else '_incomplete')] += 1
            lengths.append(tokens)
        output[arm] = {'stop_counts': dict(counts), 'tokens_min': min(lengths),
                       'tokens_max': max(lengths), 'tokens_mean': sum(lengths) / len(lengths)}
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--assignment', type=Path, required=True)
    ap.add_argument('--ratings', type=Path, required=True)
    ap.add_argument('--assignment-receipt', type=Path, required=True)
    ap.add_argument('--ratings-receipt', type=Path, required=True)
    for arm in ARMS:
        ap.add_argument('--' + arm + '-tape', type=Path)
        ap.add_argument('--' + arm + '-tape-receipt', type=Path)
    args = ap.parse_args()
    assignment, assignment_sha = receipted_bytes(args.assignment, args.assignment_receipt)
    ratings, ratings_sha = receipted_bytes(args.ratings, args.ratings_receipt)
    assignment = json.loads(assignment)
    ratings = [json.loads(line) for line in ratings.splitlines() if line.strip()]
    result = score(assignment, ratings)
    requested = [getattr(args, arm + suffix) for arm in ARMS for suffix in ('_tape', '_tape_receipt')]
    if any(requested):
        if not all(requested):
            ap.error('all three tapes and receipts are required together')
        tapes, tape_shas = {}, {}
        for arm in ARMS:
            raw, tape_shas[arm] = receipted_bytes(getattr(args, arm + '_tape'),
                                                  getattr(args, arm + '_tape_receipt'))
            tapes[arm] = [json.loads(line) for line in raw.splitlines() if line.strip()]
        result['stop_diagnostics'] = stop_diagnostics(assignment, ratings, tapes)
        result['tape_sha256'] = tape_shas
    result.update(assignment_sha256=assignment_sha, ratings_sha256=ratings_sha)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
