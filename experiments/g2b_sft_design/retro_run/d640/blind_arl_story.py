"""Create a private, item-wise A/B/C permutation for independent ARL ratings.

Inputs are generation tapes, already bound to checkpoints by their external
receipts. This program does not hash files or grade model responses.
"""
import argparse
import json
from pathlib import Path
import secrets

ARMS = ('parent', 'control', 'story')
CRITERIA = ('continuity', 'causal_progression', 'complete_ending')


def blind(tapes, checkpoint_shas, rng, new_id):
    if set(tapes) != set(ARMS) or set(checkpoint_shas) != set(ARMS):
        raise ValueError('exactly parent, control and story arms required')
    ids = [r['id'] for r in tapes['parent']]
    if len(ids) != 60 or len(set(ids)) != 60:
        raise ValueError('ARL panel requires 60 unique items')
    for arm in ARMS:
        if [r['id'] for r in tapes[arm]] != ids:
            raise ValueError('arm panel IDs or order mismatch')
        if checkpoint_shas[arm] is not None and (len(checkpoint_shas[arm]) != 64 or any(c not in '0123456789abcdef' for c in checkpoint_shas[arm])):
            raise ValueError('invalid checkpoint SHA')
    public, private, used = [], [], set()
    for idx, source_id in enumerate(ids):
        entries = {arm: tapes[arm][idx] for arm in ARMS}
        opening = entries['parent']['opening']
        if (not isinstance(opening, str) or not opening.strip() or
                any(e.get('opening') != opening or not isinstance(e.get('text'), str) for e in entries.values())):
            raise ValueError('opening or generated response mismatch')
        anonymous = new_id()
        if not isinstance(anonymous, str) or not anonymous or anonymous in used:
            raise ValueError('anonymous IDs must be unique')
        used.add(anonymous)
        order = list(ARMS)
        rng.shuffle(order)
        public.append({'id': anonymous, 'opening': opening,
                       'responses': {side: entries[arm]['text'] for side, arm in zip('ABC', order)},
                       'criteria': list(CRITERIA)})
        private.append({'id': anonymous, 'source_id': source_id, 'order': order})
    return public, {'checkpoint_sha256': checkpoint_shas, 'items': private}


def read(path):
    with path.open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arm in ARMS:
        ap.add_argument('--' + arm, type=Path, required=True)
        ap.add_argument('--' + arm + '-sha', required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    tapes = {arm: read(getattr(args, arm)) for arm in ARMS}
    shas = {arm: getattr(args, arm + '_sha') for arm in ARMS}
    public, private = blind(tapes, shas, secrets.SystemRandom(), lambda: secrets.token_hex(8))
    args.out.mkdir(mode=0o700)
    for name, value in (('ratings_input.jsonl', public), ('private_assignment.json', private)):
        with (args.out / name).open('x', encoding='utf8', opener=lambda p, f: __import__('os').open(p, f, 0o600)) as f:
            if isinstance(value, list):
                for row in value:
                    f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
            else:
                json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2)
                f.write('\n')


if __name__ == '__main__':
    main()
