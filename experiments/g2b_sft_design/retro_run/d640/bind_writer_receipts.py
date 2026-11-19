"""Bind frozen writer SHA records to unchanged, counted WRX80 input files."""
import json
from datetime import datetime, timezone
from pathlib import Path

FREEZE = Path('/srv/wNVM/datasets/tensor64/d640-story-supply/frozen-v2')
OUT = Path('/srv/wNVM/AI_Agent_Runtime/t64-d640-matched-story-pair-20261118')
LIMIT = datetime(2026, 11, 19, 4, 16, tzinfo=timezone.utc).timestamp()
ARMS = {
    'story': ('e06a7e7201ccca9bf8ad5994e6053ea1ff7a73331fb931784c9d95495e6f6c1d', 3911),
    'control': ('d429f3bb7c340980505d0d23a48b388833ef475a9a941e55b3f4bc6551459a73', 3902),
}
FIELDS = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')


def main():
    receipts = {}
    for arm, (sha, expected) in ARMS.items():
        path = FREEZE / f'{arm}-arm-v2.jsonl'
        before = path.stat()
        if before.st_mtime > LIMIT:
            raise ValueError(f'{path}: mtime after writer receipt')
        with path.open(encoding='utf8') as src:
            count = sum(1 for line in src if json.loads(line) is not None)
        after = path.stat()
        if count != expected or any(getattr(before, f) != getattr(after, f) for f in FIELDS):
            raise ValueError(f'{path}: record count or stat mismatch: {count}')
        now = datetime.now(timezone.utc).isoformat()
        receipts[arm] = {'path': str(path), 'sha256': sha,
                         'stat': {f: getattr(after, f) for f in FIELDS}, 'records': count,
                         'receipt_source': f'story-supply writer record t-train.48 04:16Z, stat bound {now}'}
    for arm, receipt in receipts.items():
        with (OUT / f'{arm}-writer-receipt.json').open('x', encoding='utf8') as dst:
            json.dump(receipt, dst, indent=2, sort_keys=True)
            dst.write('\n')
    print(json.dumps(receipts, sort_keys=True))


if __name__ == '__main__':
    main()
