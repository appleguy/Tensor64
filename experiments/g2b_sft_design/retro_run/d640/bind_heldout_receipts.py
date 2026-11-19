"""Bind prior writer SHAs for the original CE records and tokenizer without hashing."""
import json
from datetime import datetime, timezone
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.audit_incumbent_ce_geometry import RECORDS, TOKENIZER

ROOT = Path('/srv/wNVM/AI_Agent_Runtime/t64-d640-matched-story-pair-20261118')
SOURCES = {
    'records': (Path('/srv/wNVM/AI_Agent_Runtime/t64-d640-posttrain-run-s1997-ce/data/records.jsonl'), RECORDS),
    'tokenizer': (Path('/srv/wrx-windows/E/Tensor64/d640-8k-frozen/tokenizer.json'), TOKENIZER),
}
# Recipe decision and the incumbent evaluation were recorded on 18 November.
CUTOFF = int(datetime(2026, 11, 19, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
FIELDS = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')


def main():
    for name, (path, digest) in SOURCES.items():
        stat = path.stat()
        if stat.st_mtime_ns >= CUTOFF:
            raise ValueError('source modified since prior record: ' + str(path))
        receipt = {'path': str(path), 'sha256': digest, 'stat': {k: getattr(stat, k) for k in FIELDS},
                   'receipt_source': 'RECIPE_DECISION_20261118.md and COHERENCE_DATA_PILOT_20261118.md; current stat bound after job 40'}
        with (ROOT / (name + '-prior-receipt.json')).open('x', encoding='utf8') as f:
            json.dump(receipt, f, indent=2, sort_keys=True)
            f.write('\n')


if __name__ == '__main__':
    main()
