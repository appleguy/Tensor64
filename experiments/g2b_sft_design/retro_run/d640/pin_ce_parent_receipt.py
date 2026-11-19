"""Reuse the successful WRX80 job-29 CE parent check without rehashing it."""
import argparse
import datetime
import json
from pathlib import Path

BASE = '/srv/wNVM/AI_Agent_Runtime/t64-d640-posttrain-run-s1997-ce/sft/final.pt'
SHA = '38e4c26963dd0e4c3d0a7178edfad1e6d66f423c399646028ada84b2c3ae78e3'
FIELDS = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')


def pin(base, script, log, export_manifest, output):
    base = Path(base)
    if str(base.resolve()) != BASE:
        raise ValueError('not the job-29 CE parent path')
    before = base.stat()
    text = Path(script).read_text(encoding='utf8')
    expected = ('R=/srv/wNVM/AI_Agent_Runtime', 'D=$R/t64-d640-posttrain-run-s1997-ce',
                'CKPT=$D/sft/final.pt', SHA + '  $CKPT')
    if any(line not in text.splitlines() for line in expected):
        raise ValueError('prior script does not bind expected base path and SHA')
    lines = Path(log).read_text(encoding='utf8').splitlines()
    if not lines or 'START 29-lead-23c-fixed95-ce.sh ' not in lines[0]:
        raise ValueError('missing prior job start')
    stamp = datetime.datetime.fromisoformat(lines[0].split(']', 1)[0][1:].replace('Z', '+00:00'))
    if (BASE + ': OK' not in lines or
            not any('EXIT 29-lead-23c-fixed95-ce.sh rc=0' in line for line in lines)):
        raise ValueError('prior base check did not succeed')
    if json.loads(Path(export_manifest).read_text(encoding='utf8'))['checkpoint_sha256'] != SHA:
        raise ValueError('export manifest parent mismatch')
    after = base.stat()
    if any(getattr(before, field) != getattr(after, field) for field in FIELDS):
        raise ValueError('base changed while checking prior receipt')
    if max(after.st_mtime_ns, after.st_ctime_ns) > int(stamp.timestamp() * 1_000_000_000):
        raise ValueError('base metadata is newer than prior verified check')
    receipt = {'path': BASE, 'sha256': SHA, 'stat': {field: getattr(after, field) for field in FIELDS},
               'prior_script': str(script), 'prior_log': str(log), 'prior_started_utc': stamp.isoformat(),
               'export_manifest': str(export_manifest)}
    with Path(output).open('x', encoding='utf8') as f:
        json.dump(receipt, f, sort_keys=True, indent=2)
        f.write('\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'script', 'log', 'export-manifest', 'output'):
        ap.add_argument('--' + name, type=Path, required=True)
    a = ap.parse_args()
    pin(a.base, a.script, a.log, a.export_manifest, a.output)


if __name__ == '__main__':
    main()
