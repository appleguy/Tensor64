"""Run the admitted D640 continuation pair serially under the GPU2 queue."""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.profile_matched_pair import (
    GPU,
    admitted_pair,
    queue_guard,
    trainer_command,
)


def validate_profile(profile_dir, shas, micro, code_commit):
    admission = json.loads((profile_dir / 'admission.json').read_text(encoding='utf8'))
    if admission['sha256'] != shas or admission['micro'] != micro or admission.get('code_commit') != code_commit:
        raise ValueError('profile arms or microbatch mismatch')
    audit = admission['audit']
    if (audit['batch'], audit['story_steps'], audit['control_steps']) != (4, 511, 511):
        raise ValueError('profile audit has unexpected update count')
    for arm in ('story', 'control'):
        for path in (profile_dir / arm / 'final.pt', profile_dir / arm / 'profile_top.txt',
                     profile_dir / (arm + '.gpu.csv'), profile_dir / (arm + '.log')):
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError('missing completed profile artifact: ' + str(path))
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--story-receipt', type=Path, required=True)
    parser.add_argument('--control-receipt', type=Path, required=True)
    parser.add_argument('--bead-comments', type=Path, required=True)
    parser.add_argument('--profile-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--micro', type=int, required=True, choices=(1, 2, 4))
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    if not re.fullmatch('[0-9a-f]{40}', args.code_commit):
        parser.error('code commit must be a full lowercase SHA')
    queue_guard()
    config = json.loads(args.config.read_text(encoding='utf8'))
    shared = config['shared_args']
    if shared['batch'] != 4 or shared['max_updates'] != 511:
        raise ValueError('expected audited batch 4, 511 updates')
    records = {key: Path(value) for key, value in config['records'].items()}
    receipts = {'story': args.story_receipt, 'control': args.control_receipt}
    shas = admitted_pair(records, receipts, args.bead_comments)
    audit = validate_profile(args.profile_dir, shas, args.micro, args.code_commit)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'admission.json').write_text(json.dumps({'sha256': shas, 'audit': audit,
                                                       'micro': args.micro, 'code_commit': args.code_commit}, indent=2,
                                                      sort_keys=True) + '\n', encoding='utf8')
    for arm in ('story', 'control'):
        admitted_pair(records, receipts, args.bead_comments)
        command = trainer_command(config, records[arm], args.out / arm, args.micro, arm, args.code_commit)
        command[command.index('--max-updates') + 1] = str(shared['max_updates'])
        started = time.monotonic()
        with (args.out / (arm + '.gpu.csv')).open('x', encoding='utf8') as gpu_log, \
                (args.out / (arm + '.log')).open('x', encoding='utf8') as log:
            monitor = subprocess.Popen(['nvidia-smi', '-i', GPU,
                                        '--query-gpu=timestamp,utilization.gpu,memory.used',
                                        '--format=csv,noheader,nounits', '-l', '1'], stdout=gpu_log)
            try:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            finally:
                monitor.terminate()
                monitor.wait(timeout=10)
        if not (args.out / arm / 'final.pt').is_file():
            raise RuntimeError('missing final checkpoint: ' + arm)
        print(json.dumps({'arm': arm, 'seconds': time.monotonic() - started}), flush=True)
    admitted_pair(records, receipts, args.bead_comments)


if __name__ == '__main__':
    main()
