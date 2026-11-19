"""Queue-only compiled 3090 dry-run of the two admitted, audited D640 arms.

Run only after frozen-arm SHA receipts and the bead comment are available. This
profiles but does not submit either full training arm.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.audit_frozen_story_pair import build_memory_pair
from experiments.g2b_sft_design.sft_open import trusted_base_identity
from experiments.g2b_sft_design.templates import load_tokenizer

ROOT = Path('/srv/wNVM/AI_Agent_Runtime/t64-d640-matched-story-pair-20261118')
QUEUE = Path('/srv/wNVM/AI_Agent_Runtime/t64-gpu2-queue')
FREEZE = Path('/srv/wNVM/datasets/tensor64/d640-story-supply/frozen-v2')
INCUMBENT = Path('/srv/wNVM/AI_Agent_Runtime/t64-d640-posttrain-run-s1997-ce/data/records.jsonl')
GPU = 'GPU-67dee5f9-d668-a5de-60c4-44fc348051f3'


def admitted_pair(records, receipts, bead_comments):
    """Bind the current remote file stats to SHA receipts and the bead export."""
    comments = json.loads(bead_comments.read_text(encoding='utf8'))
    shas = {}
    for arm in ('story', 'control'):
        receipt = json.loads(receipts[arm].read_text(encoding='utf8'))
        sha = receipt['sha256']
        if not isinstance(sha, str) or not re.fullmatch('[0-9a-f]{64}', sha):
            raise ValueError('invalid ' + arm + ' SHA')
        trusted_base_identity(records[arm], sha, receipts[arm])
        shas[arm] = sha
    if shas['story'] == shas['control']:
        raise ValueError('arm SHAs must differ')
    if not all(any(c.get('issue_id') == 't-train.48' and sha in c.get('text', '')
                   for c in comments) for sha in shas.values()):
        raise ValueError('both arm SHAs must be recorded on t-train.48')
    return shas


def queue_guard():
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '2' or
            os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID'):
        raise RuntimeError('GPU queue environment missing')
    fd = Path('/proc') / str(os.getppid()) / 'fd/9'
    if os.readlink(fd) != str(QUEUE / '.runner.lock'):
        raise RuntimeError('must be launched directly by serialized GPU2 queue runner')
    uuid = subprocess.check_output(['nvidia-smi', '-i', '2', '--query-gpu=uuid',
                                    '--format=csv,noheader'], text=True).strip()
    if uuid != GPU:
        raise RuntimeError('GPU2 is not the authorized 3090')
    active = subprocess.check_output(['nvidia-smi', '-i', GPU, '--query-compute-apps=pid',
                                      '--format=csv,noheader'], text=True).strip()
    if active:
        raise RuntimeError('3090 already in use: ' + active)


def trainer_command(config, records, output, micro, arm=None, code_commit=None):
    args = dict(config['shared_args'])
    args.update(records=str(records), out=str(output), max_updates=5, micro=micro)
    if arm is not None:
        args.update(matched_story=config['records']['story'], matched_control=config['records']['control'],
                    matched_incumbent=str(INCUMBENT), matched_arm=arm, matched_code_commit=code_commit)
    cmd = [sys.executable, '-m', config['trainer']]
    for key, value in args.items():
        flag = '--' + key.replace('_', '-')
        if value is True:
            cmd.append(flag)
        elif value is not False and value is not None:
            cmd.extend([flag, str(value)])
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--story-receipt', type=Path, required=True)
    parser.add_argument('--control-receipt', type=Path, required=True)
    parser.add_argument('--bead-comments', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--micro', type=int, default=1, choices=(1, 2, 4))
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    if not re.fullmatch('[0-9a-f]{40}', args.code_commit):
        parser.error('code commit must be a full lowercase SHA')
    queue_guard()
    config = json.loads(args.config.read_text(encoding='utf8'))
    if config['shared_args']['batch'] != 4:
        raise ValueError('profile expects the audited batch-4 recipe')
    records = {key: Path(value) for key, value in config['records'].items()}
    receipts = {'story': args.story_receipt, 'control': args.control_receipt}
    shas = admitted_pair(records, receipts, args.bead_comments)
    _, report = build_memory_pair(records['story'], records['control'], INCUMBENT,
                                  load_tokenizer(Path(config['shared_args']['tokenizer'])), 4, 1997)
    if report['story_steps'] != report['control_steps'] or report['story_steps'] != 511:
        raise ValueError('unexpected paired update count')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'admission.json').write_text(json.dumps({'sha256': shas, 'audit': report, 'micro': args.micro,
                                                        'code_commit': args.code_commit},
                                                        indent=2, sort_keys=True) + '\n', encoding='utf8')
    for arm in ('story', 'control'):
        admitted_pair(records, receipts, args.bead_comments)
        started = time.monotonic()
        with (args.out / (arm + '.gpu.csv')).open('x', encoding='utf8') as gpu_log, \
                (args.out / (arm + '.log')).open('x', encoding='utf8') as log:
            monitor = subprocess.Popen(['nvidia-smi', '-i', GPU,
                                        '--query-gpu=timestamp,utilization.gpu,memory.used',
                                        '--format=csv,noheader,nounits', '-l', '1'], stdout=gpu_log)
            try:
                subprocess.run(trainer_command(config, records[arm], args.out / arm, args.micro, arm, args.code_commit),
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            finally:
                monitor.terminate()
                monitor.wait(timeout=10)
        if not (args.out / arm / 'final.pt').is_file() or not (args.out / arm / 'profile_top.txt').is_file():
            raise RuntimeError('missing dry-run checkpoint or profile')
        print(json.dumps({'arm': arm, 'seconds': time.monotonic() - started}), flush=True)
    admitted_pair(records, receipts, args.bead_comments)


if __name__ == '__main__':
    main()
