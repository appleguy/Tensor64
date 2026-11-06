"""Build the P2 CPU fixture store and run its bounded trainer canary once."""
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from experiments.g2b_sft_design.p2_general_store import P2GeneralStore, build_resumable

ROOT = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
CORPUS = Path('/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1')
TOKENIZER = ROOT / 'experiments/g2b_tokenizer/p1_v1/tokenizer.json'
RECEIPT_SHA = '1095cbec50b0eb4a6fce1b5bba89e3be1d18c6de070c0d8c1c9b20a6f81d477d'
TOKENIZER_SHA = '21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c'
STORE = Path('/Volumes/Vault/Agentic/Tensor64/working/g2b_p2_general_store_v1.sqlite')
STAGE = STORE.with_name('.g2b-p2-t55-resumable-v1.sqlite')
OUT = Path('/Volumes/NVM/Tensor64-Private/working/g2b_p2_canary_t55_recovery')


def record(result):
    tmp = OUT / 'result.pending.json'
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, OUT / 'result.json')


def main():
    global OUT
    retry = sys.argv[1:] == ['--published-store-canary']
    if sys.argv[1:] and not retry:
        raise ValueError('unknown argument')
    label = 'com.tensor64.t55.p2-published-canary' if retry else 'com.tensor64.t55.p2-cpu-recovery'
    prior_out = OUT
    if retry:
        OUT = OUT.with_name('g2b_p2_canary_t55_published_retry')
    OUT.mkdir(parents=True, exist_ok=True)
    receipt_path = OUT / 'result.json'
    if receipt_path.exists():
        prior = json.loads(receipt_path.read_text())
        if prior.get('status') in {'passed', 'failed'}:
            # A submitted launchd job restarts after exit. Preserve the terminal
            # receipt and remove the already-finished job on that next invocation.
            subprocess.run(['/bin/launchctl', 'remove', label],
                           check=False)
            return 0
    result = {'status': 'running', 'phase': 'building', 'store': str(STORE),
              'stage': str(STAGE), 'canary_status': 'not_started', 'data_status': 'UNCLEAN'}
    record(result)
    try:
        if retry:
            prior = json.loads((prior_out / 'result.json').read_text())
            expected_sha = prior['store_metadata']['store_sha256']
            metadata = {**P2GeneralStore(STORE, expected_sha).metadata, 'store_sha256': expected_sha}
        else:
            metadata = build_resumable(CORPUS, RECEIPT_SHA, TOKENIZER, TOKENIZER_SHA, STORE, STAGE)
        if (metadata['documents'] != 789952 or metadata['content_tokens'] != 851765788
                or metadata['bounded'] is not False):
            raise ValueError('full P2 store counts differ from expected admission')
        result.update(phase='canary', store_metadata=metadata, canary_status='running')
        record(result)
        env = {k: v for k, v in os.environ.items() if not k.startswith('PAPERCLIP_')}
        env.update(T55_P2_STORE=str(STORE), T55_P2_STORE_SHA=metadata['store_sha256'],
                   TMPDIR='/Volumes/NVM/AI_Agent_Runtime/tmp', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   PYTHONPATH='/Volumes/NVM/AI_Agent_Runtime/tmp/t55-deps313:'
                              '/Volumes/NVM/AI_Agent_Runtime/tmp/t55-pytest:' + str(ROOT))
        command = [sys.executable, '-m', 'pytest', '-q', '-s',
                   'experiments/g2b_sft_design/test_admitted_trainer_canary.py::test_admitted_documents_actual_trainer[True]']
        with (OUT / 'canary.stdout').open('w') as stdout, (OUT / 'canary.stderr').open('w') as stderr:
            done = subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr,
                                  timeout=3600 if retry else 900)
        result.update(status='passed' if done.returncode == 0 else 'failed', phase='finished',
                      canary_status='passed' if done.returncode == 0 else 'failed',
                      canary_exit_code=done.returncode)
    except Exception as exc:
        traceback.print_exc()
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    record(result)
    return 0 if result['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
