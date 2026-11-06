"""Bounded actual-trainer check: admitted documents plus synthetic chat."""
import json
import copy
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from experiments.g2b_sft_design.admitted_trainer_canary import build
from experiments.g2b_sft_design.p2_general_store import build as build_p2
from experiments.g2b_sft_design.p2_general_store import P2GeneralStore

ROOT = Path('/Volumes/NVM/Tensor64-Private/working/corpus_admission_p1_v1')
RECEIPT_SHA = '6889757488bd2401f390389a3efab136ff4e4a1859d4c3726b38476024a937e0'
TOKENIZER = Path('experiments/g2b_tokenizer/p1_v1/tokenizer.json').resolve()
TOKENIZER_SHA = '21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c'
P2_ROOT = Path('/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1')
P2_RECEIPT_SHA = '1095cbec50b0eb4a6fce1b5bba89e3be1d18c6de070c0d8c1c9b20a6f81d477d'


@pytest.mark.parametrize('with_p2', [False, True])
def test_admitted_documents_actual_trainer(tmp_path, with_p2):
    if not ROOT.exists() or not TOKENIZER.exists():
        pytest.skip('P1 admission or candidate tokenizer unavailable')
    if with_p2 and not P2_ROOT.exists():
        pytest.skip('P2 admission unavailable')
    with pytest.raises(ValueError, match='receipt hash mismatch'):
        build(ROOT, '0' * 64, tmp_path / 'rejected')
    fixture = tmp_path / 'mixed'
    hashes = build(ROOT, RECEIPT_SHA, fixture)
    arch = {'d_model': 16, 'n_heads': 2, 'n_kv_heads': 1, 'head_dim': 8,
            'n_physical_layers': 1, 'loops': 1, 'shared_ffn_hidden': 16,
            'num_experts': 2, 'expert_ffn_hidden': 8, 'top_k': 1,
            'use_moe': False, 'use_engram': False}
    arch_path = tmp_path / 'arch.json'
    arch_path.write_text(json.dumps(arch))
    pause = tmp_path / 'PAUSE'
    pause.write_text('pause at first update')
    base = [sys.executable, '-m', 'experiments.t64_quality.train_t64cs', '--data-dir', str(tmp_path),
            '--tokenizer', str(TOKENIZER), '--g2b-cpu-fixture-tokenizer-sha', TOKENIZER_SHA,
            '--g2b-cpu-fixture-train', str(fixture / 'TRAIN.json'), '--g2b-cpu-fixture-train-sha', hashes['TRAIN'],
            '--g2b-cpu-fixture-dev', str(fixture / 'DEV.json'), '--g2b-cpu-fixture-dev-sha', hashes['DEV'],
            '--g2b-cpu-fixture-admitted-dev-root', str(ROOT), '--g2b-cpu-fixture-admitted-receipt-sha', RECEIPT_SHA,
            '--device', 'cpu', '--no-persona-eval', '--mix', 'general=1', '--steps', '4',
            '--batch-size', '4', '--seq-len', '64', '--grad-accum', '1', '--warmup', '1',
            '--arch-file', str(arch_path), '--log-every', '1', '--val-every', '4', '--val-seqs', '2',
            '--ckpt-every', '1', '--qat-start-frac', '1', '--finite-guard', 'abort']
    supplied_store = None
    if with_p2:
        supplied_store = os.environ.get('T55_P2_STORE')
        supplied_sha = os.environ.get('T55_P2_STORE_SHA')
        if bool(supplied_store) != bool(supplied_sha):
            raise ValueError('T55_P2_STORE and T55_P2_STORE_SHA must be supplied together')
        if supplied_store:
            p2_store = Path(supplied_store)
            p2 = {**P2GeneralStore(p2_store, supplied_sha).metadata, 'store_sha256': supplied_sha}
        else:
            p2_store = tmp_path / 'p2.sqlite'
            p2 = build_p2(P2_ROOT, P2_RECEIPT_SHA, TOKENIZER, TOKENIZER_SHA, p2_store, limit=4)
        base += ['--g2b-cpu-fixture-p2-store', str(p2_store),
                 '--g2b-cpu-fixture-p2-store-sha', p2['store_sha256'],
                 '--g2b-cpu-fixture-p2-receipt', str(P2_ROOT / 'receipt.json'),
                 '--g2b-cpu-fixture-p2-receipt-sha', P2_RECEIPT_SHA]
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    # The published full store requires a disk-backed scan of 789,952 rows
    # to build the replay index. The small fixture should still fail quickly.
    trainer_timeout = 600 if supplied_store else 90

    def run(directory, extra=()):
        process = subprocess.run([*base, '--save-dir', str(directory), *extra], env=env,
                                 capture_output=True, text=True, timeout=trainer_timeout)
        assert process.returncode == 0, process.stdout + process.stderr

    full, resumed = tmp_path / 'full', tmp_path / 'resumed'
    run(full)
    run(resumed, ('--pause-file', str(pause)))
    assert json.loads((resumed / 'PAUSED').read_text())['step'] == 1
    pause.unlink()
    run(resumed, ('--pause-file', str(pause)))
    a = torch.load(full / 'latest.pt', map_location='cpu', weights_only=False)
    b = torch.load(resumed / 'latest.pt', map_location='cpu', weights_only=False)
    without_original_dev = base.copy()
    for option in ('--g2b-cpu-fixture-admitted-dev-root', '--g2b-cpu-fixture-admitted-receipt-sha'):
        index = without_original_dev.index(option)
        del without_original_dev[index:index + 2]
    if with_p2:
        for option in ('--g2b-cpu-fixture-p2-store', '--g2b-cpu-fixture-p2-store-sha',
                       '--g2b-cpu-fixture-p2-receipt', '--g2b-cpu-fixture-p2-receipt-sha'):
            index = without_original_dev.index(option)
            del without_original_dev[index:index + 2]
    changed = subprocess.run([*without_original_dev, '--save-dir', str(resumed)], env=env,
                             capture_output=True, text=True, timeout=90)
    assert changed.returncode != 0 and 'update contract differs' in changed.stderr
    assert a['step'] == b['step'] == 4 and a['sampler_state'] == b['sampler_state']
    counts = a['sampler_state']['ledger']['counts']['stable']
    assert counts['general'] > 0 and counts['chat'] > 0
    assert all(torch.equal(a['model_state_dict'][key], b['model_state_dict'][key]) for key in a['model_state_dict'])
    records = [json.loads(line) for line in (full / 'progress.jsonl').read_text().splitlines()]
    resumed_records = [json.loads(line) for line in (resumed / 'progress.jsonl').read_text().splitlines()]
    assert [row['loss'] for row in records] == [row['loss'] for row in resumed_records]
    assert all(torch.isfinite(torch.tensor([row['loss'], row['grad_norm']])).all() for row in records)
    assert 'val_nll_general' in records[-1]
    assert a['g2b_cpu_fixture_update_contract']['admitted_receipt_sha256'] == RECEIPT_SHA
    if with_p2:
        assert a['g2b_cpu_fixture_update_contract']['p2_store_sha256'] == p2['store_sha256']
        assert 'p2_general' in a['sampler_state']
        assert any(a['sampler_state']['p2_general']['pool']['exposures'])
        without_p2 = base.copy()
        for option in ('--g2b-cpu-fixture-p2-store', '--g2b-cpu-fixture-p2-store-sha',
                       '--g2b-cpu-fixture-p2-receipt', '--g2b-cpu-fixture-p2-receipt-sha'):
            index = without_p2.index(option)
            del without_p2[index:index + 2]
        changed_p2 = subprocess.run([*without_p2, '--save-dir', str(resumed)], env=env,
                                    capture_output=True, text=True, timeout=90)
        assert changed_p2.returncode != 0 and 'update contract differs' in changed_p2.stderr
        tampered = tmp_path / 'tampered'
        tampered.mkdir()
        corrupt = copy.deepcopy(b)
        corrupt['sampler_state']['ledger']['counts']['stable']['general'] += 1
        torch.save(corrupt, tampered / 'latest.pt')
        rejected = subprocess.run([*base, '--save-dir', str(tampered)], env=env,
                                  capture_output=True, text=True, timeout=trainer_timeout)
        assert rejected.returncode != 0 and 'exposures disagree' in rejected.stderr
    print(json.dumps({'fixture_hashes': hashes, 'losses': [r['loss'] for r in records],
                      'gradient_norms': [r['grad_norm'] for r in records],
                      'stable_counts': counts,
                      'dev_nll_general': records[-1]['val_nll_general'],
                      'identical_resumed_updates': 3,
                      'p2_store_documents': p2['documents'] if with_p2 else None,
                      'p2_store_bounded': p2['bounded'] if with_p2 else None}))
