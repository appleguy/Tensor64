"""Production consumer exercised with CPU-only synthetic inputs, never an admission."""
import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

from experiments.g2b_sft_design import production_replay as production
from experiments.g2b_sft_design.p2_general_store import P2GeneralStore, build
from experiments.g2b_sft_design.source_manifest import read_manifest
from experiments.t64_quality import train_t64cs as trainer

P2 = Path('/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1')
TOK = Path('experiments/g2b_tokenizer/p1_v1/tokenizer.json').resolve()


def test_production_training_consumer_resume(tmp_path, monkeypatch):
    if not P2.is_dir() or not TOK.is_file():
        pytest.skip('original P2 DEV unavailable')
    rows = []
    for i in range(12):
        rows.append({'record_id': f'test-{i}', 'role': 'TRAIN', 'source_family': 'test',
                     'accepted_for_training': True,
                     'turns': [['user', f'test question {i}'], ['assistant', 'test answer']]})
    content = ''.join(json.dumps(r) + '\n' for r in rows).encode()
    (tmp_path / 'chat.jsonl').write_bytes(content)
    d = lambda b: hashlib.sha256(b).hexdigest()
    data = {'version': 1, 'role': 'TRAIN', 'phase': 'stable', 'train_source_families': ['test'],
            'sources': [{'source_id': 'test-only', 'path': 'chat.jsonl', 'sha256': d(content), 'kind': 'chat'}]}
    raw = json.dumps(data).encode()
    (tmp_path / 'manifest.json').write_bytes(raw)
    manifest = read_manifest(tmp_path / 'manifest.json', d(raw), 'TRAIN')
    storepath = tmp_path / 'test.sqlite'
    meta = build(P2, production.P2_RECEIPT, TOK, production.TOKENIZER, storepath, limit=4)
    store = P2GeneralStore(storepath, meta['store_sha256'])
    binding = {'sha256': 'a' * 64, 'manifest': manifest, 'store': store, 'root': P2}
    # Test-only injection: no CLI or environment switch can relax production
    # admission or schedule. The actual trainer, replay, DEV and checkpoint run.
    monkeypatch.setattr(production, 'load_bundle', lambda *args: binding)
    monkeypatch.setattr(trainer, 'validate_g2b_production_schedule', lambda *args: None)
    arch = dict(d_model=16, n_heads=2, n_kv_heads=1, head_dim=8,
                n_physical_layers=1, loops=1, shared_ffn_hidden=16,
                num_experts=2, expert_ffn_hidden=8, top_k=1, use_moe=False, use_engram=False)
    (tmp_path / 'arch.json').write_text(json.dumps(arch))
    common = ['--data-dir', str(tmp_path), '--tokenizer', str(TOK),
              '--g2b-production-bundle', str(tmp_path / 'unused'), '--g2b-production-bundle-sha', 'a'*64,
              '--device', 'cpu', '--no-persona-eval', '--mix', 'general=1', '--steps', '3',
              '--batch-size', '2', '--seq-len', '32', '--grad-accum', '1', '--warmup', '1',
              '--arch-file', str(tmp_path / 'arch.json'), '--log-every', '1', '--val-every', '3',
              '--val-seqs', '2', '--ckpt-every', '1', '--finite-guard', 'abort']
    def run(directory, extra=()):
        monkeypatch.setattr(sys, 'argv', ['train', *common, '--save-dir', str(directory), *extra])
        trainer.main()
    full, resume = tmp_path / 'full', tmp_path / 'resume'
    run(full)
    pause = tmp_path / 'pause'
    pause.write_text('hold')
    run(resume, ['--pause-file', str(pause)])
    pause.unlink()
    run(resume, ['--pause-file', str(pause)])
    a = torch.load(full / 'latest.pt', map_location='cpu', weights_only=False)
    b = torch.load(resume / 'latest.pt', map_location='cpu', weights_only=False)
    assert a['step'] == b['step'] == 3
    assert a['sampler_state'] == b['sampler_state']
    assert all(torch.equal(v, b['model_state_dict'][k]) for k, v in a['model_state_dict'].items())
    assert a['g2b_production_bundle_sha256'] == 'a' * 64
    assert a['sampler_state']['ledger']['counts']['stable']['general'] > 0
    assert a['sampler_state']['ledger']['counts']['stable']['chat'] > 0
    assert 'val_nll_general' in json.loads((full / 'progress.jsonl').read_text().splitlines()[-1])
    with pytest.raises(ValueError, match='binding or update contract'):
        run(resume, ['--lr', '0.007'])


def test_bundle_pins_stable_sources_and_requires_real_receipt_bindings(tmp_path, monkeypatch):
    def write(name, value):
        data = json.dumps(value).encode()
        p = tmp_path / name
        p.write_bytes(data)
        return {'path': name, 'sha256': hashlib.sha256(data).hexdigest()}
    tok = tmp_path / 'tok.json'
    tok.write_bytes(b'test tokenizer')
    monkeypatch.setattr(production, 'TOKENIZER', hashlib.sha256(tok.read_bytes()).hexdigest())
    record = {'record_id': 'one', 'role': 'TRAIN', 'source_family': 'family',
              'accepted_for_training': True, 'turns': [['user', 'q'], ['assistant', 'a']]}
    content = (json.dumps(record) + '\n').encode()
    (tmp_path / 'chat.jsonl').write_bytes(content)
    manifest = write('stable.json', {'version': 1, 'role': 'TRAIN', 'phase': 'stable',
        'train_source_families': ['family'], 'sources': [{'source_id': 'source', 'path': 'chat.jsonl',
        'sha256': hashlib.sha256(content).hexdigest(), 'kind': 'chat'}]})
    rights = write('rights.json', {'schema': 't64-g2b-chat-rights-v1', 'status': 'PASS',
        'role': 'TRAIN', 'manifest_sha256': manifest['sha256']})
    leakage = write('leakage.json', {'schema': 't64-g2b-chat-leakage-v1', 'status': 'PASS',
        'role': 'TRAIN', 'manifest_sha256': manifest['sha256'],
        'checks': ['13gram', 'minhash', 'dev', 'eval', 'panels']})
    rule = write('rules.json', {'schema': 't64-g2b-branch-rules-v1', 'phases': ['decay', 'sft'],
        'role': 'TRAIN', 'max_cumulative_chat_uses': 4, 'rights_and_independent_leakage_required': True})
    dummy = write('dummy.json', {})
    class DB:
        def execute(self, sql):
            return [('family',)]
        def close(self):
            pass
    class Store:
        def _connect(self):
            return DB()
    monkeypatch.setattr(production, 'open_production_p2', lambda **kwargs: Store())
    schedule = {'seeds': [1996, 1997], 'updates': 22900, 'branch_step': 19465,
                'batch_size': 32, 'seq_len': 256, 'grad_accum': 16, 'warmup': 100,
                'lr': 0.002, 'min_lr_frac': 0.1, 'wsd_cooldown_frac': 0.15,
                'qat_bits': 4, 'qat_scale': 'q15', 'unique_target': 5000000}
    bundle = {'schema': 't64-g2b-production-bundle-v1', 'status': 'UNCLEAN', 'schedule': schedule,
              'stable_chat': {'shard': 1, 'manifest': manifest, 'rights': rights, 'leakage': leakage},
              'branch_rules': rule, 'p2': {'root': '.', 'store': dummy, 'audit': dummy}}
    b = write('bundle.json', bundle)
    loaded = production.load_bundle(tmp_path / b['path'], b['sha256'], tok)
    assert loaded['manifest']['records'][0]['record_id'] == 'one'
    bundle['stable_chat'].pop('rights')
    b = write('bundle.json', bundle)
    with pytest.raises(ValueError, match='missing rights binding'):
        production.load_bundle(tmp_path / b['path'], b['sha256'], tok)
    bundle['stable_chat']['rights'] = rights
    (tmp_path / 'chat.jsonl').write_bytes(content + b'\n')
    b = write('bundle.json', bundle)
    with pytest.raises(ValueError, match='hash mismatch'):
        production.load_bundle(tmp_path / b['path'], b['sha256'], tok)
