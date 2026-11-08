"""Production consumer exercised with CPU-only synthetic inputs, never an admission."""
import hashlib
import json
import sys
from pathlib import Path

import pytest
import numpy as np
import torch

from experiments.g2b_sft_design import production_replay as production
from experiments.g2b_sft_design.p2_general_store import P2GeneralStore, build
from experiments.g2b_sft_design.chat_token_store import ChatTokenStore, build_manifest_chat_store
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
                     'accepted_for_training': True, 'pair_id': f'pair-{i // 2}',
                     'voice': 'neutral' if i % 2 == 0 else 'ultra',
                     'turns': [['user', f'test question {i // 2}'], ['assistant', 'test answer']]})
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
    dev_sha = json.loads((P2 / 'receipt.json').read_text())['output_files']['DEV.jsonl']['sha256']
    chatpath = tmp_path / 'chat-store.sqlite'
    chat_meta = build_manifest_chat_store(tmp_path / 'manifest.json', d(raw), TOK, production.TOKENIZER,
                                          dev_sha, 32, chatpath)
    chat_store = ChatTokenStore(chatpath, chat_meta['store_sha256'])
    binding = {'sha256': 'a' * 64, 'manifest': manifest, 'store': store, 'chat_store': chat_store, 'root': P2,
               'schedule': {'seeds': [1996, 1997], 'branch_step': 19465, 'unique_target': 5000000, 'updates': 3,
                            'warmup': 1, 'lr': 0.002, 'wsd_cooldown_frac': 0.15}}
    # Test-only injection: no CLI or environment switch can relax production
    # admission or schedule. The actual trainer, replay, DEV and checkpoint run.
    monkeypatch.setattr(production, 'load_bundle', lambda *args: binding)
    monkeypatch.setattr(trainer, 'validate_g2b_production_schedule', lambda *args: None)
    monkeypatch.setattr(trainer, 'validate_g2b_production_arch', lambda *args: None)
    arch = dict(d_model=16, n_heads=2, n_kv_heads=1, head_dim=8,
                n_physical_layers=1, loops=1, shared_ffn_hidden=16,
                num_experts=2, expert_ffn_hidden=8, top_k=1, use_moe=False, use_engram=False)
    (tmp_path / 'arch.json').write_text(json.dumps(arch))
    binding['architecture_sha256'] = hashlib.sha256((tmp_path / 'arch.json').read_bytes()).hexdigest()
    common = ['--data-dir', str(tmp_path), '--tokenizer', str(TOK),
              '--g2b-production-bundle', str(tmp_path / 'unused'), '--g2b-production-bundle-sha', 'a'*64,
              '--device', 'cpu', '--no-persona-eval', '--mix', 'general=1', '--steps', '3',
              '--batch-size', '2', '--seq-len', '32', '--grad-accum', '1', '--warmup', '1',
              '--arch-file', str(tmp_path / 'arch.json'), '--log-every', '1', '--val-every', '3',
              '--val-seqs', '2', '--ckpt-every', '1', '--finite-guard', 'abort',
              '--lr', '0.002', '--lr-schedule', 'wsd', '--wsd-cooldown-frac', '0.15', '--qat-scale', 'q15']
    def run(directory, extra=(), *, cloud=False):
        monkeypatch.setattr(sys, 'argv', ['train', *common, '--save-dir', str(directory), *extra])
        if cloud:
            from experiments.cloud_probe import train_t64cs as cloud_trainer
            cloud_trainer.main()
        else:
            trainer.main()
    full, resume = tmp_path / 'full', tmp_path / 'resume'
    run(full)
    pause = tmp_path / 'pause'
    pause.write_text('hold')
    run(resume, ['--pause-file', str(pause)], cloud=True)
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
    assert 0 < json.loads((full / 'progress.jsonl').read_text().splitlines()[-1])['g2b_production']['realized_chat_share'] < 1
    with pytest.raises(ValueError, match='binding or update contract'):
        run(resume, ['--lr', '0.007'])
    from experiments.g2b_sft_design.templates import load_tokenizer
    tok = load_tokenizer(TOK)
    original = production.ProductionReplay(binding, tok, 32, seed=1996, left_len=2)
    original.set_state(a['sampler_state'])
    decay = dict(manifest, phase='decay', manifest_sha256='d' * 64)
    original.transition_decay(decay, tok, chat_store)
    state = original.state()
    continued = production.ProductionReplay(binding, tok, 32, seed=1996, left_len=2)
    continued.transition_decay(decay, tok, chat_store)
    continued.set_state(state)
    for _ in range(3):
        for x, y in zip(original.batch(2, torch.device('cpu')), continued.batch(2, torch.device('cpu'))):
            assert torch.equal(x, y)
    changed = dict(decay, records=[dict(r) for r in decay['records']])
    changed['records'][0]['turns'] = [['user', 'changed identity'], ['assistant', 'answer']]
    wrong = production.ProductionReplay(binding, tok, 32, seed=1996, left_len=2)
    wrong.set_state(a['sampler_state'])
    with pytest.raises(ValueError, match='token store differs'):
        wrong.transition_decay(changed, tok, chat_store)
    # One record reaches the cap across phases, rather than restarting its
    # exposure count when a new source-qualified view is bound.
    one = dict(manifest, records=manifest['records'][:1], manifest_sha256='f' * 64)
    one_binding = dict(binding, manifest=one)
    capped = production.ProductionReplay(one_binding, tok, 32, seed=1996, left_len=2)
    for _ in range(3):
        assert capped._draw('chat') is not None
    capped.transition_decay(dict(one, phase='decay', manifest_sha256='d' * 64), tok, chat_store)
    assert capped._draw('chat') is not None
    with pytest.raises(ValueError, match='incomplete SFT voice pair'):
        capped.transition_sft(dict(one, phase='sft', manifest_sha256='e' * 64), tok, chat_store)
    assert capped._draw('chat') is None
    assert capped.ledger.chat_exposures == 4
    assert capped.ledger.unique_chat_labels == capped._chat.unique_labels
    assert not any(v.get('kind') == 'chat' for v in capped.ledger.records.values())
    # The fallback uses the actual trainer and no stable chat at all.
    fallback = dict(binding, sha256='b' * 64, chat_store=None, stable_general_only=True,
                    manifest={'manifest_sha256': 'b' * 64, 'records': [], 'phase': 'stable'})
    monkeypatch.setattr(production, 'load_bundle', lambda *args: fallback)
    fallback_common = ['--g2b-production-bundle-sha', 'b' * 64]
    fallback_full, fallback_resume = tmp_path / 'fallback-full', tmp_path / 'fallback-resume'
    run(fallback_full, fallback_common)
    pause.write_text('pause')
    run(fallback_resume, [*fallback_common, '--pause-file', str(pause)])
    pause.unlink()
    run(fallback_resume, [*fallback_common, '--pause-file', str(pause)])
    fa = torch.load(fallback_full / 'latest.pt', map_location='cpu', weights_only=False)
    fb = torch.load(fallback_resume / 'latest.pt', map_location='cpu', weights_only=False)
    assert fa['sampler_state'] == fb['sampler_state']
    assert fa['sampler_state']['compact_chat'] is None
    assert fa['sampler_state']['ledger']['counts']['stable']['chat'] == 0
    assert all(torch.equal(v, fb['model_state_dict'][k]) for k, v in fa['model_state_dict'].items())
    from experiments.g2b_sft_design import chat_scaled_plan
    scaled_base = production.ProductionReplay(fallback, tok, 32, seed=1996, left_len=2)
    scaled_base.set_state(fa['sampler_state'])
    scaled_plan = chat_scaled_plan.plan
    monkeypatch.setattr(chat_scaled_plan, 'plan', lambda records, prior: scaled_plan(
        records, prior, windows_per_update=2, minimum_updates=1))
    planned, planned_limits = chat_scaled_plan.plan_branch(
        scaled_base, dict(manifest, phase='sft', manifest_sha256='e' * 64), chat_store, chat_store, tok)
    assert planned['updates'] == 24 and not planned_limits.any()
    scaled_base.transition_decay(decay, tok, chat_store, max_exposures=planned_limits)
    assert scaled_base._chat.remaining == 0
    assert scaled_base.batch(1, torch.device('cpu'))[0].shape == (1, 32)
    scaled_base.batch(1, torch.device('cpu'))
    assert scaled_base.reduced_chat_draws == 1
    monkeypatch.setattr(chat_scaled_plan, 'plan', scaled_plan)
    reserved = production.ProductionReplay(fallback, tok, 32, seed=1996, left_len=2)
    reserved.set_state(fa['sampler_state'])
    limits = np.full(chat_store.count, 4, dtype=np.uint8)
    limits[:2] = 0
    reserved.transition_decay(decay, tok, chat_store, max_exposures=limits)
    for _ in range(10):
        assert reserved._draw('chat') is not None
    assert reserved._chat.exposures[0] == 0
    reserved_snapshot = reserved.state()
    resumed_reserved = production.ProductionReplay(fallback, tok, 32, seed=1996, left_len=2)
    resumed_reserved.transition_decay(decay, tok, chat_store, max_exposures=limits)
    resumed_reserved.set_state(reserved_snapshot)
    assert all(torch.equal(x, y) for x, y in zip(reserved.batch(1, torch.device('cpu')),
                                                resumed_reserved.batch(1, torch.device('cpu'))))
    sft_view = dict(manifest, phase='sft', manifest_sha256='e' * 64)
    reserved.transition_sft(sft_view, tok, chat_store, ordered=True)
    assert reserved._draw('chat', ordinal=0) is not None
    ordered_snapshot = reserved.state()
    ordered_clone = production.ProductionReplay(fallback, tok, 32, seed=1996, left_len=2)
    ordered_clone.transition_decay(decay, tok, chat_store, max_exposures=limits)
    ordered_clone.transition_sft(sft_view, tok, chat_store, ordered=True)
    ordered_clone.set_state(ordered_snapshot)
    assert reserved._draw('chat', ordinal=1) == ordered_clone._draw('chat', ordinal=1)
    pre = production.ProductionReplay(fallback, tok, 32, seed=1996, left_len=2)
    pre.set_state(fa['sampler_state'])
    pre.transition_decay(decay, tok, chat_store)
    snap = pre.state()
    post = production.ProductionReplay(fallback, tok, 32, seed=1996, left_len=2)
    post.transition_decay(decay, tok, chat_store)
    post.set_state(snap)
    for _ in range(4):
        for x, y in zip(pre.batch(2, torch.device('cpu')), post.batch(2, torch.device('cpu'))):
            assert torch.equal(x, y)
    assert pre.ledger.counts['decay']['chat'] > 0
    assert pre.ledger.counts['decay']['general'] > 0
    assert max(pre._chat.exposures) <= 4
    pre.transition_sft(dict(manifest, phase='sft', manifest_sha256='e' * 64), tok, chat_store)
    pre.batch(2, torch.device('cpu'))
    assert pre.ledger.counts['sft']['chat'] > 0
    assert pre.ledger.counts['sft']['general'] == 0
    assert max(pre._chat.exposures) <= 4
    while pre._draw('chat') is not None:
        pass
    post.transition_sft(dict(manifest, phase='sft', manifest_sha256='e' * 64), tok, chat_store)
    post.set_state(pre.state())
    for x, y in zip(pre.batch(1, torch.device('cpu')), post.batch(1, torch.device('cpu'))):
        assert torch.equal(x, y)
    assert pre.ledger.counts['sft']['general'] > 0
    assert pre.reduced_chat_draws == 1
    again = production.ProductionReplay(fallback, tok, 32, seed=1996, left_len=2)
    again.transition_decay(decay, tok, chat_store)
    again.transition_sft(dict(manifest, phase='sft', manifest_sha256='e' * 64), tok, chat_store)
    again.set_state(pre.state())
    assert again.reduced_chat_draws == 1
    assert max(again._chat.exposures) <= 4
    monkeypatch.setattr(production, 'load_bundle', lambda *args: binding)
    # Test-only early branch: hold, refuse absent branch binding, then resume
    # the same trainer with decay/SFT admission injected and saved by hash.
    binding['schedule']['branch_step'] = 1
    branch_dir = tmp_path / 'branch-run'
    run(branch_dir)
    assert (branch_dir / 'g2b_production_branch.pt').is_file()
    with pytest.raises(RuntimeError, match='pinned decay and SFT admission bundle'):
        run(branch_dir)
    branch = {'sha256': 'c' * 64, 'decay': decay,
              'sft': dict(manifest, phase='sft', manifest_sha256='e' * 64),
              'decay_store': chat_store, 'sft_store': chat_store}
    # The actual stable-hold checkpoint is consumed by the branch finalizer;
    # admission inputs and tiny 2-window geometry are explicitly test-only.
    from experiments.g2b_sft_design import scaled_branch_finalize as bf
    stable_file = tmp_path / 'test-stable.json'; stable_file.write_text('{}')
    stable_sha = hashlib.sha256(stable_file.read_bytes()).hexdigest()
    hold_data = torch.load(branch_dir / 'g2b_production_branch.pt', map_location='cpu', weights_only=False)
    hold_data['g2b_production_bundle_sha256'] = stable_sha
    hold_file = tmp_path / 'test-hold.pt'; torch.save(hold_data, hold_file)
    hold_sha = hashlib.sha256(hold_file.read_bytes()).hexdigest()
    dummy_ref = {'path': str(tmp_path / 'arch.json'), 'sha256': '0' * 64}
    draft_file = tmp_path / 'test-draft.json'
    draft_file.write_text(json.dumps({'schema': 't64-g2b-branch-bundle-v1',
        'stable_bundle_sha256': stable_sha,
        'decay': {k: dict(dummy_ref) for k in ('manifest', 'rights', 'leakage', 'chat_store')},
        'sft': {k: dict(dummy_ref) for k in ('manifest', 'rights', 'leakage', 'chat_store')}}))
    draft_sha = hashlib.sha256(draft_file.read_bytes()).hexdigest()
    binding['schedule']['seq_len'] = 32
    monkeypatch.setattr(bf, 'load_bundle', lambda *args: binding)
    monkeypatch.setattr(bf, 'load_branch_bundle', lambda *args, **kwargs: branch)
    original_plan = chat_scaled_plan.plan
    monkeypatch.setattr(chat_scaled_plan, 'plan', lambda records, prior: original_plan(
        records, prior, windows_per_update=2, minimum_updates=1))
    frozen = bf.finalize(stable_file, stable_sha, draft_file, draft_sha, hold_file, hold_sha,
                         TOK, 1996, tmp_path / 'test-frozen-branch')
    assert frozen['sft_status'] == 'planned' and frozen['sft_updates'] > 0
    frozen_payload = json.loads(Path(frozen['path']).read_text())
    assert frozen_payload['scaled_sft']['hold_checkpoint_sha256'] == hold_sha
    assert len(bytes.fromhex(frozen_payload['scaled_sft']['decay_limits_hex'])) == chat_store.count
    with pytest.raises(ValueError, match='hash mismatch'):
        bf.finalize(stable_file, stable_sha, draft_file, draft_sha, hold_file, '0' * 64,
                    TOK, 1996, tmp_path / 'bad-frozen-branch')
    # Actual trainer path: pinned hold -> frozen reservation -> decay -> ordered
    # all-chat SFT, with an interruption and exact CPU resume comparison.
    import shutil
    frozen_sha = hashlib.sha256(Path(frozen['path']).read_bytes()).hexdigest()
    scaled_binding = dict(binding, sha256=stable_sha, sft_policy='chat-scaled')
    scaled_branch = dict(branch, sha256=frozen_sha, scaled_sft=frozen_payload['scaled_sft'])
    monkeypatch.setattr(production, 'load_bundle', lambda *args: scaled_binding)
    monkeypatch.setattr(production, 'load_branch_bundle', lambda *args: scaled_branch)
    scaled_dir = tmp_path / 'scaled-main'
    scaled_dir.mkdir()
    shutil.copyfile(hold_file, scaled_dir / 'latest.pt')
    scaled_args = ['--g2b-production-bundle-sha', stable_sha,
                   '--g2b-branch-bundle', frozen['path'], '--g2b-branch-bundle-sha', frozen_sha]
    bad_hold = tmp_path / 'scaled-bad-hold'; bad_hold.mkdir()
    shutil.copyfile(hold_file, bad_hold / 'latest.pt')
    altered = dict(scaled_branch, scaled_sft=dict(scaled_branch['scaled_sft'], hold_checkpoint_sha256='0' * 64))
    monkeypatch.setattr(production, 'load_branch_bundle', lambda *args: altered)
    with pytest.raises(ValueError, match='hold checkpoint hash mismatch'):
        run(bad_hold, scaled_args)
    altered_plan = dict(scaled_branch['scaled_sft']['plan'], valid_targets=0)
    altered = dict(scaled_branch, scaled_sft=dict(scaled_branch['scaled_sft'], plan=altered_plan))
    monkeypatch.setattr(production, 'load_branch_bundle', lambda *args: altered)
    with pytest.raises(ValueError, match='plan differs from restored hold'):
        run(bad_hold, scaled_args)
    monkeypatch.setattr(production, 'load_branch_bundle', lambda *args: scaled_branch)
    run(scaled_dir, scaled_args)
    scaled_origin = scaled_dir / 'latest.pt'
    scaled_origin_sha = hashlib.sha256(scaled_origin.read_bytes()).hexdigest()
    plan = frozen_payload['scaled_sft']['plan']
    scaled_sft_args = [*scaled_args, '--g2b-sft-from', str(scaled_origin),
                       '--g2b-sft-from-sha', scaled_origin_sha, '--steps', str(plan['updates']),
                       '--warmup', str(plan['warmup']), '--lr', '0.0001', '--wsd-cooldown-frac', '0.1',
                       '--ckpt-every', '9999', '--keep-ckpts', '1']
    scaled_full, scaled_resumed = tmp_path / 'scaled-sft-full', tmp_path / 'scaled-sft-resumed'
    run(scaled_full, scaled_sft_args)
    pause.write_text('pause scaled SFT')
    run(scaled_resumed, [*scaled_sft_args, '--pause-file', str(pause)])
    pause.unlink()
    run(scaled_resumed, [*scaled_sft_args, '--pause-file', str(pause)])
    for directory in (scaled_full, scaled_resumed):
        for boundary in frozen_payload['scaled_sft']['checkpoint_selection']['sft_updates']:
            name = 'final.pt' if boundary == plan['updates'] else f'ckpt_step_{boundary}.pt'
            saved = torch.load(directory / name, map_location='cpu', weights_only=False)
            assert saved['step'] == boundary
    full_scaled = torch.load(scaled_full / 'latest.pt', map_location='cpu', weights_only=False)
    resumed_scaled = torch.load(scaled_resumed / 'latest.pt', map_location='cpu', weights_only=False)
    assert full_scaled['step'] == plan['updates']
    assert full_scaled['sampler_state'] == resumed_scaled['sampler_state']
    assert full_scaled['sampler_state']['scaled_cursor'] == 2 * plan['updates']
    assert full_scaled['sampler_state']['ledger']['counts']['sft']['general'] == 0
    assert all(torch.equal(v, resumed_scaled['model_state_dict'][k]) for k, v in full_scaled['model_state_dict'].items())
    for k, state in full_scaled['optimizer']['state'].items():
        assert all(torch.equal(v, resumed_scaled['optimizer']['state'][k][name]) if isinstance(v, torch.Tensor)
                   else v == resumed_scaled['optimizer']['state'][k][name] for name, v in state.items())
    # Explicit zero-source SFT reuses the decay store and still passes the
    # actual hold finalizer and trainer's origin-bound skip path.
    empty_path = tmp_path / 'empty-sft.json'
    empty_path.write_text(json.dumps({'version': 1, 'role': 'TRAIN', 'phase': 'sft',
        'empty_sft': True, 'train_source_families': ['test'], 'sources': []}))
    empty_sha = hashlib.sha256(empty_path.read_bytes()).hexdigest()
    empty_view = read_manifest(empty_path, empty_sha, 'TRAIN', allow_empty_sft=True)
    empty_branch = dict(branch, sft=empty_view)
    monkeypatch.setattr(bf, 'load_branch_bundle', lambda *args, **kwargs: empty_branch)
    monkeypatch.setattr(chat_scaled_plan, 'plan', lambda records, prior: original_plan(
        records, prior, windows_per_update=2, minimum_updates=1000))
    skipped = bf.finalize(stable_file, stable_sha, draft_file, draft_sha, hold_file, hold_sha,
                          TOK, 1996, tmp_path / 'test-skipped-branch')
    skipped_payload = json.loads(Path(skipped['path']).read_text())
    assert skipped_payload['scaled_sft']['plan']['status'] == 'skipped'
    skipped_sha = hashlib.sha256(Path(skipped['path']).read_bytes()).hexdigest()
    skipped_branch = dict(empty_branch, sha256=skipped_sha, scaled_sft=skipped_payload['scaled_sft'])
    monkeypatch.setattr(production, 'load_branch_bundle', lambda *args: skipped_branch)
    skipped_main = tmp_path / 'skipped-main'; skipped_main.mkdir()
    shutil.copyfile(hold_file, skipped_main / 'latest.pt')
    skipped_args = ['--g2b-production-bundle-sha', stable_sha, '--g2b-branch-bundle', skipped['path'],
                    '--g2b-branch-bundle-sha', skipped_sha]
    run(skipped_main, skipped_args)
    skipped_origin = skipped_main / 'latest.pt'
    skipped_origin_sha = hashlib.sha256(skipped_origin.read_bytes()).hexdigest()
    skipped_sft = tmp_path / 'skipped-sft'
    run(skipped_sft, [*skipped_args, '--g2b-sft-from', str(skipped_origin),
                      '--g2b-sft-from-sha', skipped_origin_sha, '--steps', '0', '--warmup', '0',
                      '--lr', '0.0001', '--wsd-cooldown-frac', '0.1'])
    assert json.loads((skipped_sft / 'g2b_sft_skipped.json').read_text())['main_checkpoint_sha256'] == skipped_origin_sha
    assert not (skipped_sft / 'latest.pt').exists()
    monkeypatch.setattr(production, 'load_bundle', lambda *args: binding)
    monkeypatch.setattr(chat_scaled_plan, 'plan', original_plan)
    monkeypatch.setattr(production, 'load_branch_bundle', lambda *args: branch)
    run(branch_dir, ['--g2b-branch-bundle', str(tmp_path / 'unused-branch'),
                     '--g2b-branch-bundle-sha', 'c' * 64])
    final = torch.load(branch_dir / 'latest.pt', map_location='cpu', weights_only=False)
    assert final['step'] == 3 and final['sampler_state']['phase'] == 'decay'
    assert final['g2b_branch_bundle_sha256'] == 'c' * 64
    decay_resume = tmp_path / 'decay-resume'
    run(decay_resume)
    pause.write_text('hold decay')
    decay_args = ['--g2b-branch-bundle', str(tmp_path / 'unused-branch'),
                  '--g2b-branch-bundle-sha', 'c' * 64, '--pause-file', str(pause)]
    run(decay_resume, decay_args)
    pause.unlink()
    run(decay_resume, decay_args, cloud=True)
    dec = torch.load(decay_resume / 'latest.pt', map_location='cpu', weights_only=False)
    assert dec['sampler_state'] == final['sampler_state']
    assert all(torch.equal(v, dec['model_state_dict'][k]) for k, v in final['model_state_dict'].items())
    origin = branch_dir / 'latest.pt'
    origin_sha = hashlib.sha256(origin.read_bytes()).hexdigest()
    sft_args = ['--g2b-branch-bundle', str(tmp_path / 'unused-branch'),
                '--g2b-branch-bundle-sha', 'c' * 64, '--g2b-sft-from', str(origin),
                '--g2b-sft-from-sha', origin_sha, '--lr', '0.0001', '--wsd-cooldown-frac', '0.1']
    sft_full, sft_resumed = tmp_path / 'sft-full', tmp_path / 'sft-resumed'
    run(sft_full, sft_args)
    pause.write_text('hold')
    run(sft_resumed, [*sft_args, '--pause-file', str(pause)], cloud=True)
    pause.unlink()
    run(sft_resumed, [*sft_args, '--pause-file', str(pause)])
    sf = torch.load(sft_full / 'latest.pt', map_location='cpu', weights_only=False)
    sr = torch.load(sft_resumed / 'latest.pt', map_location='cpu', weights_only=False)
    assert sf['step'] == sr['step'] == 3 and sf['qat_enabled']
    assert sf['g2b_sft_main_sha256'] == origin_sha
    assert sf['sampler_state'] == sr['sampler_state']
    assert sf['sampler_state']['phase'] == 'sft'
    assert sf['sampler_state']['ledger']['counts']['sft']['chat'] > 0
    assert sf['sampler_state']['ledger']['counts']['sft']['general'] == 0
    assert all(torch.equal(v, sr['model_state_dict'][k]) for k, v in sf['model_state_dict'].items())
    assert all(int(v['step'].item()) == 3 for v in sf['optimizer']['state'].values() if 'step' in v)
    for k, state in sf['optimizer']['state'].items():
        assert all(torch.equal(v, sr['optimizer']['state'][k][name]) if isinstance(v, torch.Tensor)
                   else v == sr['optimizer']['state'][k][name] for name, v in state.items())
    with pytest.raises(ValueError, match='main checkpoint hash mismatch'):
        run(tmp_path / 'bad-sft', [*sft_args, '--g2b-sft-from-sha', '0' * 64])
    with pytest.raises(ValueError, match='binding or update contract'):
        run(sft_resumed, [*sft_args, '--lr', '0.0002'])

    # Real trainer gate at scaled test-only boundaries: reject without writing
    # the failed checkpoint, then resume using the persisted first DEV BPB.
    from experiments.g2b_sft_design import trajectory
    monkeypatch.setattr(trajectory, 'POSITIONS', (64, 128))
    gated_binding = dict(binding, trajectory={'mode': 'test-only'})
    gated_binding['schedule'] = dict(binding['schedule'], branch_step=19465)
    monkeypatch.setattr(production, 'load_bundle', lambda *args: gated_binding)
    original_validate = trainer.validate
    scores = iter([1.0, 0.99, 0.96])
    def validation(model, sampler, device, n_seqs, batch_size):
        if n_seqs == 2**31 - 1:
            return {'val_bpb_general': next(scores)}
        return original_validate(model, sampler, device, n_seqs, batch_size)
    monkeypatch.setattr(trainer, 'validate', validation)
    gated = tmp_path / 'gated'
    with pytest.raises(ValueError, match='did not improve'):
        run(gated, ['--ckpt-at-tokens', '128'])
    ck = torch.load(gated / 'latest.pt', map_location='cpu', weights_only=False)
    assert ck['step'] == 1 and ck['g2b_trajectory_state'] == {'64': 1.0}
    assert not (gated / 'ckpt_tok_128.pt').exists()
    run(gated, ['--ckpt-at-tokens', '128'])
    ck = torch.load(gated / 'latest.pt', map_location='cpu', weights_only=False)
    assert ck['step'] == 3 and ck['g2b_trajectory_state'] == {'64': 1.0, '128': 0.96}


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
        'checks': ['13gram', 'minhash', 'dev', 'eval', 'panels', 'references']})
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
        def lengths(self):
            return [256 * 4000000 + 1]
    monkeypatch.setattr(production, 'open_production_p2', lambda **kwargs: Store())
    class Chat:
        seq_len = 256
        tokenizer_sha = production.TOKENIZER
        dev_sha = 'd' * 64
        def extends(self, previous):
            return True
        def get(self, record_id):
            return {'source_id': 'source', 'labels': [1], 'n_labels': 1}
    monkeypatch.setattr(production, 'ChatTokenStore', lambda *args: Chat())
    monkeypatch.setattr(production, 'receipt_dev_sha', lambda *args: 'd' * 64)
    schedule = {'seeds': [1996, 1997], 'updates': 22900, 'branch_step': 19465,
                'batch_size': 32, 'seq_len': 256, 'grad_accum': 16, 'warmup': 100,
                'lr': 0.002, 'min_lr_frac': 0.1, 'wsd_cooldown_frac': 0.15,
                'qat_bits': 4, 'qat_scale': 'q15', 'unique_target': 5000000}
    trajectory = write('trajectory.json', json.loads(Path('experiments/g2b_sft_design/trajectory_bound.json').read_text()))
    bundle = {'schema': 't64-g2b-production-bundle-v1', 'status': 'UNCLEAN', 'schedule': schedule,
              'stable_chat': {'shard': 1, 'manifest': manifest, 'rights': rights, 'leakage': leakage, 'chat_store': dummy},
              'branch_rules': rule, 'trajectory_bound': trajectory, 'architecture': dummy, 'p2': {'root': '.', 'store': dummy, 'audit': dummy}}
    from experiments.g2b_sft_design.capacity_projection import conservative_plan, bind_stable_record_bounds
    bundle['capacity_preflight'] = bind_stable_record_bounds(conservative_plan(4000000, 1024000000),
        {'records': [{'record_id': 'one', 'source_id': 'source'}]}, Chat())
    bundle['reduced_data_exposure'] = False
    unplanned = dict(bundle); unplanned.pop('capacity_preflight')
    u = write('unplanned.json', unplanned)
    with pytest.raises(ValueError, match='missing conservative capacity preflight'):
        production.load_bundle(tmp_path / u['path'], u['sha256'], tok)
    missing_trajectory = dict(bundle); missing_trajectory.pop('trajectory_bound')
    mt = write('missing-trajectory.json', missing_trajectory)
    with pytest.raises(ValueError, match='missing pinned trajectory bound'):
        production.load_bundle(tmp_path / mt['path'], mt['sha256'], tok)
    damaged_trajectory = dict(bundle, trajectory_bound=dict(trajectory, sha256='0' * 64))
    bt = write('bad-trajectory.json', damaged_trajectory)
    with pytest.raises(ValueError, match='hash mismatch'):
        production.load_bundle(tmp_path / bt['path'], bt['sha256'], tok)
    b = write('bundle.json', bundle)
    loaded = production.load_bundle(tmp_path / b['path'], b['sha256'], tok)
    assert loaded['manifest']['records'][0]['record_id'] == 'one'
    # The real bundle loader must admit exactly the new 16x32 memory note,
    # while retaining read compatibility with the legacy 32x16 fixture above.
    micro_schedule = dict(schedule, batch_size=16, micro_batch=16, grad_accum=32,
                          memory_note=production.MICRO_BATCH_NOTE)
    micro_bundle = write('micro-bundle.json', dict(bundle, schedule=micro_schedule))
    assert production.load_bundle(tmp_path / micro_bundle['path'], micro_bundle['sha256'], tok)['schedule']['micro_batch'] == 16
    changed_note = write('bad-micro-note.json', dict(bundle, schedule=dict(micro_schedule, memory_note='changed')))
    with pytest.raises(ValueError, match='frozen schedule'):
        production.load_bundle(tmp_path / changed_note['path'], changed_note['sha256'], tok)
    schedule['seeds'] = [42]
    other = write('other-seed-bundle.json', bundle)
    assert production.load_bundle(tmp_path / other['path'], other['sha256'], tok)['schedule']['seeds'] == [42]
    schedule['seeds'] = [True]
    invalid = write('invalid-seed-bundle.json', bundle)
    with pytest.raises(ValueError, match='seed list'):
        production.load_bundle(tmp_path / invalid['path'], invalid['sha256'], tok)
    schedule['seeds'] = [1996, 1997]
    fallback_bundle = dict(bundle, stable_chat='none', fallback_decay_chat_ratio=[61, 120],
                           capacity_preflight=bind_stable_record_bounds(conservative_plan(4000000, 1024000000, stable_general_only=True), {'records': []}, None))
    f = write('fallback.json', fallback_bundle)
    fallback = production.load_bundle(tmp_path / f['path'], f['sha256'], tok)
    assert fallback['stable_general_only'] and fallback['chat_store'] is None
    assert fallback['manifest']['records'] == []
    from experiments.g2b_sft_design.capacity_projection import conservative_plan
    class ReducedStore(Store):
        def lengths(self):
            return [256 * 2500000 + 1]
    monkeypatch.setattr(production, 'open_production_p2', lambda **kwargs: ReducedStore())
    plan = bind_stable_record_bounds(conservative_plan(2500000, 640000000, stable_general_only=True), {'records': []}, None)
    reduced_bundle = dict(fallback_bundle, capacity_preflight=plan,
                          reduced_data_exposure=plan['reduced_data_exposure'], sft_policy='fixed-1280',
                          schedule=dict(schedule, updates=plan['main_updates'], branch_step=plan['branch_step']))
    reduced = write('fallback-reduced.json', reduced_bundle)
    assert production.load_bundle(tmp_path / reduced['path'], reduced['sha256'], tok)['schedule']['updates'] == plan['main_updates']
    reduced_bundle['capacity_preflight'] = dict(plan, general_eligible_labels=1)
    bad_report = write('fallback-bad-report.json', reduced_bundle)
    with pytest.raises(ValueError, match='capacity binding mismatch'):
        production.load_bundle(tmp_path / bad_report['path'], bad_report['sha256'], tok)
    monkeypatch.setattr(production, 'open_production_p2', lambda **kwargs: Store())
    fallback_bundle['fallback_decay_chat_ratio'] = [1, 2]
    bad = write('fallback-bad.json', fallback_bundle)
    with pytest.raises(ValueError, match='pinned proposed decay mix'):
        production.load_bundle(tmp_path / bad['path'], bad['sha256'], tok)
    def phase(name):
        m = write(name + '.json', {'version': 1, 'role': 'TRAIN', 'phase': name,
            'train_source_families': ['family'], 'sources': [{'source_id': 'source', 'path': 'chat.jsonl',
            'sha256': hashlib.sha256(content).hexdigest(), 'kind': 'chat'}]})
        r = write(name + '-rights.json', {'schema': 't64-g2b-chat-rights-v1', 'status': 'PASS',
            'role': 'TRAIN', 'manifest_sha256': m['sha256']})
        l = write(name + '-leakage.json', {'schema': 't64-g2b-chat-leakage-v1', 'status': 'PASS',
            'role': 'TRAIN', 'manifest_sha256': m['sha256'],
            'checks': ['13gram', 'minhash', 'dev', 'eval', 'panels', 'references']})
        return {'manifest': m, 'rights': r, 'leakage': l, 'chat_store': dummy}
    branch = {'schema': 't64-g2b-branch-bundle-v1', 'stable_bundle_sha256': b['sha256'],
              'decay': phase('decay'), 'sft': phase('sft')}
    ref = write('branch.json', branch)
    bound = production.load_branch_bundle(tmp_path / ref['path'], ref['sha256'], loaded)
    assert bound['decay']['phase'] == 'decay' and bound['sft']['phase'] == 'sft'
    empty = write('empty-sft.json', {'version': 1, 'role': 'TRAIN', 'phase': 'sft',
        'empty_sft': True, 'train_source_families': ['family'], 'sources': []})
    empty_rights = write('empty-rights.json', {'schema': 't64-g2b-chat-rights-v1', 'status': 'PASS',
        'role': 'TRAIN', 'manifest_sha256': empty['sha256']})
    empty_leakage = write('empty-leakage.json', {'schema': 't64-g2b-chat-leakage-v1', 'status': 'PASS',
        'role': 'TRAIN', 'manifest_sha256': empty['sha256'],
        'checks': ['13gram', 'minhash', 'dev', 'eval', 'panels', 'references']})
    empty_branch = dict(branch, sft={'manifest': empty, 'rights': empty_rights,
                                    'leakage': empty_leakage, 'chat_store': dummy})
    eb = write('empty-branch.json', empty_branch)
    with pytest.raises(ValueError, match='manifest requires sources'):
        production.load_branch_bundle(tmp_path / eb['path'], eb['sha256'], loaded, allow_unplanned=True)
    scaled_loaded = dict(loaded, sft_policy='chat-scaled')
    assert production.load_branch_bundle(tmp_path / eb['path'], eb['sha256'], scaled_loaded,
                                         allow_unplanned=True)['sft']['records'] == []
    empty_branch['sft'] = dict(empty_branch['sft'], rights=rights)
    eb_bad = write('empty-branch-bad-receipt.json', empty_branch)
    with pytest.raises(ValueError, match='receipt mismatch'):
        production.load_branch_bundle(tmp_path / eb_bad['path'], eb_bad['sha256'], scaled_loaded,
                                      allow_unplanned=True)
    branch['stable_bundle_sha256'] = fallback['sha256']
    fallback_ref = write('fallback-branch.json', branch)
    fallback_bound = production.load_branch_bundle(tmp_path / fallback_ref['path'], fallback_ref['sha256'], fallback)
    assert fallback_bound['decay']['phase'] == 'decay'
    branch['stable_bundle_sha256'] = b['sha256']
    (tmp_path / ref['path']).write_bytes((tmp_path / ref['path']).read_bytes() + b' ')
    with pytest.raises(ValueError, match='hash mismatch'):
        production.load_branch_bundle(tmp_path / ref['path'], ref['sha256'], loaded)
    branch.pop('sft')
    ref = write('branch.json', branch)
    with pytest.raises(ValueError, match='missing sft admission'):
        production.load_branch_bundle(tmp_path / ref['path'], ref['sha256'], loaded)
    bundle['stable_chat'].pop('rights')
    missing_trajectory = dict(bundle); missing_trajectory.pop('trajectory_bound')
    mt = write('missing-trajectory.json', missing_trajectory)
    with pytest.raises(ValueError, match='missing pinned trajectory bound'):
        production.load_bundle(tmp_path / mt['path'], mt['sha256'], tok)
    damaged_trajectory = dict(bundle, trajectory_bound=dict(trajectory, sha256='0' * 64))
    bt = write('bad-trajectory.json', damaged_trajectory)
    with pytest.raises(ValueError, match='hash mismatch'):
        production.load_bundle(tmp_path / bt['path'], bt['sha256'], tok)
    b = write('bundle.json', bundle)
    with pytest.raises(ValueError, match='missing rights binding'):
        production.load_bundle(tmp_path / b['path'], b['sha256'], tok)
    bundle['stable_chat']['rights'] = rights
    (tmp_path / 'chat.jsonl').write_bytes(content + b'\n')
    missing_trajectory = dict(bundle); missing_trajectory.pop('trajectory_bound')
    mt = write('missing-trajectory.json', missing_trajectory)
    with pytest.raises(ValueError, match='missing pinned trajectory bound'):
        production.load_bundle(tmp_path / mt['path'], mt['sha256'], tok)
    damaged_trajectory = dict(bundle, trajectory_bound=dict(trajectory, sha256='0' * 64))
    bt = write('bad-trajectory.json', damaged_trajectory)
    with pytest.raises(ValueError, match='hash mismatch'):
        production.load_bundle(tmp_path / bt['path'], bt['sha256'], tok)
    b = write('bundle.json', bundle)
    with pytest.raises(ValueError, match='hash mismatch'):
        production.load_bundle(tmp_path / b['path'], b['sha256'], tok)


def test_sft_schedule_ends_at_floor():
    f = trainer.g2b_sft_lr_at
    assert f(0, 1280, 128, 0.0001, 0.00001, 0.1) == pytest.approx(0.0001 / 128)
    assert f(127, 1280, 128, 0.0001, 0.00001, 0.1) == pytest.approx(0.0001)
    assert f(1152, 1280, 128, 0.0001, 0.00001, 0.1) == pytest.approx(0.0001)
    assert f(1279, 1280, 128, 0.0001, 0.00001, 0.1) == pytest.approx(0.00001)


def test_reduced_schedule_enforced_by_real_production_validator():
    from types import SimpleNamespace
    args = SimpleNamespace(g2b_sft_from=None, seed=1996, steps=21900, batch_size=32,
                           seq_len=256, grad_accum=16, warmup=100, lr=0.002,
                           lr_schedule='wsd', wsd_cooldown_frac=0.15, min_lr_frac=0.1,
                           qat_bits=4, qat_scale='q15', optimizer='adamw', weight_decay=0.1,
                           engram_lr_mult=5.0, aux_coef=0.01)
    class Parser:
        def error(self, message):
            raise ValueError(message)
    trainer.validate_g2b_production_schedule(args, Parser(), [1996], {'updates': 21900})
    args.steps = 22900
    with pytest.raises(ValueError, match='frozen PREREG schedule'):
        trainer.validate_g2b_production_schedule(args, Parser(), [1996], {'updates': 21900})
