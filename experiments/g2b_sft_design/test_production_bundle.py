import hashlib
import json
from pathlib import Path

import pytest
from experiments.g2b_sft_design import production_bundle as b
from experiments.g2b_sft_design import chat_leakage_receipt, chat_rights_receipt, chat_token_store


def test_prepare_and_finalize_order_and_fail_closed(tmp_path, monkeypatch):
    root = tmp_path / 'root'; root.mkdir()
    store = tmp_path / 'store'; store.write_bytes(b'general')
    audit = tmp_path / 'audit'; audit.write_text('{}')
    tokenizer = tmp_path / 'tokenizer'; tokenizer.write_bytes(b'tokenizer')
    arch = tmp_path / 'arch'; arch.write_text('{}')
    monkeypatch.setattr(b, 'TOKENIZER', b.sha(tokenizer))
    monkeypatch.setattr(b, 'open_production_p2', lambda **kw: object())
    checked = []
    monkeypatch.setattr(b, 'validate_trainer_config', lambda bundle, arch: checked.append(bundle['schedule']['seeds']))
    pending = b.prepare(root, store, b.sha(store), audit, tokenizer, arch, tmp_path / 'pending', [42])
    payload = json.loads(Path(pending['path']).read_text())
    assert payload['stable_chat'] == {'shard': 1, 'pending': True}
    assert payload['schedule']['seeds'] == [42]
    source = tmp_path / 'input'; source.write_text('source')
    seen = []
    def leakage(manifest, manifest_sha, screened, output, root, args):
        seen.append('leakage')
        screened.write_text('screened')
        output.write_text('leakage')
        return {'status': 'PASS', 'manifest_sha256': b.sha(screened)}
    def rights(manifest, digest, root, args):
        seen.append('rights')
        assert digest == b.sha(manifest)
        return {'status': 'PASS'}
    def store_builder(manifest, digest, tokenizer, tokenizer_sha, dev_sha, seq_len, output):
        seen.append('store')
        assert digest == b.sha(manifest)
        output.write_bytes(b'chat')
        return {'store_sha256': b.sha(output)}
    monkeypatch.setattr(chat_leakage_receipt, 'build', leakage)
    monkeypatch.setattr(chat_rights_receipt, 'build', rights)
    monkeypatch.setattr(chat_token_store, 'build_manifest_chat_store', store_builder)
    monkeypatch.setattr(b, 'receipt_dev_sha', lambda root: 'd' * 64)
    monkeypatch.setattr(b, 'load_bundle', lambda path, digest, tok: seen.append('load'))
    final = b.finalize(pending['path'], pending['sha256'], source, b.sha(source), tmp_path / 'final')
    result = json.loads(Path(final['path']).read_text())
    assert seen == ['leakage', 'rights', 'store', 'load']
    assert result['stable_chat']['manifest']['sha256'] == b.sha(tmp_path / 'final/stable-screened.json')
    assert checked == [[42], [42]]
    monkeypatch.setattr(chat_rights_receipt, 'build', lambda *args: {'status': 'FAIL'})
    with pytest.raises(ValueError, match='rights receipt failed'):
        b.finalize(pending['path'], pending['sha256'], source, b.sha(source), tmp_path / 'denied')
    assert not (tmp_path / 'denied/bundle.json').exists()
    with pytest.raises(ValueError, match='hash mismatch'):
        b.finalize(pending['path'], '0' * 64, source, b.sha(source), tmp_path / 'tampered')


def test_finalize_general_only(tmp_path, monkeypatch):
    token = tmp_path / 'token'; token.write_bytes(b'token')
    monkeypatch.setattr(b, 'TOKENIZER', b.sha(token))
    pending = tmp_path / 'pending.json'
    pending.write_text(json.dumps({'schema': 't64-g2b-production-bundle-v1',
        'stable_chat': {'pending': True, 'shard': 1},
        'architecture': {'path': 'arch', 'sha256': 'a' * 64},
        'tokenizer': {'path': str(token), 'sha256': b.sha(token)}, 'schedule': b.SCHEDULE}))
    monkeypatch.setattr(b, 'validate_trainer_config', lambda *args: None)
    class Store:
        def lengths(self):
            return [256 * 2500000 + 1]
    monkeypatch.setattr(b, 'load_bundle', lambda *args: {'store': Store()})
    result = b.finalize_general_only(pending, b.sha(pending), tmp_path / 'final')
    bundle = json.loads(Path(result['path']).read_text())
    assert bundle['stable_chat'] == 'none'
    assert bundle['fallback_decay_chat_ratio'] == [61, 120]
    assert bundle['capacity_preflight']['status'] == 'illustrative-not-realized'
    assert bundle['capacity_preflight']['scenarios'][0]['unique_chat_labels'] == 250000
    with pytest.raises(ValueError, match='hash mismatch'):
        b.finalize_general_only(pending, '0' * 64, tmp_path / 'bad')
    class TooSmall:
        def lengths(self):
            return [257]
    monkeypatch.setattr(b, 'load_bundle', lambda *args: {'store': TooSmall()})
    with pytest.raises(ValueError, match='four exposures'):
        b.finalize_general_only(pending, b.sha(pending), tmp_path / 'general-cap')
    assert not (tmp_path / 'general-cap' / 'bundle.json').exists()
