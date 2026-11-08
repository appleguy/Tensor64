import json
from pathlib import Path
import pytest
from experiments.g2b_sft_design import stage_wrx80 as s


def test_stages_pinned_pending_and_final_without_changing_inputs(tmp_path, monkeypatch):
    src = tmp_path / 'source'; src.mkdir()
    p2 = src / 'p2'; p2.mkdir()
    def put(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return {'path': str(path), 'sha256': s.digest(path)}
    arch = put(src / 'arch', b'arch')
    rules = put(src / 'rules', b'rules')
    trajectory = put(src / 'trajectory', b'trajectory')
    tok = put(src / 'tok', b'tok')
    monkeypatch.setattr(s, 'TOKENIZER', tok['sha256'])
    store = put(p2 / 'store', b'store')
    audit = put(p2 / 'audit', b'audit')
    dev = put(p2 / 'DEV.jsonl', b'dev')
    raw = put(p2 / 'DEV.utf8.bin', b'raw')
    receipt = put(p2 / 'receipt.json', json.dumps({'output_files': {'DEV.jsonl': dev, 'DEV.utf8.bin': raw}}).encode())
    checker = put(p2 / 'checker_receipt.json', b'checker')
    monkeypatch.setattr(s, 'P2_RECEIPT', receipt['sha256'])
    monkeypatch.setattr(s, 'P2_CHECKER', checker['sha256'])
    source = put(src / 'nested/chat.jsonl', b'chat')
    manifest = put(src / 'manifest.json', json.dumps({'sources': [{'path': 'nested/chat.jsonl', 'sha256': source['sha256']}]}).encode())
    rights = put(src / 'rights', b'rights')
    leakage = put(src / 'leak', b'leak')
    chat_store = put(src / 'chat-store', b'chat-store')
    payload = {'schema': 't64-g2b-production-bundle-v1', 'status': 'UNCLEAN', 'architecture': arch,
        'branch_rules': rules, 'trajectory_bound': trajectory, 'tokenizer': tok, 'p2': {'root': str(p2), 'store': store, 'audit': audit},
        'stable_chat': {'shard': 1, 'pending': True}}
    bundle = src / 'bundle.json'; bundle.write_text(json.dumps(payload))
    pending = s.stage(bundle, s.digest(bundle), tmp_path / 'pending')
    assert pending['pending'] is True
    assert (tmp_path / 'pending/p2/DEV.utf8.bin').read_bytes() == b'raw'
    payload['stable_chat'] = {'shard': 1, 'manifest': manifest, 'rights': rights, 'leakage': leakage, 'chat_store': chat_store}
    bundle.write_text(json.dumps(payload))
    result = s.stage(bundle, s.digest(bundle), tmp_path / 'final')
    output = json.loads(Path(result['path']).read_text())
    assert result['pending'] is False
    assert s.digest(output['trajectory_bound']['path']) == trajectory['sha256']
    assert s.digest(output['stable_chat']['manifest']['path']) == manifest['sha256']
    assert (tmp_path / 'final/chat/nested/chat.jsonl').read_bytes() == b'chat'
    assert output['p2']['root'] == str((tmp_path / 'final/p2').resolve())
    with pytest.raises(FileExistsError):
        s.stage(bundle, s.digest(bundle), tmp_path / 'final')
    (p2 / 'store').write_bytes(b'changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        s.stage(bundle, s.digest(bundle), tmp_path / 'bad')
    assert not (tmp_path / 'bad/bundle.json').exists()


def test_source_mapping_longest_prefix(tmp_path):
    assert s.mapped('/old/root/p2/x', [('/old', str(tmp_path / 'wrong')), ('/old/root', str(tmp_path))]) == tmp_path / 'p2/x'
