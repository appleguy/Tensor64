"""Exact update budget controls both the learning-rate horizon and checkpoint."""
import json
import sys

import torch

from experiments.g2b_sft_design.test_sft_open_execution import run


def test_pinned_updates_stop_and_set_schedule(tmp_path, monkeypatch):
    def add_budget(m):
        m.setattr(sys, 'argv', sys.argv + ['--max-updates', '3'])
    seen = run(tmp_path, tmp_path / 'out', False, monkeypatch, hook=add_budget)
    checkpoint = torch.load(tmp_path / 'out/final.pt', map_location='cpu', weights_only=False)
    logs = [json.loads(line) for line in (tmp_path / 'out/sft_log.jsonl').read_text().splitlines()]
    updates = [entry for entry in logs if 'step' in entry]
    assert len(seen) == len(updates) == checkpoint['sft_steps'] == 3
    assert checkpoint['sft_meta']['updates'] == 3
    assert [r['step'] for r in updates] == [1, 2, 3]


def test_prior_base_receipt_checks_path_sha_and_metadata(tmp_path):
    import pytest
    from experiments.g2b_sft_design.sft_open import trusted_base_identity
    base = tmp_path / 'base.pt'
    base.write_bytes(b'base')
    stat = base.stat()
    fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
    receipt = tmp_path / 'receipt.json'
    receipt.write_text(json.dumps({'path': str(base), 'sha256': 'prior-sha',
                                   'stat': {name: getattr(stat, name) for name in fields}}))
    assert trusted_base_identity(base, 'prior-sha', receipt) == 'prior-sha'
    with pytest.raises(ValueError, match='SHA mismatch'):
        trusted_base_identity(base, 'different-sha', receipt)
    base.write_bytes(b'changed')
    with pytest.raises(ValueError, match='metadata mismatch'):
        trusted_base_identity(base, 'prior-sha', receipt)
