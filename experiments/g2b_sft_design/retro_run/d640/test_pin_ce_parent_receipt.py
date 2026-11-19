import json

import pytest

from experiments.g2b_sft_design.retro_run.d640 import pin_ce_parent_receipt as receipt


def test_prior_receipt_and_changed_base(tmp_path, monkeypatch):
    base, script, log, manifest, out = [tmp_path / n for n in ('base', 'job.sh', 'job.log', 'export.json', 'out.json')]
    base.write_bytes(b'checkpoint')
    monkeypatch.setattr(receipt, 'BASE', str(base))
    script.write_text('\n'.join(['R=/srv/wNVM/AI_Agent_Runtime', 'D=$R/t64-d640-posttrain-run-s1997-ce',
                                 'CKPT=$D/sft/final.pt', receipt.SHA + '  $CKPT']))
    log.write_text('[2099-01-01T00:00:00Z] START 29-lead-23c-fixed95-ce.sh CUDA_DEV=2\n' +
                   str(base) + ': OK\n[2099-01-01T00:00:01Z] EXIT 29-lead-23c-fixed95-ce.sh rc=0\n')
    manifest.write_text(json.dumps({'checkpoint_sha256': receipt.SHA}))
    receipt.pin(base, script, log, manifest, out)
    assert json.loads(out.read_text())['sha256'] == receipt.SHA
    log.write_text(log.read_text().replace('rc=0', 'rc=1'))
    with pytest.raises(ValueError, match='did not succeed'):
        receipt.pin(base, script, log, manifest, tmp_path / 'other.json')
