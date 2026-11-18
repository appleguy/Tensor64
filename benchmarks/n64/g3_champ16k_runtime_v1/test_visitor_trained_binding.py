"""Reject plausible same-vocabulary substitutions in the trained visitor."""
import hashlib
import json

import pytest

from build_visitor_demo import bind_trained_export


def test_exact_export_binding(tmp_path):
    export = tmp_path / 'export.json'
    payload = dict(tokenizer_sha256='tok', checkpoint_sha256='ckpt', architecture_sha256='arch')
    export.write_text(json.dumps(payload))
    bound = dict(checkpoint_sha256='ckpt', architecture_sha256='arch',
                 export_manifest_sha256=hashlib.sha256(export.read_bytes()).hexdigest())
    meta = dict(vocab_size=8192, build_command=['X5V6_D=640'],
                g3_runtime=dict(synthetic=False, trained_export=bound, rows_on_sd=True,
                                expert_slots=2, runtime_guard=True))
    assert bind_trained_export(meta, export, 'tok') == bound
    with pytest.raises(ValueError, match='tokenizer/checkpoint/architecture mismatch'):
        bind_trained_export(meta, export, 'different-8k-tokenizer')
    meta['g3_runtime']['runtime_guard'] = False
    with pytest.raises(ValueError, match='unsupported trained visitor geometry'):
        bind_trained_export(meta, export, 'tok')
    export.write_text(json.dumps({**payload, 'checkpoint_sha256': 'other'}))
    with pytest.raises(ValueError, match='trained base/export identity mismatch'):
        bind_trained_export(meta, export, 'tok')
