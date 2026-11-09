import json
import sys
from pathlib import Path

import pytest

from experiments.g2b_sft_design.g2b_window_replay_binding import FILES, create, verify
from experiments.t64_quality import train_t64cs as trainer


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / 'record'; root.mkdir()
    for name in FILES:
        (root / name).write_bytes(b'placeholder')
    (root / 'record_meta.json').write_text(json.dumps({'B': 16, 'S': 256, 'grad_accum': 32}))
    tokenizer = Path(__file__).resolve().parents[1] / 'g2b_tokenizer/p1_v1/tokenizer.json'
    arch = tmp_path / 'architecture.json'; arch.write_text('{}')
    digest = create(root, tokenizer, arch)
    return root, tokenizer, arch, digest


def test_verify_rejects_missing_wrong_and_changed_files(inputs):
    root, tokenizer, arch, digest = inputs
    args = dict(batch_size=16, seq_len=256, grad_accum=32)
    with pytest.raises(ValueError, match='required'):
        verify(root, None, tokenizer, arch, **args)
    with pytest.raises(ValueError, match='manifest SHA256 mismatch'):
        verify(root, '0' * 64, tokenizer, arch, **args)
    assert verify(root, digest, tokenizer, arch, **args)['role'] == 'UNCLEAN-diagnostic'
    (root / 'val.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='file hash mismatch'):
        verify(root, digest, tokenizer, arch, **args)


class PassedBinding(Exception):
    pass


def test_trainer_binding_gate(inputs, tmp_path, monkeypatch):
    root, tokenizer, arch, digest = inputs
    def after_gate(*args):
        raise PassedBinding
    monkeypatch.setattr(trainer, 'resolve_arch_overrides', after_gate)
    base = ['train', '--data-dir', str(root), '--save-dir', str(tmp_path / 'save'), '--device', 'cpu',
            '--tokenizer', str(tokenizer), '--arch-file', str(arch), '--window-replay', str(root),
            '--no-persona-eval', '--batch-size', '16', '--seq-len', '256', '--grad-accum', '32']
    monkeypatch.setattr(sys, 'argv', base)
    with pytest.raises(RuntimeError, match='missing stable-chat admission binding'):
        trainer.main()
    monkeypatch.setattr(sys, 'argv', base + ['--g2b-window-replay-sha', '0' * 64])
    with pytest.raises(ValueError, match='manifest SHA256 mismatch'):
        trainer.main()
    monkeypatch.setattr(sys, 'argv', base + ['--g2b-window-replay-sha', digest, '--kd-cache', str(tmp_path / 'cache.json'),
        '--kd-semantics', 'per-position', '--compile', 'model', '--defer-telemetry', '--fused-ce', 'chunked',
        '--pinned-prefetch', '--moe-fast', 'compact', '--engram-vector-hash', '--device-telemetry', '--defer-stats',
        '--moe-telemetry-log-only', '--s2-no-sync', '--moe-dispatch', 'static'])
    with pytest.raises(PassedBinding):
        trainer.main()
    monkeypatch.setattr(sys, 'argv', base + ['--g2b-window-replay-sha', digest, '--g2b-branch-bundle', str(arch)])
    with pytest.raises(SystemExit):
        trainer.main()


def test_binding_refuses_explicit_fixture_options(inputs, tmp_path, monkeypatch):
    root, tokenizer, arch, digest = inputs
    monkeypatch.setattr(sys, 'argv', ['train', '--data-dir', str(root), '--save-dir', str(tmp_path / 'save'),
        '--device', 'cpu', '--tokenizer', str(tokenizer), '--arch-file', str(arch), '--window-replay', str(root),
        '--g2b-window-replay-sha', digest, '--g2b-cpu-fixture-branch-step', '1'])
    with pytest.raises(SystemExit):
        trainer.main()


def test_chunked_ce_and_per_position_kd_cpu():
    import torch
    from experiments.t64_quality.kernel_optimizations import build_loss_fn
    from experiments.t64_quality.kd_loss_v1 import kd_mixed_loss
    logits = torch.randn(2, 3, 11, requires_grad=True)
    labels = torch.tensor([[1, 2, 3], [4, 5, -100]])
    ids = torch.tensor([[[0, 1]] * 3] * 2)
    q = torch.full((2, 3, 2), 0.3)
    tail = torch.full((2, 3), 0.4)
    valid = torch.tensor([[True, False, True], [True, True, False]])
    ce = build_loss_fn(['fused_ce_chunked'])(logits, labels)
    mixed, _, _ = kd_mixed_loss(logits, labels, ids, q, tail, valid, 0.0)
    torch.testing.assert_close(mixed, ce)
    mixed, _, _ = kd_mixed_loss(logits, labels, ids, q, tail, valid, 0.5)
    (mixed + ce * 0).backward()
    assert torch.isfinite(logits.grad).all()
