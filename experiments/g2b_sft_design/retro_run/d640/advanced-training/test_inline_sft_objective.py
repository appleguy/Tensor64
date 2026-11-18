"""Exercise the real inline SFT objective; no D640 checkpoint or GPU is loaded."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from experiments.g2b_sft_design import sft_open
from experiments.t64_quality import t64cs_hybrid as hybrid


@pytest.mark.parametrize("with_cache,weight", [(False, 0.0), (True, 0.0), (True, 0.5)])
@pytest.mark.parametrize("micro", [1, 2])
def test_inline_objective_gradient(tmp_path, monkeypatch, with_cache, weight, micro):
    initial = torch.arange(64, dtype=torch.float32).reshape(8, 8) / 100
    captured = []

    class LogitTable(torch.nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.table = torch.nn.Parameter(initial.clone())
            self.blocks = []
            self.qat_enabled = False

        def set_qat_scale(self, scale):
            self.qat_scale = scale

        def enable_qat(self, enabled):
            self.qat_enabled = enabled

        def forward(self, x, left_ctx=None):
            return self.table[x], self.table.sum() * 0

    ignore = sft_open.IGNORE
    windows = [
        dict(id="a", group="a", x=[0, 1, 2, 3],
             y=[1, 2, ignore, ignore], labels=2, tokens=4),
        dict(id="b", group="b", x=[4, 5, 6, 7],
             y=[2, 3, 4, ignore], labels=3, tokens=4),
    ]
    kd = {
        "a": [
            [0, [3, 4], [0.75, 0.25]],
            # An invalid token ID proves masked KD rows never reach gather.
            [2, [9999], [1.0]],
        ]
    }
    monkeypatch.setattr(hybrid, "T64CSHybrid", LogitTable)
    monkeypatch.setattr(sft_open, "load_tokenizer",
                        lambda _: SimpleNamespace(get_vocab_size=lambda: 8))
    monkeypatch.setattr(sft_open, "load_windows", lambda *args: list(windows))
    monkeypatch.setattr(sft_open, "load_kd", lambda _: kd)

    def capture_preclip(parameters, max_norm, *args, **kwargs):
        params = list(parameters)
        assert len(params) == 1
        grad = params[0].grad.detach().clone()
        captured.append(grad)
        return torch.linalg.vector_norm(grad)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", capture_preclip)
    argv = [
        "sft_open.py", "--base", "unused", "--base-sha", "0" * 64,
        "--tokenizer", "unused", "--records", "unused",
        "--out", str(tmp_path / "out"), "--smoke", "--device", "cpu",
        "--threads", "1", "--seq-len", "4", "--epochs", "1",
        "--batch", "2", "--micro", str(micro), "--holdout-frac", "0",
        "--lr", "0", "--weight-decay", "0", "--aux-coef", "0",
        "--warmup", "1",
    ]
    if with_cache:
        argv += ["--kd-cache", "unused", "--kd-weight", str(weight)]
    monkeypatch.setattr(sys, "argv", argv)
    sft_open.main()

    # Independent analytical oracle: softmax minus target, with one global
    # labelled-token denominator despite unequal microbatch label counts.
    expected = torch.zeros_like(initial)
    ce_weight = 1 - weight if with_cache else 1
    n_labels = sum(w["labels"] for w in windows)
    ce_sum = 0.0
    for window in windows:
        for token, target in zip(window["x"], window["y"]):
            if target == ignore:
                continue
            probs = initial[token].softmax(-1)
            residual = probs.clone()
            residual[target] -= 1
            expected[token] += ce_weight * residual / n_labels
            ce_sum -= initial[token].log_softmax(-1)[target].item()

    teacher = torch.zeros(8)
    teacher[3], teacher[4] = 0.75, 0.25
    kd_ce = -(teacher * initial[0].log_softmax(-1)).sum().item()
    if with_cache:
        expected[0] += weight * (initial[0].softmax(-1) - teacher)

    assert len(captured) == 1
    torch.testing.assert_close(captured[0], expected, atol=2e-7, rtol=1e-6)
    records = [json.loads(line) for line in
               (tmp_path / "out" / "sft_log.jsonl").read_text().splitlines()]
    step = next(row for row in records if "step" in row)
    assert step["train_ce"] == pytest.approx(ce_sum / n_labels, abs=2e-7)
    assert step["kd_pos"] == (1 if with_cache else 0)
    if with_cache:
        assert step["kd_ce"] == pytest.approx(kd_ce, abs=2e-7)
    else:
        assert step["kd_ce"] is None
