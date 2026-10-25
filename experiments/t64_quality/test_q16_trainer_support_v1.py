"""CPU coverage for Q16 tied-head geometry, raw token exports and byte batching."""

import json
import contextlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from experiments.t64_quality.q16_batch_plan_v1 import main as batch_plan_main, plan
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality import train_t64cs as trainer


SMALL = dict(vocab_size=64, d_model=32, n_heads=2, n_kv_heads=1, head_dim=16,
             max_seq_len=16, shared_ffn_hidden=32, n_physical_layers=1, loops=1,
             use_moe=False, use_engram=False)
TRAIN_ARCH = dict(d_model=16, n_heads=2, n_kv_heads=1, head_dim=8,
                  n_physical_layers=1, loops=1, shared_ffn_hidden=16,
                  num_experts=2, expert_ffn_hidden=8, top_k=1,
                  use_moe=False, use_engram=False)
SCRATCH_DIR = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/q16_trainer")


def _tensor_bytes(model):
    return b"".join(t.detach().cpu().contiguous().numpy().tobytes()
                    for t in model.state_dict().values())


def _write_export(root: Path):
    data_dir = root / "data"
    data_dir.mkdir()
    tok_dir = data_dir / "tokenizer"
    tok_dir.mkdir()
    vocab = {"<|endoftext|>": 0, "w1": 1}
    vocab.update({f"w{i}": i for i in range(2, 16384)})
    Tokenizer(WordLevel(vocab, unk_token="w1")).save(str(tok_dir / "tokenizer.json"))
    train = np.tile(np.arange(1, 32, dtype=np.uint16), 4)
    train[:1] = 0
    train[:32].tofile(data_dir / "train_0000.bin")
    train[32:].tofile(data_dir / "train_0001.bin")
    val = np.tile(np.arange(1, 32, dtype=np.uint16), 4)
    val.tofile(data_dir / "val.bin")
    (data_dir / "export_manifest.json").write_text(json.dumps({
        "tokenizer": {"vocab_size": 16384, "dtype": "uint16"},
        "training_sharding": {"tokens_per_shard": 25_000_000},
    }), encoding="utf-8")
    return data_dir


def _train_export(root: Path, *, extra_args=(), arch=TRAIN_ARCH, steps=3):
    data_dir = _write_export(root)
    save = root / "run"
    argv = ["train_t64cs.py", "--data-dir", str(data_dir), "--save-dir", str(save),
            "--batch-size", "1", "--seq-len", "8", "--mix", "fineweb=1.0",
            "--device", "cpu", "--no-persona-eval", "--log-every", "1", "--val-every", "100",
            "--val-seqs", "1", "--ckpt-every", "100", "--ckpt-at-tokens", "16,20",
            "--warmup", "0", "--qat-start-frac", "1.0", "--seed", "7",
            "--arch", json.dumps(arch), "--steps", str(steps), *extra_args]
    previous = sys.argv
    sys.argv = argv
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        trainer.main()
    finally:
        torch.set_num_threads(old_threads)
        sys.argv = previous
    return save


def test_head_tied_input_geometry_qat_and_gradients():
    cfg = T64CSConfig(**dict(SMALL, head_rank=8, head_tied_input=True))
    model = T64CSHybrid(cfg)
    assert model.embedding is None
    assert model.head_a.numel() + model.head_b.numel() == 8 * (32 + 64)
    ids = torch.tensor([[3, 7, 11]])
    for qat in (False, True):
        x, emb_w, weights = model._input_embedding(ids, qat)
        ha, hb = weights
        expected = torch.nn.functional.embedding(ids, hb.t()) @ ha.t()
        assert emb_w is None
        assert torch.equal(x, expected)
        model.zero_grad(set_to_none=True)
        x.float().square().mean().backward()
        assert model.head_a.grad is not None and model.head_a.grad.abs().sum() > 0
        assert model.head_b.grad is not None and model.head_b.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    model.enable_qat(True)
    model._input_embedding = lambda input_ids, qat: (
        torch.randn(*input_ids.shape, model.cfg.d_model), None, None)
    model(ids)[0].float().square().mean().backward()
    assert model.head_a.grad is not None and model.head_a.grad.abs().sum() > 0
    assert model.head_b.grad is not None and model.head_b.grad.abs().sum() > 0


def test_head_tied_input_real_width_parameter_counts():
    trunk = dict(vocab_size=16384, d_model=512, n_heads=8, n_kv_heads=2, head_dim=64,
                 max_seq_len=256, n_physical_layers=5, shared_ffn_hidden=1536,
                 loops=1, use_moe=False, use_engram=False)
    tied = T64CSHybrid(T64CSConfig(**dict(trunk, head_rank=128, head_tied_input=True)))
    separate = T64CSHybrid(T64CSConfig(**dict(trunk, head_rank=128)))
    dense = T64CSHybrid(T64CSConfig(**trunk))
    assert tied.embedding is None
    assert tied.head_a.numel() + tied.head_b.numel() == 2_162_688
    assert separate.embedding.weight.numel() + separate.head_a.numel() + separate.head_b.numel() == 10_551_296
    assert dense.embedding.weight.numel() == 8_388_608


def test_head_tied_input_default_off_is_byte_identical():
    torch.manual_seed(31)
    implicit = T64CSHybrid(T64CSConfig(**SMALL)).eval()
    torch.manual_seed(31)
    explicit = T64CSHybrid(T64CSConfig(**dict(SMALL, head_tied_input=False))).eval()
    assert _tensor_bytes(implicit) == _tensor_bytes(explicit)
    ids = torch.randint(0, SMALL["vocab_size"], (2, 7))
    with torch.no_grad():
        assert torch.equal(implicit(ids)[0], explicit(ids)[0])
        implicit.enable_qat(True)
        explicit.enable_qat(True)
        assert torch.equal(implicit(ids)[0], explicit(ids)[0])


def test_token_checkpoints_and_16k_sharded_raw_export_train_three_steps():
    with tempfile.TemporaryDirectory(dir=SCRATCH_DIR) as directory:
        save = _train_export(Path(directory))
        rows = [json.loads(line) for line in (save / "progress.jsonl").read_text().splitlines()]
        assert [row["tokens_seen"] for row in rows] == [8, 16, 24]
        for threshold, realized in ((16, 16), (20, 24)):
            checkpoint = torch.load(save / f"ckpt_tok_{threshold}.pt", map_location="cpu", weights_only=False)
            assert checkpoint["tokens_seen"] == realized
        source = trainer.MixtureSampler(save.parent / "data", None,
                                        {"fineweb": 1.0, "tinystories": 0.0, "instruct": 0.0},
                                        8, 0, 3, vocab_size=16384)
        assert len(source.train["fineweb"]) == 124
        assert np.array_equal(source.train["fineweb"][28:36],
                              np.concatenate((np.arange(29, 32, dtype=np.uint16),
                                              np.arange(1, 6, dtype=np.uint16))))
        batch = source.batch(1, torch.device("cpu"))[0]
        assert int(batch.max()) < 16384


def test_moe_telemetry_log_only_arg_and_run_meta():
    with tempfile.TemporaryDirectory(dir=SCRATCH_DIR) as directory:
        arch = dict(TRAIN_ARCH, use_moe=True, moe_telemetry=True)
        save = _train_export(Path(directory), arch=arch, steps=1,
                             extra_args=("--moe-telemetry-log-only",))
        meta = json.loads((save / "run_meta.json").read_text(encoding="utf-8"))
        assert meta["args"]["moe_telemetry_log_only"] == "True"
        assert "moe_telemetry_log_only" in meta["active_opt_flags"]


def test_s2_no_sync_arg_and_run_meta():
    with tempfile.TemporaryDirectory(dir=SCRATCH_DIR) as directory:
        arch = dict(TRAIN_ARCH, use_moe=True, moe_telemetry=True)
        save = _train_export(Path(directory), arch=arch, steps=1,
                             extra_args=("--s2-no-sync",))
        meta = json.loads((save / "run_meta.json").read_text(encoding="utf-8"))
        assert meta["args"]["s2_no_sync"] == "True"
        assert "s2_no_sync" in meta["active_opt_flags"]


def test_export_manifest_vocab_dtype_checks():
    with tempfile.TemporaryDirectory(dir=SCRATCH_DIR) as directory:
        data_dir = _write_export(Path(directory))
        (data_dir / "export_manifest.json").write_text(json.dumps({
            "tokenizer": {"vocab_size": 8192, "dtype": "uint16"},
        }), encoding="utf-8")
        try:
            trainer.MixtureSampler(data_dir, None, {"fineweb": 1.0}, 8, 0, 1, vocab_size=16384)
        except ValueError as exc:
            assert "vocabulary" in str(exc)
        else:
            raise AssertionError("mismatched export vocabulary should fail")
        (data_dir / "export_manifest.json").write_text(json.dumps({
            "tokenizer": {"vocab_size": 16384, "dtype": "int32"},
        }), encoding="utf-8")
        try:
            trainer.MixtureSampler(data_dir, None, {"fineweb": 1.0}, 8, 0, 1, vocab_size=16384)
        except ValueError as exc:
            assert "uint16" in str(exc)
        else:
            raise AssertionError("non-uint16 export should fail")


def test_q16_batch_plan_uses_nearest_integer_batch():
    assert plan(131_072, 4.0, 256) == {
        "batch_size": 128,
        "tokens_per_update": 32_768,
        "realized_bytes_per_update": 131_072.0,
    }
    result = plan(100, 3.0, 8)
    assert result["batch_size"] == 4
    assert result["realized_bytes_per_update"] == 96.0
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        assert batch_plan_main(["4.0", "8.0"]) == 0
    arms = json.loads(output.getvalue())
    assert set(arms) == {"A2", "A3", "A9", "A0'"}
    assert arms["A2"] == arms["A3"] == arms["A9"]
