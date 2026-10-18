"""Two-rank CPU/Gloo contract tests for T64-CS DDP math, resume, and sampler sharding."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from experiments.t64_quality import train_t64cs as trainer
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.v2_training_adapter import V2TrainerSamplerAdapter


WORLD = 2
LOCAL_BATCH = 2
SEQ = 4
ACCUM = 2
STEPS = 20
LOSS_ATOL = 2e-5
PARAM_ATOL = 5e-5


def tiny_cfg():
    return T64CSConfig(
        vocab_size=32, d_model=16, n_heads=2, n_kv_heads=1, head_dim=8,
        max_seq_len=8, n_physical_layers=1, loops=1, shared_ffn_hidden=16,
        num_experts=2, expert_ffn_hidden=8, top_k=1,
        use_moe=False, use_engram=False,
    )


def _batch(step: int, micro: int):
    gen = torch.Generator(device="cpu").manual_seed(7001 + step * ACCUM + micro)
    x = torch.randint(0, 32, (WORLD * LOCAL_BATCH, SEQ), generator=gen)
    return x, x.roll(-1, dims=1)


def _optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.95), eps=1e-8,
                             weight_decay=0.01, fused=False)


def _single_run(initial_path: Path):
    torch.set_num_threads(1)
    model = T64CSHybrid(tiny_cfg())
    model.load_state_dict(torch.load(initial_path, map_location="cpu", weights_only=False))
    opt = _optimizer(model)
    losses = []
    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for micro in range(ACCUM):
            x, y = _batch(step, micro)
            logits, aux = model(x)
            nll = torch.nn.functional.cross_entropy(logits.float().reshape(-1, 32), y.reshape(-1))
            total_loss += nll.item() / ACCUM
            ((nll + 0.01 * aux) / ACCUM).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(total_loss)
    return losses, model.state_dict()


def _ddp_worker(rank, port, initial_path, start_step, end_step, resume_path, output_path, result_queue):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    try:
        model = T64CSHybrid(tiny_cfg())
        model.load_state_dict(torch.load(initial_path, map_location="cpu", weights_only=False))
        opt = _optimizer(model)
        if resume_path is not None:
            ck = torch.load(resume_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            opt.load_state_dict(ck["optimizer"])
            if ck["step"] != start_step:
                raise AssertionError("checkpoint step mismatch")
        ddp = DDP(model, device_ids=None, bucket_cap_mb=1.0, gradient_as_bucket_view=True)
        losses = []
        for step in range(start_step, end_step):
            opt.zero_grad(set_to_none=True)
            total_loss = 0.0
            for micro in range(ACCUM):
                x, y = _batch(step, micro)
                lo = rank * LOCAL_BATCH
                hi = lo + LOCAL_BATCH
                sync_context = ddp.no_sync() if micro < ACCUM - 1 else contextlib.nullcontext()
                with sync_context:
                    logits, aux = ddp(x[lo:hi])
                    nll = torch.nn.functional.cross_entropy(logits.float().reshape(-1, 32), y[lo:hi].reshape(-1))
                    total_loss += nll.item() / ACCUM
                    ((nll + 0.01 * aux) / ACCUM).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(total_loss)
        if output_path is not None and rank == 0:
            torch.save({"step": end_step, "model_state_dict": model.state_dict(),
                        "optimizer": opt.state_dict()}, output_path)
        result_queue.put((rank, losses))
    finally:
        dist.destroy_process_group()


class _TinyTokenizer:
    eos_token_id = 0

    def __len__(self):
        return 32


def _trainer_cli_worker(rank, port, argv):
    os.environ.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port),
                       "WORLD_SIZE": str(WORLD), "RANK": str(rank), "LOCAL_RANK": str(rank)})
    trainer._LightTokenizer = lambda _path: _TinyTokenizer()
    import sys
    sys.argv = ["train_t64cs.py", *argv]
    trainer.main()


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _run_ddp(initial_path, start, end, resume_path, output_path):
    ctx = mp.get_context("spawn")
    results = ctx.SimpleQueue()
    mp.spawn(_ddp_worker, args=(_free_port(), initial_path, start, end,
                                resume_path, output_path, results), nprocs=WORLD, join=True)
    return {rank: losses for rank, losses in (results.get(), results.get())}


def _mixture_batch(data_dir: Path, rank: int):
    sampler = trainer.MixtureSampler(data_dir, None, {"fineweb": 1.0}, 8, 0, 1996,
                                     vocab_size=65535)
    rng = np.random.default_rng(np.random.SeedSequence([23, rank, 4, 0]))
    sampler.set_state(rng.bit_generator.state)
    return sampler.batch(8, torch.device("cpu"), rank=rank, world_size=WORLD)[0]


def _v2_batch(root: Path, rank: int):
    sampler = V2TrainerSamplerAdapter(root, 8, {"general": 1.0}, 0, 4096, 1996)
    rng = np.random.default_rng(np.random.SeedSequence([23, rank, 4, 0]))
    sampler.set_state(rng.bit_generator.state)
    return sampler.batch(8, torch.device("cpu"), rank=rank, world_size=WORLD)[0]


class DDPTrainingParityTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix" and dist.is_available() and dist.is_gloo_available(),
                         "requires POSIX CPU PyTorch with Gloo")
    def test_tiny_t64cs_loss_and_checkpoint_resume_parity(self):
        torch.manual_seed(101)
        initial = T64CSHybrid(tiny_cfg()).state_dict()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            initial_path = root / "initial.pt"
            full_path = root / "ddp_full.pt"
            middle_path = root / "ddp_middle.pt"
            resumed_path = root / "ddp_resumed.pt"
            torch.save(initial, initial_path)

            full_losses = _run_ddp(initial_path, 0, STEPS, None, full_path)
            middle_losses = _run_ddp(initial_path, 0, STEPS // 2, None, middle_path)
            resumed_losses = _run_ddp(initial_path, STEPS // 2, STEPS, middle_path, resumed_path)
            single_losses, single_state = _single_run(initial_path)

            averaged_ddp_loss = [sum(full_losses[r][i] for r in range(WORLD)) / WORLD
                                 for i in range(STEPS)]
            np.testing.assert_allclose(averaged_ddp_loss, single_losses, atol=LOSS_ATOL, rtol=LOSS_ATOL)
            full_state = torch.load(full_path, map_location="cpu", weights_only=False)["model_state_dict"]
            resumed_state = torch.load(resumed_path, map_location="cpu", weights_only=False)["model_state_dict"]
            for name, expected in single_state.items():
                torch.testing.assert_close(full_state[name], expected, atol=PARAM_ATOL, rtol=PARAM_ATOL,
                                           msg=f"single/DDP parameter mismatch: {name}")
                torch.testing.assert_close(resumed_state[name], full_state[name], atol=0, rtol=0,
                                           msg=f"full/resumed DDP parameter mismatch: {name}")
            self.assertEqual(len(middle_losses[0]), STEPS // 2)
            self.assertEqual(len(resumed_losses[0]), STEPS // 2)

    @unittest.skipUnless(os.name == "posix" and dist.is_available() and dist.is_gloo_available(),
                         "requires POSIX CPU PyTorch with Gloo")
    def test_torchrun_entrypoint_writes_global_progress_on_rank_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            data = np.tile(np.arange(1, 32, dtype=np.uint16), 16)
            for train_name, val_name in trainer.SOURCES.values():
                data.tofile(data_dir / train_name)
                data.tofile(data_dir / val_name)
            save = root / "run"
            arch = {"d_model": 16, "n_heads": 2, "n_kv_heads": 1, "head_dim": 8,
                    "n_physical_layers": 1, "loops": 1, "shared_ffn_hidden": 16,
                    "num_experts": 2, "expert_ffn_hidden": 8, "top_k": 1,
                    "use_moe": False, "use_engram": False}
            argv = ["--data-dir", str(data_dir), "--save-dir", str(save), "--steps", "3",
                    "--batch-size", "1", "--seq-len", "8", "--grad-accum", "2",
                    "--global-batch-tokens", "32", "--mix", "fineweb=1.0", "--device", "cpu",
                    "--ddp-backend", "gloo", "--no-persona-eval", "--log-every", "1",
                    "--val-every", "2", "--val-seqs", "1", "--ckpt-every", "2",
                    "--warmup", "0", "--qat-start-frac", "1.0", "--arch", json.dumps(arch)]
            mp.spawn(_trainer_cli_worker, args=(_free_port(), argv), nprocs=WORLD, join=True)

            records = [json.loads(line) for line in (save / "progress.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in records], [1, 2, 3])
            self.assertEqual([row["tokens_seen"] for row in records], [32, 64, 96])
            self.assertTrue(all(row["loss_scope"] == "rank0_local_microbatch" for row in records))
            meta = json.loads((save / "run_meta.json").read_text())
            self.assertEqual(meta["distributed"]["world_size"], WORLD)
            self.assertEqual(meta["distributed"]["global_batch_tokens"], 32)
            ck = torch.load(save / "latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(ck["tokens_seen"], 96)
            self.assertEqual(ck["distributed"]["world_size"], WORLD)
            self.assertNotIn("sampler_state", ck)
            progress_before_resume = (save / "progress.jsonl").read_bytes()
            mp.spawn(_trainer_cli_worker, args=(_free_port(), argv), nprocs=WORLD, join=True)
            self.assertEqual((save / "progress.jsonl").read_bytes(), progress_before_resume)

    @unittest.skipUnless(os.name == "posix" and dist.is_available() and dist.is_gloo_available(),
                         "requires POSIX CPU PyTorch with Gloo")
    def test_rank_partition_is_repeatable_and_non_overlapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, (train_name, val_name) in trainer.SOURCES.items():
                start = 100 if name == "fineweb" else 3000 + 100 * len(name)
                data = np.arange(start, start + 2000, dtype=np.uint16)
                data.tofile(root / train_name)
                data.tofile(root / val_name)
            rank0 = _mixture_batch(root, 0)
            rank1 = _mixture_batch(root, 1)
            self.assertTrue(torch.equal(rank0, _mixture_batch(root, 0)))
            self.assertTrue(torch.all(rank0[:, 0] % 2 == 0))
            self.assertTrue(torch.all(rank1[:, 0] % 2 == 1))
            self.assertTrue(set(rank0[:, 0].tolist()).isdisjoint(rank1[:, 0].tolist()))

            v2_root = root / "v2"
            v2_root.mkdir()
            tokens = np.arange(100, 2100, dtype=np.uint16)
            np.ones(len(tokens), dtype=np.uint8).tofile(v2_root / "train_general.assistant_mask.bin")
            tokens.tofile(v2_root / "train_general.bin")
            (v2_root / "train_general.doc_spans.jsonl").write_text(
                '{"sha256":"' + "1" * 64 + '","start":0,"end":2000,"assistant_target_tokens":2000}\n')
            v2_rank0 = _v2_batch(v2_root, 0)
            v2_rank1 = _v2_batch(v2_root, 1)
            self.assertTrue(torch.equal(v2_rank0, _v2_batch(v2_root, 0)))
            self.assertTrue(torch.all(v2_rank0[:, 0] % 2 == 0))
            self.assertTrue(torch.all(v2_rank1[:, 0] % 2 == 1))
            self.assertTrue(set(v2_rank0[:, 0].tolist()).isdisjoint(v2_rank1[:, 0].tolist()))


if __name__ == "__main__":
    unittest.main()
