#!/usr/bin/env python3
"""Extended training study for the T64-CS Hybrid with retro persona injection.

Mixture sampling over token memmaps (FineWeb-Edu, TinyStories, Alpaca
instruct) plus the synthesized 1990s assistant persona corpus, bf16 autocast,
INT4 tile QAT for the final fraction of steps, and mandatory persistence:

  <save-dir>/latest.pt              resumable (model + optimizer + rng), atomic
  <save-dir>/ckpt_step_<N>.pt       model-only periodic checkpoints
  <save-dir>/persona_eval_step_<N>.json  15-prompt persona benchmark (protocol v2)
  <save-dir>/progress.jsonl         train/val log
  <save-dir>/progress.json          latest snapshot for status polling
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.t64_quality.eval_persona_quality import (
    load_eval_set,
    load_synth_pool,
    load_tokenizer,
    run_persona_eval,
    seen_item_ids,
)
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid, bf16_autocast, footprint_report
from experiments.t64_quality.v2_training_adapter import (V2TrainerSamplerAdapter, verify_compiled_v2,
                                                         verify_superset_root, sha256, resolve_extra_roots)
from experiments.t64_quality.lr_schedule import lr_at
from experiments.t64_quality.training_mix import apply_fact_exposure_multiplier
from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import FIXTURE_SHA as LOCKED_EVAL_FIXTURE_SHA256

SOURCES = {
    "fineweb": ("train_fineweb.bin", "val_fineweb.bin"),
    "tinystories": ("train_tinystories.bin", "val_tinystories.bin"),
    "instruct": ("train_instruct.bin", "val_instruct.bin"),
}


class ShardedMemmapTokens:
    """Read contiguous token windows across a set of raw uint16 shard files."""

    def __init__(self, paths: List[Path]):
        if not paths:
            raise ValueError("token shard list is empty")
        self.shards = [np.memmap(path, dtype=np.uint16, mode="r") for path in paths]
        self.ends = np.cumsum([len(shard) for shard in self.shards], dtype=np.int64)
        self.length = int(self.ends[-1])

    def __len__(self):
        return self.length

    def __getitem__(self, key):
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("sharded token memmaps support contiguous slices only")
        start = 0 if key.start is None else int(key.start)
        stop = self.length if key.stop is None else int(key.stop)
        if start < 0:
            start += self.length
        if stop < 0:
            stop += self.length
        if not 0 <= start <= stop <= self.length:
            raise IndexError("token slice is outside the sharded dataset")
        if start == stop:
            return np.empty(0, dtype=np.uint16)
        first = int(np.searchsorted(self.ends, start, side="right"))
        last = int(np.searchsorted(self.ends, stop - 1, side="right"))
        pieces = []
        offset = start
        for index in range(first, last + 1):
            shard_start = int(self.ends[index - 1]) if index else 0
            shard_stop = int(self.ends[index])
            take_stop = min(stop, shard_stop)
            pieces.append(np.asarray(self.shards[index][offset - shard_start:take_stop - shard_start]))
            offset = take_stop
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)
LEFT = 2  # engram n-gram history
DDP_SAMPLER_SCHEMA = "rank-residue-step-seeded-v1"
_COMPILE_BACKEND_SECONDS = 0.0


def resolve_arch_overrides(arch_json: Optional[str], arch_file: Optional[Path],
                           vocab_size: int, max_seq_len: int) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Load architecture JSON and remove only the two values injected by the trainer.

    Full design files may carry vocab_size/max_seq_len for review and hashing. They are
    assertions, not override values: a mismatch fails closed before model construction.
    The normalized runtime JSON and both hashes are returned for the run receipt.
    """
    if arch_file is not None:
        raw = arch_file.read_bytes()
        source_kind = "file"
        source_path = str(arch_file)
    else:
        raw = (arch_json if arch_json is not None else "{}").encode("utf-8")
        source_kind = "inline"
        source_path = None
    try:
        overrides = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"architecture {source_kind} must contain valid UTF-8 JSON") from exc
    if not isinstance(overrides, dict) or any(not isinstance(key, str) for key in overrides):
        raise ValueError("architecture JSON must be an object with string keys")

    asserted = {"vocab_size": int(vocab_size), "max_seq_len": int(max_seq_len)}
    for key, expected in asserted.items():
        if key in overrides:
            observed = overrides.pop(key)
            if observed != expected or isinstance(observed, bool):
                raise ValueError(f"architecture {key}={observed!r} does not match trainer-injected value {expected}")
    normalized = json.dumps(overrides, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    provenance = {
        "source_kind": source_kind,
        "source_path": source_path,
        "design_sha256": hashlib.sha256(raw).hexdigest(),
        "runtime_override_json": normalized,
        "runtime_override_sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        "trainer_injected": asserted,
    }
    return overrides, provenance


def kd_lambda_at(step: int, total_steps: int, peak: float, schedule: str) -> float:
    """Return the KD weight for a zero-based global optimizer step."""
    if not math.isfinite(peak) or not 0.0 <= peak <= 1.0:
        raise ValueError("KD lambda peak must be finite and in [0, 1]")
    if total_steps <= 0 or not 0 <= step < total_steps:
        raise ValueError("KD schedule step must be within a positive total step count")
    if schedule == "constant":
        return float(peak)
    if schedule != "ramp-10-90-v1":
        raise ValueError(f"unknown KD lambda schedule {schedule!r}")
    if total_steps < 2:
        raise ValueError("ramp-10-90-v1 requires at least two optimizer steps")
    progress = step / (total_steps - 1)
    if progress <= 0.10:
        scale = progress / 0.10
    elif progress <= 0.90:
        scale = 1.0
    else:
        scale = (1.0 - progress) / 0.10
    return float(peak * min(1.0, max(0.0, scale)))


def kd_lambda_contract(args) -> Dict[str, Any]:
    return {
        "schedule": args.kd_lambda_schedule,
        "peak": float(args.kd_lambda),
        "total_steps": int(args.steps),
        "rise_end_fraction": 0.10 if args.kd_lambda_schedule == "ramp-10-90-v1" else None,
        "decay_start_fraction": 0.90 if args.kd_lambda_schedule == "ramp-10-90-v1" else None,
        "step_index": "zero-based-global-optimizer-step-over-total-minus-one",
    }


def _timed_inductor_backend(graph_module, example_inputs):
    """Measure lazy Inductor backend compilation without changing the graph."""
    global _COMPILE_BACKEND_SECONDS
    started = time.perf_counter()
    compiled = torch._inductor.compile(graph_module, example_inputs)
    _COMPILE_BACKEND_SECONDS += time.perf_counter() - started
    return compiled


def init_distributed(args):
    """Initialize the torchrun process group only when WORLD_SIZE > 1."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size < 1 or not 0 <= rank < world_size:
        raise RuntimeError("invalid torchrun rank/world-size environment")
    requested = torch.device(args.device)
    if world_size == 1:
        return {
            "enabled": False, "rank": 0, "local_rank": 0, "world_size": 1,
            "backend": None, "device": requested,
        }
    if not torch.distributed.is_available():
        raise RuntimeError("torch.distributed is unavailable in this PyTorch build")

    device = requested
    if requested.type == "cuda":
        if local_rank >= torch.cuda.device_count():
            raise RuntimeError(f"LOCAL_RANK={local_rank} has no visible CUDA device")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)

    backend = args.ddp_backend
    if backend == "auto":
        if os.name == "nt":
            backend = "gloo"
        elif device.type == "cuda" and torch.distributed.is_nccl_available():
            backend = "nccl"
        else:
            backend = "gloo"
    if os.name == "nt" and backend != "gloo":
        raise RuntimeError("native Windows PyTorch DDP requires --ddp-backend gloo (NCCL is unavailable)")
    if backend == "nccl" and not torch.distributed.is_nccl_available():
        raise RuntimeError("NCCL was requested but is unavailable in this PyTorch build")
    if backend == "gloo" and not torch.distributed.is_gloo_available():
        raise RuntimeError("Gloo was requested but is unavailable in this PyTorch build")
    if args.ddp_grad_compression == "bf16" and backend != "nccl":
        raise RuntimeError("PyTorch 2.9 documents bf16_compress_hook as experimental and NCCL-dependent; "
                           "use it only with NCCL after validating numerical parity")
    torch.distributed.init_process_group(backend=backend, init_method="env://")
    return {
        "enabled": True, "rank": rank, "local_rank": local_rank,
        "world_size": world_size, "backend": backend, "device": device,
    }


def ddp_checkpoint_contract(args, world_size: int, mix: Dict[str, float],
                            tokenizer_path: Path, arch_config: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "world_size": world_size,
        "global_batch_tokens": args.global_batch_tokens,
        "local_batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "grad_accum": args.grad_accum,
        "seed": args.seed,
        "sampler_schema": DDP_SAMPLER_SCHEMA,
        "grad_compression": args.ddp_grad_compression,
        "steps": args.steps,
        "warmup": args.warmup,
        "lr": args.lr,
        "min_lr_frac": args.min_lr_frac,
        "lr_schedule": args.lr_schedule,
        "wsd_cooldown_frac": args.wsd_cooldown_frac,
        "qat_start_frac": args.qat_start_frac,
        "qat_bits": args.qat_bits,
        "weight_decay": args.weight_decay,
        "engram_lr_mult": args.engram_lr_mult,
        "aux_coef": args.aux_coef,
        "mix": mix,
        "data_dir": str(args.data_dir),
        "v2_corpus_root": str(args.v2_corpus_root) if args.v2_corpus_root is not None else None,
        "extra_corpus_roots": [str(p) for p in (args.extra_corpus_root or [])],
        "tokenizer": str(tokenizer_path),
        "policy_exclusion_sha256": args.policy_exclusion_sha256,
        "arch_config": arch_config,
    }


def g2b_fixture_update_contract(args, arch_config: Dict[str, Any], active_opt_flags) -> Dict[str, Any]:
    """Settings that determine continuation updates in the synthetic fixture.

    Data, tokenization, phase and replay state are bound by the sampler; the
    hold and unique-label thresholds are bound separately by Boundaries. Do not
    bind paths or pause/log options, which may legitimately change on resume.
    """
    keys = ("steps", "batch_size", "seq_len", "grad_accum", "seed", "lr", "min_lr_frac",
            "lr_schedule", "wsd_cooldown_frac", "warmup", "weight_decay", "engram_lr_mult",
            "aux_coef", "optimizer", "muon_lr_mult", "qat_bits", "qat_scale", "compile",
            "compile_mode", "compile_fullgraph", "compile_dynamic", "moe_dispatch", "jit_eltwise")
    result = {"version": 2, **{key: getattr(args, key) for key in keys},
              "arch_config": arch_config, "active_opt_flags": sorted(active_opt_flags)}
    if args.g2b_cpu_fixture_dev_catalog_sha is not None:
        result["dev_catalog_sha256"] = args.g2b_cpu_fixture_dev_catalog_sha
    if getattr(args, "g2b_cpu_fixture_admitted_receipt_sha", None) is not None:
        result["admitted_receipt_sha256"] = args.g2b_cpu_fixture_admitted_receipt_sha
    if getattr(args, "g2b_cpu_fixture_p2_original_dev", False):
        result["p2_original_dev"] = True
    if getattr(args, "g2b_cpu_fixture_p2_store_sha", None) is not None:
        result["p2_store_sha256"] = args.g2b_cpu_fixture_p2_store_sha
        result["p2_receipt_sha256"] = args.g2b_cpu_fixture_p2_receipt_sha
    return result


def validate_g2b_production_schedule(args, ap, seeds=(1996, 1997), schedule=None, scaled_plan=None):
    sft = args.g2b_sft_from is not None
    main_updates = 22900 if schedule is None else schedule["updates"]
    batch = 32 if schedule is None else schedule.get("micro_batch", schedule.get("batch_size", 32))
    accum = 16 if schedule is None else schedule.get("grad_accum", 16)
    if ((batch, accum) not in {(32, 16), (16, 32)} or
            (schedule is not None and schedule.get("batch_size", batch) != batch)):
        ap.error("G2-B production requires 512 windows/update with approved micro-batch geometry")
    if (args.seed not in seeds or args.steps != ((scaled_plan["updates"] if scaled_plan is not None else 1280) if sft else main_updates) or args.batch_size != batch
            or args.seq_len != 256 or args.grad_accum != accum or args.warmup != ((scaled_plan["warmup"] if scaled_plan is not None else 128) if sft else 100)
            or args.lr != (0.0001 if sft else 0.002) or args.lr_schedule != "wsd" or args.wsd_cooldown_frac != (0.10 if sft else 0.15)
            or args.min_lr_frac != 0.1 or args.qat_bits != 4 or args.qat_scale != "q15"
            or args.optimizer != "adamw" or args.weight_decay != 0.1
            or args.engram_lr_mult != 5.0 or args.aux_coef != 0.01):
        ap.error("G2-B production arguments differ from frozen PREREG schedule")

def g2b_sft_lr_at(step, total, warmup, peak, floor, cooldown_frac):
    """WSD with the last SFT update exactly at the frozen floor."""
    cooldown = max(1, math.ceil(total * cooldown_frac))
    start = max(warmup, total - cooldown)
    if step < start:
        return lr_at(step, total, warmup, peak, floor, "wsd", cooldown_frac)
    if total - start <= 1:
        return floor
    progress = min(1.0, max(0.0, (step - start) / (total - start - 1)))
    return peak + (floor - peak) * progress


def validate_g2b_production_arch(overrides, vocab_size):
    expected = {"d_model": 512, "n_heads": 8, "n_kv_heads": 2, "n_groups": 5,
                "loops_per_group": [2, 2, 2, 2, 2], "num_experts": 10, "top_k": 1,
                "head_rank": 128, "head_tied_input": False, "use_moe": True}
    if (vocab_size != 16384 or any(overrides.get(k) != v for k, v in expected.items())
            or not isinstance(overrides.get("engram_v2"), dict)):
        raise ValueError("G2-B architecture differs from frozen PREREG geometry")


def seed_ddp_step(args, sampler, rank: int, step: int, micro: int, device: torch.device) -> None:
    """Make each rank/microbatch reproducible and reconstructible from step alone."""
    seed = (args.seed + rank * 1_000_003 + step * 97 + micro) % (2**63 - 1)
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    sampler_seed = args.seed % (2**32)
    sampler_rng = np.random.default_rng(np.random.SeedSequence([sampler_seed, rank, step, micro]))
    sampler.set_state(sampler_rng.bit_generator.state)


class _LightTokenizer:
    """tokenizers-only stand-in (len, eos id) for runs without persona eval / transformers."""

    def __init__(self, path: Path):
        from tokenizers import Tokenizer
        f = path / "tokenizer.json" if path.is_dir() else path
        self._t = Tokenizer.from_file(str(f))
        names = ("bos", "eos", "eot", "pad", "system", "user", "assistant", "think_start", "think_end")
        ids = [self._t.token_to_id(f"<|t64_{name}|>") for name in names]
        if any(i is not None for i in ids):
            if ids != list(range(9)):
                raise RuntimeError("invalid G2-B control ABI")
            self.eos_token_id = 1
            self._t.encode_special_tokens = True
        else:
            self.eos_token_id = self._t.token_to_id("<|endoftext|>")
            if self.eos_token_id is None:
                raise RuntimeError("tokenizer lacks <|endoftext|>")

    def __len__(self) -> int:
        return self._t.get_vocab_size(with_added_tokens=True)


def normalize_tokenizer_dir(path: Path) -> Path:
    """Accept either a tokenizer directory or its tokenizer.json file path."""
    path = Path(path)
    if path.name == "tokenizer.json" and path.is_file():
        return path.parent
    return path


def build_persona_bin(out_path: Path, tokenizer: Any, pairs: int = 10000) -> int:
    """Tokenize the synthesized persona corpus into a uint16 memmap (EOS-separated)."""
    spec_path = REPO_ROOT / "training_material/synthesize_retro_persona.py"
    import importlib.util

    spec = importlib.util.spec_from_file_location("synthesize_retro_persona", spec_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    eos = tokenizer.eos_token_id
    ids: List[int] = []
    for _, q, a in mod.sample_retro_pairs(pairs):
        ids.extend(tokenizer(f"User: {q}\nAssistant: {a}\n", add_special_tokens=False)["input_ids"])
        ids.append(eos)
    arr = np.asarray(ids, dtype=np.uint16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(out_path)
    return int(arr.size)


class MixtureSampler:
    def __init__(self, data_dir: Path, persona_bin: Optional[Path], mix: Dict[str, float], seq_len: int, eos_id: int, seed: int, vocab_size: Optional[int] = None, data_format: str = "raw"):
        self.seq_len = seq_len
        self.data_format = data_format
        if vocab_size is not None and not 1 <= vocab_size <= 65536:
            raise ValueError("invalid tokenizer vocabulary bound")
        self.vocab_size = vocab_size
        self.rng = np.random.default_rng(seed)
        self.train: Dict[str, Any] = {}
        self.val: Dict[str, Any] = {}

        def _open(p: Path):
            if self.data_format == "zstd-blocks":
                from experiments.cloud_probe.zstd_blocks import open_dataset
                t64z_p = p.with_suffix(".t64z")
                target = t64z_p if t64z_p.exists() else p
                return open_dataset(target, data_format="zstd-blocks")
            else:
                return np.memmap(p, dtype=np.uint16, mode="r")

        export_shards = (sorted((path for path in data_dir.glob("train_*.bin")
                                 if re.fullmatch(r"train_\d+\.bin", path.name)),
                                key=lambda path: int(path.stem.removeprefix("train_")))
                         if data_format == "raw" else [])
        export_val = data_dir / "val.bin"
        if export_shards and export_val.is_file():
            manifest_path = data_dir / "export_manifest.json"
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                tokenizer_info = manifest.get("tokenizer", {})
                if tokenizer_info.get("dtype") != "uint16":
                    raise ValueError("token-only export must declare uint16 token dtype")
                declared_vocab = tokenizer_info.get("vocab_size")
                if vocab_size is not None and declared_vocab != vocab_size:
                    raise ValueError(f"token-only export vocabulary {declared_vocab} != tokenizer vocabulary {vocab_size}")
            train_tokens = ShardedMemmapTokens(export_shards)
            val_tokens = _open(export_val)
            for name in SOURCES:
                if mix.get(name, 0) > 0:
                    self.train[name] = train_tokens
                self.val[name] = val_tokens
        else:
            for name, (tr, va) in SOURCES.items():
                if mix.get(name, 0) > 0:
                    self.train[name] = _open(data_dir / tr)
                self.val[name] = _open(data_dir / va)
        self.persona_starts = None
        if mix.get("persona", 0) > 0:
            p = _open(persona_bin)
            self.train["persona"] = p
            starts = np.nonzero(np.asarray(p) == eos_id)[0] + 1
            self.persona_starts = starts[starts < len(p) - seq_len - 1]
        self.names = list(self.train)
        w = np.array([mix[n] for n in self.names], dtype=np.float64)
        self.probs = w / w.sum()

    def state(self) -> Dict[str, Any]:
        return self.rng.bit_generator.state

    def set_state(self, st: Dict[str, Any]) -> None:
        self.rng.bit_generator.state = st

    def batch(self, batch_size: int, device: torch.device, rank: int = 0, world_size: int = 1):
        if not 0 <= rank < world_size:
            raise ValueError("invalid distributed sampler rank/world size")
        L = self.seq_len + 1 + LEFT
        src = self.rng.choice(len(self.names), size=batch_size, p=self.probs)
        rows = []
        for si in src:
            name = self.names[si]
            mm = self.train[name]
            if name == "persona":
                if world_size == 1:
                    o = int(self.rng.choice(self.persona_starts)) - LEFT
                    o = max(0, o)
                else:
                    offsets = np.unique(np.maximum(self.persona_starts - LEFT, 0))
                    offsets = offsets[offsets % world_size == rank]
                    if not len(offsets):
                        raise RuntimeError("persona corpus has no sample starts for this DDP rank")
                    o = int(self.rng.choice(offsets))
            else:
                if world_size == 1:
                    o = int(self.rng.integers(0, len(mm) - L))
                else:
                    n_starts = len(mm) - L
                    n_rank_starts = max(0, (n_starts + world_size - 1 - rank) // world_size)
                    if not n_rank_starts:
                        raise RuntimeError(f"{name} corpus has no sample starts for this DDP rank")
                    o = rank + world_size * int(self.rng.integers(0, n_rank_starts))
            rows.append(np.asarray(mm[o : o + L], dtype=np.int64))
        array = np.stack(rows)
        if self.vocab_size is not None and int(array.max()) >= self.vocab_size:
            raise ValueError("training source token exceeds tokenizer vocabulary: fail-closed")
        # On Apple MPS, non_blocking=True on this short-lived NumPy-backed
        # host tensor can return before its source storage is safely consumed.
        # The ensuing freed/reused host memory produced occasional impossible
        # token IDs in 2026-10-12 dual-backend training audits. Force a
        # blocking transfer on MPS; preserve prior CUDA behavior.
        t = torch.from_numpy(array).to(device,
                                       non_blocking=(device.type == "cuda"))
        return t[:, LEFT:-1], t[:, LEFT + 1 :], t[:, :LEFT]

    def val_batches(self, name: str, n_seqs: int, batch_size: int, device: torch.device):
        mm = self.val[name]
        L = self.seq_len + 1 + LEFT
        offs = np.linspace(0, len(mm) - L - 1, num=n_seqs, dtype=np.int64)
        for i in range(0, n_seqs, batch_size):
            rows = [np.asarray(mm[o : o + L], dtype=np.int64) for o in offs[i : i + batch_size]]
            array = np.stack(rows)
            if self.vocab_size is not None and int(array.max()) >= self.vocab_size:
                raise ValueError("validation source token exceeds tokenizer vocabulary: fail-closed")
            t = torch.from_numpy(array).to(device)
            yield t[:, LEFT:-1], t[:, LEFT + 1 :], t[:, :LEFT]


class ReplaySampler:
    """Corpus-free sampler: replays the windows recorded by --kd-record (x.npy, y.npy, left.npy) in order.

    Draw index i = micro-batch i of the recording (a run resumed at the recorded start step reads from i = 0).
    Validation windows come from val.npz written by --val-record. 65535 in y marks a masked target (-> -100).
    """

    def __init__(self, root: Path, batch_size: int):
        self.root = Path(root)
        self.xs = np.load(self.root / "x.npy", mmap_mode="r")
        self.ys = np.load(self.root / "y.npy", mmap_mode="r")
        lp = self.root / "left.npy"
        self.lefts = np.load(lp, mmap_mode="r") if lp.exists() else None
        if self.xs.shape != self.ys.shape or self.xs.shape[1] != batch_size:
            raise ValueError(f"replay windows {self.xs.shape} do not match --batch-size {batch_size}")
        self.idx = 0
        vp = self.root / "val.npz"
        vz = np.load(vp) if vp.exists() else {}
        self._val = {k[:-2]: (vz[k], vz[k[:-2] + "_y"], vz[k[:-2] + "_left"] if (k[:-2] + "_left") in vz else None)
                     for k in vz if k.endswith("_x")}
        self.val: Dict[str, Any] = {k: True for k in self._val}

    def state(self) -> Dict[str, Any]:
        return {"replay_idx": self.idx}

    def set_state(self, st: Dict[str, Any]) -> None:
        # A checkpoint written by a live sampler carries a bit-generator state: ignore it and start at 0.
        if isinstance(st, dict) and "replay_idx" in st:
            self.idx = int(st["replay_idx"])

    def batch(self, batch_size: int, device: torch.device, rank: int = 0, world_size: int = 1):
        if world_size != 1:
            raise ValueError("--window-replay is single-process")
        if self.idx >= len(self.xs):
            raise RuntimeError(f"replay exhausted at micro-batch {self.idx}")
        i = self.idx
        self.idx += 1
        x = torch.from_numpy(np.asarray(self.xs[i], dtype=np.int64))
        ya = np.asarray(self.ys[i], dtype=np.int64)
        y = torch.from_numpy(np.where(ya == 65535, -100, ya))
        left = torch.from_numpy(np.asarray(self.lefts[i], dtype=np.int64)).to(device) if self.lefts is not None else None
        return x.to(device), y.to(device), left

    def val_batches(self, name: str, n_seqs: int, batch_size: int, device: torch.device):
        x, y, left = self._val[name]
        n = min(n_seqs, len(x))
        for i in range(0, n, batch_size):
            j = min(i + batch_size, n)
            yield (torch.from_numpy(x[i:j].astype(np.int64)).to(device), torch.from_numpy(y[i:j].astype(np.int64)).to(device),
                   torch.from_numpy(left[i:j].astype(np.int64)).to(device) if left is not None else None)


def load_locked_eval_exclusions(audit_root: Path, arm: str = "refined", recipe_path: Optional[Path] = None):
    """Same SHA-pinned 9-document locked-eval exclusion the matched trainer applies.

    Fails closed (raises) when any audit is missing, mutated, or inconsistent.
    """
    from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import pinned_exclusion_groups
    recipe_path = recipe_path or (REPO_ROOT / "experiments/t64_quality/matched_english_facts_cuda_v3.json")
    r = json.loads(recipe_path.read_text(encoding="utf-8"))
    if arm not in r["arms"]:
        raise RuntimeError("Unknown exclusion arm")
    audited = {}
    for name, meta in r["arms"].items():
        audited[name] = pinned_exclusion_groups(
            audit_root / meta["locked_eval_audit_filename"],
            meta["locked_eval_audit_sha256"], meta["manifest_sha256"],
            meta.get("tokenizer_sha256"))

    def flattened(ex):
        return {(split, fam, d) for split in ("train", "val")
                for fam in ("general", "reasoning") for d in ex[split][fam]}
    if flattened(audited["refined"]) != flattened(audited["conservative"]):
        raise RuntimeError("Data arms have nonmatching heldout exclusions")
    if len(flattened(audited["refined"])) != 9:
        raise RuntimeError("Expected nine strictly excluded locked-question documents")
    return audited[arm], r["arms"][arm]["manifest_sha256"]


def parse_int_csv(raw: str) -> Tuple[int, ...]:
    try:
        values=tuple(int(part.strip()) for part in raw.split(","))
    except (TypeError,ValueError) as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values or len(values)!=len(set(values)):
        raise argparse.ArgumentTypeError("expected a nonempty list of unique integers")
    return values


def validate_general_view_options(args) -> None:
    opts=(args.general_root,args.general_view_train,args.general_view_val)
    if any(value is not None for value in opts) and not all(value is not None for value in opts):
        raise ValueError("--general-root, --general-view-train, and --general-view-val must be used together")
    if args.general_root is not None and args.v2_corpus_root is None:
        raise ValueError("general superset views require --v2-corpus-root for the knowledge curriculum")
    if args.general_root is not None and args.policy_exclusion_list is not None:
        raise ValueError("--policy-exclusion-list cannot be combined with --general-root; G1 is policy-screened at build")


def sampler_exclusions_for_general_root(exclusions, general_root):
    """Use G1's own locked-eval bit for general; preserve V2 SHA bans elsewhere."""
    if general_root is None:
        return exclusions
    return {
        split: {
            family: (set() if family == "general" else set(document_shas))
            for family, document_shas in families.items()
        }
        for split, families in exclusions.items()
    }


def checkpoint_due(step: int, total_steps: int, every: int, extra_steps=()) -> bool:
    return step % every == 0 or step == total_steps or step in extra_steps


def prune_checkpoints(save: Path, keep: int, preserve_steps=()) -> List[str]:
    """Delete oldest ckpt_step_*.pt beyond `keep`, retaining requested steps."""
    if keep <= 0:
        return []
    found = []
    for f in save.glob("ckpt_step_*.pt"):
        m = re.fullmatch(r"ckpt_step_(\d+)\.pt", f.name)
        if m:
            found.append((int(m.group(1)), f))
    found.sort()
    removed = []
    preserve={int(step) for step in preserve_steps}
    removable=[(step,f) for step,f in found if step not in preserve]
    for _, f in removable[:max(0, len(removable) - keep)]:
        f.unlink()
        removed.append(f.name)
    return removed


class _NorMuon(torch.optim.Optimizer):
    """Single-device NorMuon following zichongli5/NorMuon normuon_update."""
    def __init__(self, groups, **kw): super().__init__(groups, dict(**kw))
    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None: continue
                st=self.state[p]
                if not st:
                    st["momentum_buffer"]=torch.zeros_like(p); st["second_momentum_buffer"]=torch.zeros_like(p[..., :1])
                m,v=st["momentum_buffer"],st["second_momentum_buffer"]
                m.lerp_(p.grad,1-g["momentum"]); u=p.grad.lerp(m,g["momentum"]) if g["nesterov"] else m
                u=u.bfloat16(); trans=u.shape[-2]>u.shape[-1]
                if trans: u=u.mT
                u=u/(u.norm()+1e-7)
                for _ in range(g["ns_steps"]):
                    a=u@u.mT; u=3.4445*u+(-4.775*a+2.0315*(a@a))@u
                if trans: u=u.mT
                u=u.to(p.dtype); n=u.norm(); v.lerp_(u.square().mean(-1,keepdim=True),1-g["beta2"])
                u=u/(v.sqrt()+1e-10); u.mul_(n/(u.norm()+1e-10)); u.mul_(0.2*max(u.shape[-2:])**0.5)
                p.mul_(1-g["lr"]*g["weight_decay"]); p.add_(u,alpha=-g["lr"])

class _OptimizerBundle:
    def __init__(self, adamw, matrix, groups): self.adamw,self.matrix=adamw,matrix
    @property
    def param_groups(self): return self.matrix.param_groups+self.adamw.param_groups  # live view: load_state_dict replaces the inner group dicts
    def zero_grad(self, **kw): self.adamw.zero_grad(**kw); self.matrix.zero_grad(**kw)
    def step(self): self.adamw.step(); self.matrix.step()
    def state_dict(self): return {"adamw":self.adamw.state_dict(),"matrix":self.matrix.state_dict()}
    def load_state_dict(self,s): self.adamw.load_state_dict(s["adamw"]); self.matrix.load_state_dict(s["matrix"])

def build_optimizer(kind: str, groups, lr: float, weight_decay: float, muon_lr_mult: float, fused: bool):
    """AdamW (default, unchanged) or the split matrix optimizer (NorMuon/Muon on 2-D decay weights, AdamW elsewhere)."""
    if kind == "adamw":
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)
    decay, no_decay, engram = groups
    matrices = [p for p in decay["params"] if p.ndim == 2]
    other_decay = [p for p in decay["params"] if p.ndim != 2]
    decay = {**decay, "params": matrices, "lr_mult": muon_lr_mult}
    ag = [{**decay, "params": other_decay, "lr_mult": 1.0}, no_decay, engram]
    matrix = (torch.optim.Muon([decay], lr=lr, weight_decay=weight_decay, momentum=0.95,
              nesterov=True, ns_steps=5, adjust_lr_fn="match_rms_adamw") if kind == "muon" else
              _NorMuon([decay], lr=lr, weight_decay=weight_decay, momentum=0.95,
                       nesterov=True, ns_steps=5, beta2=0.95))
    adamw = torch.optim.AdamW(ag, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)
    return _OptimizerBundle(adamw, matrix, [decay, *ag])


def param_groups(model: T64CSHybrid, wd: float, engram_lr_mult: float):
    decay, no_decay, engram = [], [], []
    for name, p in model.named_parameters():
        if "engram.bigram" in name or "engram.trigram" in name or "engram.tables." in name:
            engram.append(p)
        elif p.dim() < 2 or "embedding" in name or "step_embed" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": wd, "lr_mult": 1.0},
        {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0},
        {"params": engram, "weight_decay": 0.0, "lr_mult": engram_lr_mult},
    ]


@torch.no_grad()
def validate(model, sampler: MixtureSampler, device, n_seqs: int, batch_size: int) -> Dict[str, float]:
    model.eval()
    out = {}
    for name in sampler.val:
        tot, cnt = 0.0, 0
        for x, y, left in sampler.val_batches(name, n_seqs, batch_size, device):
            with (contextlib.nullcontext() if getattr(model, "_g3_cuda_qat", False) else bf16_autocast(device)):
                logits, _ = model(x, left_ctx=left)
            tot += F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                   y.reshape(-1), ignore_index=-100, reduction="sum").item()
            cnt += int((y != -100).sum().item())
        if cnt <= 0 or not math.isfinite(tot):
            raise FloatingPointError("non-finite or empty validation loss: refusing checkpoint")
        out[f"val_nll_{name}"] = round(tot / cnt, 4)
        p2_dev = getattr(sampler, "g2b_p2_dev", None)
        if name == "general" and p2_dev is not None and p2_dev.complete_dev:
            if p2_dev.scored_utf8_bytes <= 0:
                raise ValueError("complete P2 DEV has no scored original UTF-8 bytes")
            out["val_bpb_general"] = tot / (math.log(2) * p2_dev.scored_utf8_bytes)
    model.train()
    return out


def _fsync_dir(directory: Path) -> None:
    try:  # best effort: directory fsync is unsupported on Windows
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def prev_generation_path(path: Path) -> Path:
    return path.with_name(path.stem + ".prev" + path.suffix)


def atomic_save(obj: Any, path: Path, generations: int = 1) -> None:
    """Write tmp, fsync it, optionally keep the previous file as <stem>.prev<suffix>, then replace. A crash at any point
    leaves a complete newest or previous file (generations=2) or at least the old file (generations=1)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as handle:
        torch.save(obj, handle)
        handle.flush()
        os.fsync(handle.fileno())
    if generations > 1 and path.exists():
        os.replace(path, prev_generation_path(path))
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def corrupt_path(path: Path) -> Path:
    return path.with_name(path.stem + ".corrupt" + path.suffix)


def load_resume_checkpoint(latest: Path):
    """Return (checkpoint, path used). Candidates in order: latest, its fsynced .tmp (a crash between write and replace
    leaves a complete newest file there; a truncated one fails torch.load), the previous generation. An unreadable latest is
    renamed to latest.corrupt.pt so that the next save never rotates it over a good previous generation."""
    tmp = latest.with_suffix(latest.suffix + ".tmp")
    for candidate in (latest, tmp, prev_generation_path(latest)):
        if not candidate.exists():
            continue
        try:
            ck = torch.load(candidate, map_location="cpu", weights_only=False)
        except Exception as exc:  # truncated or corrupt file
            print(f"[!] cannot read {candidate}: {type(exc).__name__}: {exc}", flush=True)
            if candidate == latest:
                os.replace(latest, corrupt_path(latest))
                print(f"[!] moved unreadable {latest} to {corrupt_path(latest)}", flush=True)
            continue
        return ck, candidate
    return None, None


def host_mem_gib() -> Dict[str, float]:
    """Process private and working-set GiB (Windows ctypes; else peak RSS). Logging only, no effect on training."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(pmc)
        # Declare the signatures: without them the 64-bit pseudo-handle is truncated to a C int, the call fails and the struct stays 0.
        get_proc = ctypes.windll.kernel32.GetCurrentProcess
        get_proc.restype = wintypes.HANDLE
        get_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        get_info.restype = wintypes.BOOL
        if not get_info(get_proc(), ctypes.byref(pmc), pmc.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return {"private_gib": round(pmc.PrivateUsage / 2**30, 2), "working_set_gib": round(pmc.WorkingSetSize / 2**30, 2)}
    except Exception:
        import resource
        return {"peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20), 2)}


def _main(kv_context_stack: contextlib.ExitStack) -> None:
    ap = argparse.ArgumentParser(description="T64-CS Hybrid extended training study")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--g2b-general-canary-bundle", type=Path, default=None,
                    help="LABELLED 200-step maximum P2-general-only diagnostic, not production")
    ap.add_argument("--g2b-general-canary-bundle-sha", default=None)
    ap.add_argument("--g2b-general-canary-stop-at", type=int, default=None)
    ap.add_argument("--g2b-production-bundle", type=Path, default=None)
    ap.add_argument("--g2b-production-bundle-sha", default=None)
    ap.add_argument("--g2b-branch-bundle", type=Path, default=None)
    ap.add_argument("--g2b-branch-bundle-sha", default=None)
    ap.add_argument("--g2b-sft-from", type=Path, default=None,
                    help="immutable complete main latest.pt; use a separate SFT save directory")
    ap.add_argument("--g2b-sft-from-sha", default=None)
    ap.add_argument("--g2b-cpu-fixture-train", type=Path, default=None,
                    help="Experimental small CPU-only G2-B fixture manifest (synthetic or labelled mixed canary); not a production launch path")
    ap.add_argument("--g2b-cpu-fixture-train-sha", default=None)
    ap.add_argument("--g2b-cpu-fixture-dev", type=Path, default=None)
    ap.add_argument("--g2b-cpu-fixture-dev-sha", default=None)
    ap.add_argument("--g2b-cpu-fixture-decay", type=Path, default=None)
    ap.add_argument("--g2b-cpu-fixture-decay-sha", default=None)
    ap.add_argument("--g2b-cpu-fixture-tokenizer-sha", default=None)
    ap.add_argument("--g2b-cpu-fixture-chat-store", type=Path, default=None)
    ap.add_argument("--g2b-cpu-fixture-chat-store-sha", default=None)
    ap.add_argument("--g2b-cpu-fixture-decay-chat-store", type=Path, default=None)
    ap.add_argument("--g2b-cpu-fixture-decay-chat-store-sha", default=None)
    ap.add_argument("--g2b-cpu-fixture-dev-catalog", type=Path, default=None)
    ap.add_argument("--g2b-cpu-fixture-dev-catalog-sha", default=None)
    ap.add_argument("--g2b-cpu-fixture-admitted-dev-root", type=Path, default=None)
    ap.add_argument("--g2b-cpu-fixture-admitted-receipt-sha", default=None)
    ap.add_argument("--g2b-cpu-fixture-p2-store", type=Path, default=None)
    ap.add_argument("--g2b-cpu-fixture-p2-store-sha", default=None)
    ap.add_argument("--g2b-cpu-fixture-p2-receipt", type=Path, default=None)
    ap.add_argument("--g2b-cpu-fixture-p2-receipt-sha", default=None)
    ap.add_argument("--g2b-cpu-fixture-p2-original-dev", action="store_true",
                    help="Validate from original receipt-bound P2 DEV, not historical P1 DEV; fixture-only")
    ap.add_argument("--g2b-cpu-fixture-branch-step", type=int, default=19465)
    ap.add_argument("--g2b-cpu-fixture-unique-target", type=int, default=5000000)
    ap.add_argument("--g2b-cpu-fixture-resume-branch", action="store_true")
    ap.add_argument("--v2-corpus-root", type=Path, default=None,
                    help="Opt-in compiled document-disjoint masked v2 corpus; Windows CUDA only")
    ap.add_argument("--training-order-file", type=Path, default=None,
                    help="Opt-in one-pass document order for matched tokenizer studies")
    ap.add_argument("--general-root", type=Path, default=None,
                    help="Optional pretrain-only superset root supplying general through split-specific view indices")
    ap.add_argument("--general-view-train", type=Path, default=None,
                    help="Train split general view *_doc_ordinals.npy index")
    ap.add_argument("--general-view-val", type=Path, default=None,
                    help="Validation split general view *_doc_ordinals.npy index")
    ap.add_argument("--save-dir", type=Path, required=True, help="Persistent output directory (mandatory)")
    ap.add_argument("--tokenizer", type=str, default=None, help="Defaults to <data-dir>/tokenizer")
    ap.add_argument("--e3v2-global-target-ce", action="store_true", help="Weight E3 v2 CE by all valid targets in each update")
    ap.add_argument("--e3v2-prefetch", action="store_true", help="Prepare one future E3 v2 update in a CPU worker thread")
    ap.add_argument("--e3v2-resume", action="store_true", help="Enable exact E3 v2 checkpoint and resume")
    ap.add_argument("--e3v2-checkpoint-every", type=int, default=250)
    ap.add_argument("--g2b-diagnostic-screen", action="store_true",
                    help="LABELLED unbound diagnostic (b-913l.4.1 capacity screen): allow a G2-B-envelope tokenizer with a token-only export "
                         "(train_N.bin, val.bin, export_manifest.json) and --no-persona-eval --mix fineweb=1; never production admission")
    ap.add_argument("--e3v2-spec", type=Path, default=None)
    ap.add_argument("--e3v2-spec-sha", default=None)
    ap.add_argument("--e3v2-arm", choices=("p16", "c16"), default=None)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--grad-accum", type=int, default=1, help="Micro-batches per optimizer step (memory relief for deep loops)")
    ap.add_argument("--accum-ramp", type=str, default=None, metavar="A0:R",
                    help="Opt-in: use A0 micro-batches per optimizer step for the first R steps, then --grad-accum; "
                         "caller shrinks --steps so total tokens match (default off)")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--lr-schedule", choices=("cosine", "wsd"), default="cosine")
    ap.add_argument("--wsd-cooldown-frac", type=float, default=0.10,
                    help="Final fraction of training steps used for WSD linear cooldown")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--engram-lr-mult", type=float, default=5.0)
    ap.add_argument("--aux-coef", type=float, default=0.01)
    ap.add_argument("--mix", type=str, default="fineweb=0.45,tinystories=0.20,instruct=0.33,persona=0.02")
    ap.add_argument("--fact-exposure-mult", type=float, default=1.0,
                    help="Multiply the normalized v2 facts-family token share; other family ratios stay fixed")
    ap.add_argument("--persona-pairs", type=int, default=10000)
    ap.add_argument("--qat-start-frac", type=float, default=0.75)
    arch_args = ap.add_mutually_exclusive_group()
    arch_args.add_argument("--arch", type=str, default=None, help="Inline JSON architecture design/overrides for T64CSConfig")
    arch_args.add_argument("--arch-file", type=Path, default=None,
                           help="UTF-8 JSON architecture design file; trainer-injected vocab/context values are checked then removed")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-seqs", type=int, default=128)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--extra-ckpt-steps", type=parse_int_csv, default=(),
                    help="Comma-separated optimizer steps to checkpoint in addition to --ckpt-every")
    ap.add_argument("--ckpt-at-tokens", type=parse_int_csv, default=None,
                    help="Cumulative training-token thresholds; save ckpt_tok_<threshold>.pt when first reached or passed")
    ap.add_argument("--persona-samples", type=int, default=2)
    ap.add_argument("--persona-max-new-tokens", type=int, default=96, help="Bound generation length for smoke canaries; default preserves historic eval protocol")
    ap.add_argument("--seed", type=int, default=1996)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--global-batch-tokens", type=int, default=131072,
                    help="Required global positions per optimizer step for torchrun/DDP; ignored by the single-process path")
    ap.add_argument("--ddp-backend", choices=("auto", "gloo", "nccl"), default="auto",
                    help="auto selects Gloo on Windows and NCCL for CUDA elsewhere when available")
    ap.add_argument("--ddp-bucket-cap-mb", type=float, default=25.0,
                    help="DDP gradient bucket cap in MiB; PyTorch default is 25 MiB")
    ap.add_argument("--ddp-grad-compression", choices=("none", "bf16"), default="none",
                    help="Optional experimental PyTorch BF16 communication hook")
    ap.add_argument("--ddp-no-gradient-as-bucket-view", action="store_true",
                    help="Disable DDP gradient_as_bucket_view (enabled by default in multi-process runs)")
    ap.add_argument("--ddp-find-unused-parameters", action="store_true",
                    help="Enable DDP unused-parameter graph traversal; also enabled automatically for elastic-depth training")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--reset-optimizer", action="store_true",
                    help="On resume, keep model/sampler/step but start the optimizer fresh (needed after upcycling; use for BOTH arms of a pair)")
    ap.add_argument("--kd-record", type=Path, default=None,
                    help="Record-only mode: replay the training sampler for --steps x --grad-accum micro-batches, save the input windows "
                         "(uint16) + per-micro hashes to this dir for kd_cache_v1.py, run no model step, and exit")
    ap.add_argument("--finite-guard", choices=("off", "count", "abort"), default="count",
                    help="Per-micro-batch loss and per-step grad-norm finiteness tripwire, accumulated on the device (no extra sync) and "
                         "logged as nonfinite_total (cumulative across resumes via the checkpoint); 'abort' raises at the next log step if any "
                         "non-finite value was seen (rank 0 only under DDP). Counter = micro-batches whose nll or combined loss "
                         "(CE + aux + KD) is non-finite, plus steps whose grad-norm is non-finite; it attests only steps >= finite_guard_start_step")
    ap.add_argument("--window-replay", type=Path, default=None,
                    help="Corpus-free training: replay the windows recorded by --kd-record (x.npy/y.npy/left.npy) and val.npz from --val-record in this dir; "
                         "no --v2-corpus-root is needed (cloud pods). Single-process only.")
    ap.add_argument("--g2b-window-replay-sha", default=None,
                    help="SHA256 of <window-replay>/g2b_replay_manifest.json: verifies all replay and validation files, tokenizer and architecture; UNCLEAN diagnostic only")
    ap.add_argument("--g2b-replay-from", type=Path, default=None,
                    help="Start a new diagnostic replay fork from a complete hash-bound replay checkpoint")
    ap.add_argument("--g2b-replay-from-sha", default=None,
                    help="SHA256 of --g2b-replay-from")
    ap.add_argument("--val-record", type=Path, default=None,
                    help="Dump sampler.val_batches(name, --val-seqs, 16) for every val family to <dir>/val.npz and exit (run next to --kd-record with the same live sampler args)")
    ap.add_argument("--kd-cache", type=Path, default=None, help="Offline top-k KD cache directory or immutable t64-kd-shards-v1 JSON; draw index counts from the record start step, including after pause/resume")
    ap.add_argument("--kd-head-chunk-size", type=int, default=0,
                    help="Opt-in: compute the per-position KD output head/loss in this many-position chunks; 0 keeps the existing full-head path")
    ap.add_argument("--kd-semantics", choices=("global", "per-position"), default="global",
                    help="global (default, frozen 0.8B baseline): (1-lam)*CE + lam*mean(valid KD). per-position: loss_i = (1-lam*m_i)*CE_i + lam*m_i*KD_i averaged "
                         "over all labelled positions, m = valid mask of the cache (unaligned positions are pure CE; KD strength independent of coverage); logs kd_mask_cov")
    ap.add_argument("--kd-lambda", type=float, default=0.5,
                    help="constant lambda, or peak lambda when --kd-lambda-schedule is enabled")
    ap.add_argument("--kd-lambda-schedule", choices=("constant", "ramp-10-90-v1"), default="constant",
                    help="constant preserves legacy behavior; ramp-10-90-v1 ramps peak 0→10%%, holds to 90%%, then decays to 0 using global optimizer-step index")
    ap.add_argument("--kd-exclude-target-id", type=int, default=None,
                    help="Experimental: keep this labelled student target CE-only; requires --kd-cache "
                         "and --kd-semantics per-position. Example: 0 for the frozen 8K EOS.")
    ap.add_argument("--kd-require-projection-policy", type=str, default=None,
                    help="Fail unless KDCache.meta teacher.projection_policy exactly matches this value")
    ap.add_argument("--kd-require-projection-sha256", type=str, default=None,
                    help="Fail unless KDCache.meta teacher.projection_sha256 exactly matches this value")
    ap.add_argument("--rewarm-steps", type=int, default=0,
                    help="Multiply the LR by min(1, (step - resume_step + 1) / N) for the first N steps after a resume (default 0 = off)")
    ap.add_argument("--optimizer", choices=("adamw", "muon", "normuon"), default="adamw")
    ap.add_argument("--muon-lr-mult", type=float, default=1.0)
    ap.add_argument("--compile", choices=["off", "block", "model"], default="off",
                    help="Opt-in torch.compile of the looped core block or the whole model (default off)")
    ap.add_argument("--compile-mode", default=None, help="torch.compile mode (e.g. max-autotune-no-cudagraphs)")
    ap.add_argument("--compile-fullgraph", action="store_true",
                    help="Require torch.compile to capture the full selected graph")
    ap.add_argument("--compile-dynamic", choices=["auto", "off"], default="auto",
                    help="Compile with current dynamic-shape behavior (auto) or force dynamic=False")
    ap.add_argument("--step-timing", action="store_true",
                    help="Add float-resolution elapsed_s to progress records for steady throughput measurement")
    ap.add_argument("--defer-stats", action="store_true",
                    help="Opt-in: compute engram/gate host-side telemetry only on the last micro-batch of logging steps (removes per-micro-batch host syncs; training math unchanged)")
    ap.add_argument("--device-telemetry", action="store_true",
                    help="Keep Engram telemetry on device during forward and read it once at each log step")
    ap.add_argument("--moe-dispatch", choices=("legacy", "static"), default="static",
                    help="MoE dispatch implementation; static uses fixed-shape sync-free routing")
    ap.add_argument("--jit-eltwise", nargs="?", const="rms,rope,swiglu", default=None, metavar="PARTS",
                    help="Opt-in: TorchScript/NNC-fused RMSNorm/RoPE/SwiGLU-gate (comma list of rms,rope,swiglu); default eager")
    ap.add_argument("--g3-cuda-qat-export", type=Path, default=None,
                    help="Experimental FP32 G3 parity QAT: exported G3 asset directory")
    ap.add_argument("--kv-only-qat", action="store_true",
                    help="Experimental eager CPU KV-cache fake quantization; fresh run or matching resume only")
    ap.add_argument("--g3-cuda-qat-rope-sha256", default=None,
                    help="Required SHA256 of exported x5_resident.bin for G3 parity QAT")
    ap.add_argument("--torch-profile-dir", type=Path, default=None,
                    help="Opt-in: write a torch.profiler trace + kernel/module summary for a window of optimizer steps")
    ap.add_argument("--torch-profile-step", type=int, default=20, help="0-based optimizer step to profile (after warmup)")
    ap.add_argument("--torch-profile-steps", type=int, default=1,
                    help="Number of consecutive optimizer steps in the profiler window (default 1)")
    ap.add_argument("--qat-bits", type=int, default=4, help="Tile fake-quant bit width (4 = existing behavior)")
    ap.add_argument("--qat-scale", choices=("fp32", "q15"), default="fp32",
                    help="QAT dequantization scales: legacy FP32 or deployed Q15/FP16 storage")
    ap.add_argument("--no-persona-eval", action="store_true", help="Skip persona benchmark at checkpoints")
    ap.add_argument("--max-exposure", type=float, default=3.0, help="v2 non-dialogue family epoch cap (default 3.0)")
    ap.add_argument("--extra-corpus-root", type=Path, action="append", default=None,
                    help="Additional compiled v2 root(s) whose families (e.g. simplewiki, facts) can be used in --mix; "
                         "repeatable; verified like --v2-corpus-root; default none (unchanged)")
    ap.add_argument("--family-max-exposure", type=str, default="",
                    help="Per-family epoch caps overriding --max-exposure, e.g. 'facts=9,simplewiki=12' (v2 only)")
    ap.add_argument("--keep-ckpts", type=int, default=0, help="Keep only the newest N ckpt_step_*.pt (0 = keep all)")
    ap.add_argument("--ckpt-every-minutes", type=float, default=0.0,
                    help="Also write latest.pt (resumable, no ckpt_step file, no persona eval) at the first step boundary after this "
                         "many wall minutes since the last latest.pt save; 0 = off (default, unchanged)")
    ap.add_argument("--latest-generations", type=int, default=1, choices=(1, 2),
                    help="2 keeps the previous latest.pt as latest.prev.pt and resume falls back to it when latest.pt is "
                         "missing or unreadable; default 1 (unchanged)")
    ap.add_argument("--pause-file", type=Path, default=None,
                    help="If this file exists at a step boundary, save latest.pt, write <save-dir>/PAUSED and exit 0; "
                         "remove the file and relaunch the same command to resume (single process only)")
    ap.add_argument("--locked-eval-audit-root", type=Path, default=Path(r"T:\z-scratch\t64q1\evals"),
                    help="Directory with SHA-pinned locked-eval exclusion audits (v2 corpus only)")
    ap.add_argument("--locked-eval-arm", choices=["conservative", "refined"], default="refined")
    ap.add_argument("--locked-eval-recipe", type=Path, default=None,
                    help="Optional recipe pinning locked-eval audits for a derived corpus/tokenizer")
    ap.add_argument("--policy-exclusion-list", type=Path, default=None,
                    help="SHA-pinned whole-document no-code/no-math/no-non-English exclusion list for the general family "
                         "(refined_v3 view); default none (unchanged)")
    ap.add_argument("--policy-exclusion-sha256", type=str, default="")
    ap.add_argument("--data-format", choices=["raw", "zstd-blocks"], default="raw",
                    help="Dataset storage format: 'raw' (np.memmap uint16 .bin) or 'zstd-blocks' (.t64z block compressed)")
    ap.add_argument("--opt-flags", type=str, default="",
                    help="Opt-in comma-separated kernel/library optimization flags (default off; see kernel_optimizations.py)")
    ap.add_argument("--defer-telemetry", action="store_true",
                    help="Opt-in: defer MoE/Engram per-microbatch telemetry syncs to logging micro-batches only (default off)")
    ap.add_argument("--moe-telemetry-log-only", action="store_true",
                    help="Opt-in: compute MoE route telemetry and expert cosine only on logging micro-batches (default off)")
    ap.add_argument("--s2-no-sync", action="store_true",
                    help="Opt-in: remove non-numeric host syncs and stat reductions on non-logging micro-batches (default off)")
    ap.add_argument("--sdpa-backend", choices=("auto", "flash", "mem_efficient", "cudnn", "math"), default="auto",
                    help="Opt-in: select CUDA SDPA kernel backend (default auto)")
    ap.add_argument("--sdpa-enable-gqa", action="store_true",
                    help="Opt-in: use native SDPA enable_gqa=True on CUDA and single-tensor RoPE on shared-KV loops (default off)")
    ap.add_argument("--fused-ce", choices=("off", "bf16", "chunked", "triton", "liger", "cce"), default="off",
                    help="Opt-in: avoid full-batch fp32 logits copy before cross-entropy (default off)")
    ap.add_argument("--moe-fast", choices=("off", "compact", "grouped_mm", "triton"), default="off",
                    help="Opt-in: fast top-1 MoE dispatch/combine and fused SwiGLU (default off)")
    ap.add_argument("--qat-fast", action="store_true",
                    help="Opt-in: Triton/permutation-free 8x64 tile INT4 fake-quantization + per-microbatch loop cache (default off)")
    ap.add_argument("--qat-loop-cache", action="store_true",
                    help="Opt-in: reuse quantized weights across recurrent loops within each micro-batch (default off)")
    ap.add_argument("--engram-fast", action="store_true",
                    help="Opt-in: fused Engram v2 hash/gather/row-quant/gate kernel (default off)")
    ap.add_argument("--engram-sparse-adam", action="store_true",
                    help="Opt-in: in-place sparse/coalesced Engram table gradient accumulation across micro-batches (default off)")
    ap.add_argument("--engram-defer-scatter", action="store_true", help="Queue Engram row gradients, flush before clipping (eager single process)")
    ap.add_argument("--engram-vector-hash", action="store_true", help="Vectorize Engram hash heads (default off)")
    ap.add_argument("--engram-pack-projections", action="store_true", help="Pack Engram K/V projections (default off)")
    ap.add_argument("--pinned-prefetch", action="store_true", help="Two-slot pinned H2D prefetch, drained each optimizer step (default off)")
    ap.add_argument("--pack-projections", action="store_true",
                    help="Opt-in: pack QKV and SwiGLU gate+up projections per micro-batch (default off)")
    ap.add_argument("--adamw-capturable", action="store_true",
                    help="Opt-in: set capturable=True on fused CUDA AdamW (default off)")
    args = ap.parse_args()
    if args.kv_only_qat:
        special = (args.g2b_cpu_fixture_train, args.g2b_production_bundle,
                   args.g2b_general_canary_bundle, args.g2b_branch_bundle,
                   args.g2b_sft_from, args.window_replay, args.g2b_replay_from,
                   args.e3v2_spec, args.v2_corpus_root, args.g3_cuda_qat_export,
                   args.kd_record, args.val_record)
        if (torch.device(args.device).type != "cpu" or int(os.environ.get("WORLD_SIZE", "1")) != 1
                or args.compile != "off" or args.jit_eltwise or args.opt_flags.strip()
                or args.reset_optimizer or args.rewarm_steps or any(x is not None for x in special)
                or args.kd_head_chunk_size or args.sdpa_backend != "auto" or args.sdpa_enable_gqa
                or args.fused_ce != "off" or args.moe_fast != "off" or args.qat_fast
                or args.qat_loop_cache or args.engram_fast or args.engram_sparse_adam
                or args.engram_defer_scatter or args.engram_vector_hash or args.engram_pack_projections
                or args.pinned_prefetch or args.pack_projections or args.adamw_capturable
                or os.environ.get("T64_SDPA_BACKEND")):
            ap.error("--kv-only-qat supports only ordinary single-process eager CPU runs, without forks, optimizer resets, or kernel overrides")
        if args.no_resume and args.save_dir.exists() and any(args.save_dir.iterdir()):
            ap.error("--kv-only-qat --no-resume requires an empty save directory")
    if (args.e3v2_prefetch or args.e3v2_global_target_ce or args.e3v2_resume) and args.e3v2_spec is None:
        ap.error("E3 v2 options require --e3v2-spec")
    if args.e3v2_resume and (args.no_resume or args.reset_optimizer or args.rewarm_steps or
                              args.e3v2_checkpoint_every < 1 or args.kd_record is not None or
                              args.val_record is not None or args.log_every != 1 or args.ckpt_every_minutes or
                              args.extra_ckpt_steps or args.ckpt_at_tokens):
        ap.error("E3 v2 resume requires an unchanged optimizer and the E3 checkpoint cadence")
    if args.e3v2_resume:
        args.latest_generations = 2
    sdpa_env = os.environ.get("T64_SDPA_BACKEND")
    if sdpa_env is not None:
        from experiments.t64_quality.sdpa_override import apply_sdpa_override, parse_sdpa_override
        try:
            sdpa_selected = parse_sdpa_override(sdpa_env)
            if sdpa_selected and (args.sdpa_backend != "auto" or any(
                    flag.strip() in {"sdpa_flash", "sdpa_mem_efficient", "sdpa_math", "sdpa_cudnn"}
                    for flag in args.opt_flags.split(","))):
                raise ValueError("T64_SDPA_BACKEND conflicts with --sdpa-backend/--opt-flags")
            apply_sdpa_override(sdpa_env, torch.backends.cuda)
        except ValueError as exc:
            ap.error(str(exc))
    if args.g2b_window_replay_sha is not None and any(
        a.split("=", 1)[0].startswith(("--g2b-cpu-fixture-", "--g2b-production-", "--g2b-general-canary-",
                                      "--g2b-sft-", "--g2b-branch-")) for a in sys.argv[1:]
    ):
        ap.error("G2-B window replay cannot be combined with G2-B fixture, production, canary, SFT or branch flags")
    replay_fork = args.g2b_replay_from is not None or args.g2b_replay_from_sha is not None
    if replay_fork:
        if (args.g2b_replay_from is None or args.g2b_replay_from_sha is None
                or args.g2b_window_replay_sha is None or args.kd_cache is not None):
            ap.error("diagnostic replay fork requires parent file, SHA and bound replay; soft KD is unsupported")
        from experiments.g2b_sft_design.g2b_window_replay_binding import sha as replay_file_sha
        if replay_file_sha(args.g2b_replay_from) != args.g2b_replay_from_sha:
            raise ValueError("diagnostic replay fork parent SHA mismatch")
    if args.kd_head_chunk_size < 0:
        ap.error("--kd-head-chunk-size must be 0 (off) or a positive number of positions")
    if args.kd_head_chunk_size and (args.kd_cache is None or args.kd_semantics != "per-position"):
        ap.error("--kd-head-chunk-size requires --kd-cache and --kd-semantics per-position")
    if args.kd_head_chunk_size and args.compile != "off":
        ap.error("--kd-head-chunk-size currently requires --compile off")
    if args.torch_profile_steps < 1:
        ap.error("--torch-profile-steps must be >= 1")
    if args.kd_head_chunk_size and args.fused_ce != "off":
        ap.error("--kd-head-chunk-size owns the KD loss path and cannot be combined with --fused-ce")
    requested_opt_flags = {flag.strip() for flag in args.opt_flags.split(",") if flag.strip()}
    if args.kd_head_chunk_size and requested_opt_flags & {
        "fused_ce_chunked", "fused_ce_bf16", "fused_ce_triton", "liger_flce", "cut_ce",
    }:
        ap.error("--kd-head-chunk-size cannot be combined with a loss flag in --opt-flags")
    if args.kd_lambda_schedule != "constant" and args.kd_cache is None:
        ap.error("a non-constant --kd-lambda-schedule requires --kd-cache")
    if args.kd_exclude_target_id is not None and (
        args.kd_exclude_target_id < 0 or args.kd_cache is None or args.kd_semantics != "per-position"
        or not args.kd_require_projection_policy or not args.kd_require_projection_sha256
    ):
        ap.error("--kd-exclude-target-id requires per-position KD, --kd-cache, and explicit projection policy/SHA pins")
    if (args.kd_require_projection_policy or args.kd_require_projection_sha256) and args.kd_cache is None:
        ap.error("--kd-require-projection-* requires --kd-cache")
    try:
        validate_general_view_options(args)
        if args.training_order_file is not None:
            if args.v2_corpus_root is None or args.training_order_file.resolve() != (args.v2_corpus_root / "training_order.jsonl").resolve():
                ap.error("--training-order-file must be <v2-corpus-root>/training_order.jsonl")
    except ValueError as exc:
        ap.error(str(exc))
    if any(step < 1 or step >= args.steps for step in args.extra_ckpt_steps):
        ap.error("--extra-ckpt-steps values must be in 1..steps-1")
    if args.ckpt_at_tokens is not None and (any(tokens < 1 for tokens in args.ckpt_at_tokens) or
                                            tuple(sorted(args.ckpt_at_tokens)) != args.ckpt_at_tokens):
        ap.error("--ckpt-at-tokens values must be positive and strictly increasing")
    if not math.isfinite(args.ckpt_every_minutes) or args.ckpt_every_minutes < 0:
        ap.error("--ckpt-every-minutes must be >= 0")
    if not 1 <= args.persona_max_new_tokens <= 128:
        ap.error("--persona-max-new-tokens must be in 1..128")
    if not math.isfinite(args.wsd_cooldown_frac) or not 0.0 < args.wsd_cooldown_frac <= 1.0:
        ap.error("--wsd-cooldown-frac must be in (0, 1]")
    if not math.isfinite(args.fact_exposure_mult) or args.fact_exposure_mult <= 0:
        ap.error("--fact-exposure-mult must be finite and positive")

    accum_ramp = None
    if args.accum_ramp is not None:
        try:
            a0_s, r_s = args.accum_ramp.split(":")
            accum_ramp = (int(a0_s), int(r_s))
        except ValueError:
            ap.error("--accum-ramp must be A0:R with integer A0 and R")
        if not 1 <= accum_ramp[0] < args.grad_accum:
            ap.error("--accum-ramp A0 must satisfy 1 <= A0 < --grad-accum")
        if not 0 < accum_ramp[1] < args.steps:
            ap.error("--accum-ramp R must satisfy 0 < R < --steps")
        print("[!] --accum-ramp set: --max-exposure/family exposure checks are computed for the un-ramped budget", flush=True)

    requested_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if requested_world_size > 1:
        if args.global_batch_tokens < 1:
            ap.error("--global-batch-tokens must be positive for DDP")
        if not math.isfinite(args.ddp_bucket_cap_mb) or args.ddp_bucket_cap_mb <= 0:
            ap.error("--ddp-bucket-cap-mb must be finite and positive")
        actual_global_batch = args.batch_size * args.seq_len * args.grad_accum * requested_world_size
        if actual_global_batch != args.global_batch_tokens:
            ap.error(f"DDP global batch is {actual_global_batch:,} positions/step, expected "
                     f"--global-batch-tokens {args.global_batch_tokens:,}; adjust local batch/sequence/accumulation")
    dist_ctx = init_distributed(args)
    is_distributed = dist_ctx["enabled"]
    if args.kd_head_chunk_size and is_distributed:
        raise SystemExit("--kd-head-chunk-size currently requires a single-process run")
    if is_distributed and (args.pause_file is not None or args.ckpt_every_minutes > 0 or args.latest_generations > 1):
        raise SystemExit("--pause-file/--ckpt-every-minutes/--latest-generations are single-process only")
    rank, world_size = dist_ctx["rank"], dist_ctx["world_size"]
    is_main = rank == 0
    device = dist_ctx["device"]
    if args.v2_corpus_root is not None:
        if os.name != "nt" or device.type != "cuda" or not torch.cuda.is_available():
            ap.error("v2 source training is restricted to native Windows CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    save = args.save_dir
    if is_main:
        save.mkdir(parents=True, exist_ok=True)
    if is_distributed:
        torch.distributed.barrier()
    elif not save.exists():
        save.mkdir(parents=True, exist_ok=True)
    tokenizer_path = normalize_tokenizer_dir(Path(args.tokenizer or str(args.data_dir / "tokenizer")))
    tokenizer_file = tokenizer_path / "tokenizer.json" if tokenizer_path.is_dir() else tokenizer_path
    fixture_options = (args.g2b_cpu_fixture_train, args.g2b_cpu_fixture_train_sha,
                       args.g2b_cpu_fixture_dev, args.g2b_cpu_fixture_dev_sha,
                       args.g2b_cpu_fixture_tokenizer_sha)
    fixture = any(value is not None for value in fixture_options)
    production = args.g2b_production_bundle is not None or args.g2b_production_bundle_sha is not None
    canary = args.g2b_general_canary_bundle is not None or args.g2b_general_canary_bundle_sha is not None
    if canary:
        if (fixture or production or not args.g2b_general_canary_bundle or not args.g2b_general_canary_bundle_sha
                or is_distributed or args.steps < 1 or args.steps > 200 or not args.no_persona_eval
                or args.mix != "general=1" or args.v2_corpus_root is not None or args.window_replay is not None
                or args.kd_cache is not None or args.val_record is not None or args.kd_record is not None
                or args.accum_ramp is not None or args.reset_optimizer or args.rewarm_steps != 0
                or (args.g2b_general_canary_stop_at is not None and not 1 <= args.g2b_general_canary_stop_at < args.steps)):
            ap.error("general-only canary requires its own pinned bundle, single process, 1..200 steps and no legacy/KD")
        from experiments.g2b_sft_design.source_manifest import _read_pinned
        from experiments.g2b_sft_design.production_p2_binding import open_production_p2, TOKENIZER
        canary_path = args.g2b_general_canary_bundle.resolve(strict=True)
        canary_bundle = json.loads(_read_pinned(canary_path, args.g2b_general_canary_bundle_sha))
        if (canary_bundle.get("schema") != "t64-g2b-production-bundle-v1" or canary_bundle.get("status") != "UNCLEAN"
                or canary_bundle.get("stable_chat") != {"shard": 1, "pending": True}
                or hashlib.sha256(tokenizer_file.read_bytes()).hexdigest() != TOKENIZER):
            raise ValueError("invalid pending general-only canary bundle or tokenizer")
        canary_schedule = canary_bundle.get("schedule")
        if canary_schedule is not None and (args.batch_size != canary_schedule.get("batch_size")
                or args.grad_accum != canary_schedule.get("grad_accum")
                or args.batch_size * args.grad_accum != 512):
            raise ValueError("canary micro-batch geometry differs from pinned pending bundle")
        p2 = canary_bundle["p2"]
        canary_store = open_production_p2(root=canary_path.parent / p2["root"], tokenizer=tokenizer_file,
            store=canary_path.parent / p2["store"]["path"], store_sha256=p2["store"]["sha256"],
            audit=canary_path.parent / p2["audit"]["path"], audit_sha256=p2["audit"]["sha256"])
        if args.arch_file is None or hashlib.sha256(args.arch_file.read_bytes()).hexdigest() != canary_bundle["architecture"]["sha256"]:
            raise ValueError("canary architecture differs from bundle")
        print("[CANARY] GENERAL-ONLY DIAGNOSTIC; NOT PRODUCTION ADMISSION", flush=True)
    elif args.g2b_general_canary_stop_at is not None:
        ap.error("canary stop requires canary bundle")
    if production and (fixture or not args.g2b_production_bundle or not args.g2b_production_bundle_sha):
        ap.error("G2-B production requires a bundle and SHA, without fixture options")
    if (args.g2b_branch_bundle is not None or args.g2b_branch_bundle_sha is not None) and (
            not production or not args.g2b_branch_bundle or not args.g2b_branch_bundle_sha):
        ap.error("G2-B branch bundle and SHA require a production bundle")
    sft = args.g2b_sft_from is not None or args.g2b_sft_from_sha is not None
    if sft and (not production or not args.g2b_sft_from or not args.g2b_sft_from_sha
                or not args.g2b_branch_bundle or not args.g2b_branch_bundle_sha):
        ap.error("G2-B SFT requires the pinned main checkpoint, production and branch bundles")
    if production:
        if (is_distributed or not args.no_persona_eval or args.mix != "general=1"
                or args.v2_corpus_root is not None or args.window_replay is not None
                or args.kd_cache is not None or args.val_record is not None or args.kd_record is not None
                or args.accum_ramp is not None or args.reset_optimizer or args.rewarm_steps != 0):
            ap.error("G2-B production requires single-process original DEV, no legacy replay, KD or optimizer reset")
        from experiments.g2b_sft_design.production_replay import load_bundle
        production_binding = load_bundle(args.g2b_production_bundle, args.g2b_production_bundle_sha, tokenizer_file)
        branch_binding = None
        if args.g2b_branch_bundle is not None:
            from experiments.g2b_sft_design.production_replay import load_branch_bundle
            branch_binding = load_branch_bundle(args.g2b_branch_bundle, args.g2b_branch_bundle_sha, production_binding)
        scaled = branch_binding.get("scaled_sft") if branch_binding is not None else None
        if scaled is not None and scaled["seed"] != args.seed:
            raise ValueError("G2-B scaled branch seed differs")
        validate_g2b_production_schedule(args, ap, production_binding["schedule"]["seeds"], production_binding["schedule"], scaled["plan"] if sft and scaled is not None else None)
        if sft and scaled is not None:
            # The final boundary is saved as final.pt; preserve all others even
            # when periodic-checkpoint pruning is enabled.
            bound = scaled["checkpoint_selection"]["sft_updates"]
            args.extra_ckpt_steps = tuple(sorted(set(args.extra_ckpt_steps) | {n for n in bound if n < args.steps}))
        if sft:
            from experiments.g2b_sft_design.admitted_cpu_canary import sha as file_sha
            from experiments.g2b_sft_design.source_catalog import _check_sha
            _check_sha(args.g2b_sft_from_sha)
            if file_sha(args.g2b_sft_from) != args.g2b_sft_from_sha:
                raise ValueError("G2-B SFT main checkpoint hash mismatch")
            if args.g2b_sft_from.resolve() == (save / "latest.pt").resolve():
                raise ValueError("G2-B SFT needs a separate save directory")
    if not fixture and (args.g2b_cpu_fixture_p2_original_dev or args.g2b_cpu_fixture_decay is not None or args.g2b_cpu_fixture_decay_sha is not None
                        or args.g2b_cpu_fixture_resume_branch or args.g2b_cpu_fixture_chat_store is not None
                        or args.g2b_cpu_fixture_chat_store_sha is not None
                        or args.g2b_cpu_fixture_decay_chat_store is not None
                        or args.g2b_cpu_fixture_decay_chat_store_sha is not None
                        or args.g2b_cpu_fixture_dev_catalog is not None
                        or args.g2b_cpu_fixture_dev_catalog_sha is not None
                        or args.g2b_cpu_fixture_admitted_dev_root is not None
                        or args.g2b_cpu_fixture_admitted_receipt_sha is not None
                        or args.g2b_cpu_fixture_p2_store is not None
                        or args.g2b_cpu_fixture_p2_store_sha is not None
                        or args.g2b_cpu_fixture_p2_receipt is not None
                        or args.g2b_cpu_fixture_p2_receipt_sha is not None):
        ap.error("G2-B fixture decay and branch options require fixture manifests")
    if fixture:
        if not all(fixture_options):
            ap.error("all G2-B CPU fixture manifest and SHA options are required together")
        if bool(args.g2b_cpu_fixture_decay) != bool(args.g2b_cpu_fixture_decay_sha):
            ap.error("G2-B CPU fixture decay manifest and SHA must be supplied together")
        if bool(args.g2b_cpu_fixture_chat_store) != bool(args.g2b_cpu_fixture_chat_store_sha):
            ap.error("G2-B CPU fixture chat store and SHA must be supplied together")
        if bool(args.g2b_cpu_fixture_decay_chat_store) != bool(args.g2b_cpu_fixture_decay_chat_store_sha):
            ap.error("G2-B CPU fixture decay chat store and SHA must be supplied together")
        if bool(args.g2b_cpu_fixture_dev_catalog) != bool(args.g2b_cpu_fixture_dev_catalog_sha):
            ap.error("G2-B CPU fixture DEV catalog and SHA must be supplied together")
        if bool(args.g2b_cpu_fixture_admitted_dev_root) != bool(args.g2b_cpu_fixture_admitted_receipt_sha):
            ap.error("G2-B CPU fixture admitted DEV root and receipt SHA must be supplied together")
        if args.g2b_cpu_fixture_admitted_dev_root and args.g2b_cpu_fixture_dev_catalog:
            ap.error("choose one G2-B CPU fixture DEV source")
        p2_options = (args.g2b_cpu_fixture_p2_store, args.g2b_cpu_fixture_p2_store_sha,
                      args.g2b_cpu_fixture_p2_receipt, args.g2b_cpu_fixture_p2_receipt_sha)
        if any(p2_options) and not all(p2_options):
            ap.error("all P2 CPU fixture store and receipt options are required together")
        if args.g2b_cpu_fixture_p2_original_dev and not all(p2_options):
            ap.error("original P2 DEV requires the pinned P2 store and receipt")
        if all(p2_options) and (args.g2b_cpu_fixture_decay or args.g2b_cpu_fixture_chat_store
                                or not args.g2b_cpu_fixture_admitted_dev_root):
            ap.error("P2 CPU fixture requires original DEV and supports only synthetic chat in the stable phase")
        if args.g2b_cpu_fixture_decay_chat_store and (not args.g2b_cpu_fixture_chat_store
                                                       or not args.g2b_cpu_fixture_decay):
            ap.error("G2-B CPU fixture decay chat store requires the initial store and decay manifest")
        if (device.type != "cpu" or is_distributed or args.steps > 100 or args.steps < 1
                or not args.no_persona_eval or args.mix != "general=1"
                or args.v2_corpus_root is not None or args.window_replay is not None
                or args.kd_cache is not None or args.val_record is not None or args.kd_record is not None
                or args.accum_ramp is not None or args.reset_optimizer or args.rewarm_steps != 0
                or args.g2b_cpu_fixture_branch_step < 1 or args.g2b_cpu_fixture_unique_target < 1):
            ap.error("G2-B fixture is CPU-only, single-process, at most 100 steps, and requires --no-persona-eval --mix general=1 without legacy replay, KD, or resume rewarming")
        if hashlib.sha256(tokenizer_file.read_bytes()).hexdigest() != args.g2b_cpu_fixture_tokenizer_sha:
            raise ValueError("G2-B fixture tokenizer SHA mismatch")
    if tokenizer_file.exists():
        from tokenizers import Tokenizer
        is_g2b_tokenizer = Tokenizer.from_file(str(tokenizer_file)).token_to_id("<|t64_bos|>") is not None
        replay_binding = args.g2b_window_replay_sha is not None
        if replay_binding:
            if (not is_g2b_tokenizer or args.window_replay is None or is_distributed or fixture or production or canary
                    or sft or args.g2b_branch_bundle is not None or args.g2b_branch_bundle_sha is not None
                    or args.g2b_general_canary_stop_at is not None or args.kd_record is not None or args.val_record is not None):
                ap.error("G2-B replay binding requires single-process G2-B window replay without production, canary, fixture, SFT, branch or record modes")
            from experiments.g2b_sft_design.g2b_window_replay_binding import verify
            verify(args.window_replay, args.g2b_window_replay_sha, tokenizer_file, args.arch_file,
                   batch_size=args.batch_size, seq_len=args.seq_len, grad_accum=args.grad_accum)
            print("[G2-B REPLAY] SHA-bound UNCLEAN diagnostic; not production admission", flush=True)
        if args.e3v2_spec is not None:
            if (not is_g2b_tokenizer or not args.e3v2_spec_sha or not args.e3v2_arm or (not args.no_resume and not args.e3v2_resume)
                    or not args.no_persona_eval or args.mix != "general=1" or is_distributed
                    or fixture or production or canary or replay_binding or sft
                    or args.v2_corpus_root is not None or args.accum_ramp is not None
                    or args.kd_cache is not None or args.window_replay is not None):
                ap.error("E3 v2 requires a SHA-bound single-process fresh run with --no-resume --no-persona-eval --mix general=1")
        if args.g2b_diagnostic_screen:
            if (not is_g2b_tokenizer or not args.no_persona_eval or args.mix != "fineweb=1" or is_distributed or fixture or production
                    or canary or replay_binding or sft or args.e3v2_spec is not None or args.g2b_branch_bundle is not None
                    or not (args.data_dir / "export_manifest.json").is_file() or not (args.data_dir / "val.bin").is_file()):
                ap.error("--g2b-diagnostic-screen needs a G2-B tokenizer, a token-only export in --data-dir, --no-persona-eval --mix fineweb=1 (the token-only export), and no production/canary/fixture/replay/SFT/E3 mode")
            print("[G2-B SCREEN] unbound diagnostic run; not production admission", flush=True)
        elif is_g2b_tokenizer and not fixture and not production and not canary and not replay_binding and args.e3v2_spec is None:
            raise RuntimeError("G2-B missing stable-chat admission binding; production replay, DEV and resume path is not yet wired; refusing training")
        if (fixture or production or canary) and not is_g2b_tokenizer:
            raise ValueError("G2-B CPU fixture requires the G2-B tokenizer ABI")
    if args.g2b_window_replay_sha is not None and not tokenizer_file.exists():
        ap.error("G2-B replay binding requires an existing G2-B tokenizer")
    tokenizer = _LightTokenizer(tokenizer_path) if args.no_persona_eval else load_tokenizer(str(tokenizer_path))
    runtime_vocab_size = len(tokenizer)
    runtime_max_seq_len = max(512, args.seq_len)
    arch_overrides, arch_provenance = resolve_arch_overrides(
        args.arch, args.arch_file, runtime_vocab_size, runtime_max_seq_len)
    if production:
        if (arch_provenance["source_kind"] != "file"
                or arch_provenance["design_sha256"] != production_binding["architecture_sha256"]):
            raise ValueError("G2-B architecture file differs from production bundle")
        validate_g2b_production_arch(arch_overrides, runtime_vocab_size)
    mix = {k: float(v) for k, v in (kv.split("=") for kv in args.mix.split(","))}
    if is_distributed and mix.get("persona", 0) > 0:
        ap.error("DDP persona mix requires bit-2-marked view data; the legacy synthetic persona source is not view-backed")
    fact_exposure_profile = None
    if args.fact_exposure_mult != 1.0:
        if args.v2_corpus_root is None:
            ap.error("--fact-exposure-mult requires --v2-corpus-root and a facts family in --mix")
        try:
            mix, fact_exposure_profile = apply_fact_exposure_multiplier(mix, args.fact_exposure_mult)
        except ValueError as exc:
            ap.error(str(exc))
        if is_main:
            print("[*] fact exposure shares: " + json.dumps(fact_exposure_profile, sort_keys=True), flush=True)
    extra = {}
    general_root_manifest_sha = None
    general_view_train_sha = None
    general_view_val_sha = None
    general_view_train_tokens = None
    general_root_locked_eval_fixture_sha = None
    if args.extra_corpus_root and args.v2_corpus_root is None:
        ap.error("--extra-corpus-root requires --v2-corpus-root")
    if args.v2_corpus_root is not None:
        extra = resolve_extra_roots(args.extra_corpus_root, tokenizer_path / "tokenizer.json")
        if args.general_root is not None:
            try:
                general_root_manifest_sha = verify_superset_root(
                    args.general_root, tokenizer_path / "tokenizer.json",
                    expected_locked_eval_fixture_sha256=LOCKED_EVAL_FIXTURE_SHA256)
                general_root_locked_eval_fixture_sha = LOCKED_EVAL_FIXTURE_SHA256
                general_view_train_sha = sha256(args.general_view_train)
                general_view_val_sha = sha256(args.general_view_val)
                train_receipt = args.general_view_train.with_name(
                    args.general_view_train.name.removesuffix("_doc_ordinals.npy") + "_receipt.json")
                view_receipt = json.loads(train_receipt.read_text(encoding="utf-8"))
                general_view_train_tokens = view_receipt.get("selected_token_count")
                if isinstance(general_view_train_tokens, bool) or not isinstance(general_view_train_tokens, int) or general_view_train_tokens <= 0:
                    raise ValueError("train general view receipt lacks a positive selected_token_count")
            except Exception as exc:
                ap.error("invalid general superset root or train view: " + str(exc))
        if any(k not in ("general", "stories", "reasoning", "dialogue") and k not in extra for k in mix):
            ap.error("English/facts curriculum excludes programming, technical, retro-reference, and instruction sources")
        fam_cap = {k: float(v) for k, v in (kv.split("=") for kv in args.family_max_exposure.split(",") if kv)}
        if set(fam_cap) - set(mix):
            ap.error("--family-max-exposure names a family not in --mix")
        receipt_sha = verify_compiled_v2(args.v2_corpus_root, tokenizer_path / "tokenizer.json")
        exclusions, pinned_manifest = load_locked_eval_exclusions(
            args.locked_eval_audit_root, args.locked_eval_arm, args.locked_eval_recipe)
        exclusions = sampler_exclusions_for_general_root(exclusions, args.general_root)
        if sha256(args.v2_corpus_root / "build_manifest.json") != pinned_manifest:
            ap.error("v2 corpus manifest does not match the arm pinned by the locked-eval audit")
        if args.policy_exclusion_list is not None:
            from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import merge_policy_exclusions
            if not args.policy_exclusion_sha256:
                ap.error("--policy-exclusion-list requires --policy-exclusion-sha256")
            exclusions = merge_policy_exclusions(exclusions, args.policy_exclusion_list, args.policy_exclusion_sha256, pinned_manifest)
            if mix.get("reasoning", 0) > 0:
                ap.error("refined_v3 policy view forbids the reasoning (FineMath) family")
        corpus = json.loads((args.v2_corpus_root / "build_manifest.json").read_text())
        if any(mix.get(k, 0) > 0 for k in ("general", "stories", "reasoning")) and not corpus.get("programming_document_quarantine_sha256"):
            ap.error("v2 pretraining requires SHA-pinned programming-content quarantine")
        if mix.get("dialogue", 0) > 0 and not corpus.get("programming_dialogue_quarantine", False):
            ap.error("v2 SFT requires a code-scrubbed dialogue corpus")
        if any(mix.get(k, 0) > 0 for k in ("dialogue", "instruction")) and not corpus.get("external_test_disjointness_screened", False):
            ap.error("v2 SFT requires separately certified external-test disjointness; use the prefiltered existing-SFT coordinator instead")
        total_weight = sum(max(0.0, weight) for weight in mix.values())
        if total_weight <= 0:ap.error("v2 family mixture must have positive weight")
        for family, weight in mix.items():
            if weight <= 0:continue
            capacity = (general_view_train_tokens if family == "general" and general_view_train_tokens is not None else
                        (extra[family][1] if family in extra else corpus)["token_counts"].get(f"{family}:train", 0))
            exposure = (args.steps * args.batch_size * args.seq_len * args.grad_accum * world_size * weight / total_weight)
            limit = fam_cap.get(family, 5.0 if family == "dialogue" else args.max_exposure)
            if is_main:
                print(f"[*] v2 family {family}: weight {weight / total_weight:.3f}, ~{exposure / max(1, capacity):.2f} epochs "
                      f"of {capacity:,} train tokens (cap {limit})", flush=True)
            if not capacity or exposure > limit * capacity:
                ap.error(f"v2 {family} capacity {capacity:,} tokens would be exposed ~{exposure/max(1,capacity):.1f}x; choose fewer steps or a larger corpus")
        contract = {"v2_compiled_sha256": receipt_sha, "mix": mix, "seq_len": args.seq_len,
                    "tokenizer_sha256": sha256(tokenizer_path / "tokenizer.json")}
        if args.qat_bits != 4:
            contract["qat_bits"] = args.qat_bits
        if args.lr_schedule == "wsd":
            contract["lr_schedule"] = args.lr_schedule
            contract["wsd_cooldown_frac"] = args.wsd_cooldown_frac
        if args.fact_exposure_mult != 1.0:
            contract["fact_exposure_mult"] = args.fact_exposure_mult
        if args.policy_exclusion_list is not None:  # only present for the refined_v3 view: default contracts unchanged
            contract["policy_exclusion_list_sha256"] = args.policy_exclusion_sha256
        if extra:  # only present when extra roots are used, so default contracts (and resumes) are unchanged
            contract["extra_corpus_receipts"] = {f: extra[f][2] for f in sorted(extra)}
        if general_root_manifest_sha is not None:
            contract["general_root_manifest_sha256"] = general_root_manifest_sha
            contract["general_view_train_index_sha256"] = general_view_train_sha
            contract["general_view_val_index_sha256"] = general_view_val_sha
        receipt = save / "v2_training_contract.json"
        if receipt.exists():
            if json.loads(receipt.read_text()) != contract:
                raise ValueError("v2 data or schedule changed during checkpoint resume")
        elif any(save.iterdir()):
            raise FileExistsError("refusing v2 training in a nonempty unpinned save directory")
        elif is_main:
            receipt.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
        if is_distributed:
            torch.distributed.barrier()
        if not receipt.exists() or json.loads(receipt.read_text()) != contract:
            raise ValueError("rank-zero v2 training contract write did not complete")

    persona_bin = save / "train_persona.bin"
    if mix.get("persona", 0) > 0 and not persona_bin.exists():
        if is_main:
            n = build_persona_bin(persona_bin, tokenizer, args.persona_pairs)
            print(f"[*] Built persona corpus {persona_bin} ({n:,} tokens)")
        if is_distributed:
            torch.distributed.barrier()
        if not persona_bin.exists():
            raise RuntimeError("rank-zero persona corpus build did not complete")

    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    if args.qat_scale == "q15" and args.qat_bits != 4:
        raise ValueError("--qat-scale q15 requires --qat-bits 4 (CDB3 INT4 ABI)")
    apply_qat_bits(args.qat_bits)
    cfg = T64CSConfig(vocab_size=runtime_vocab_size, max_seq_len=runtime_max_seq_len, **arch_overrides)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    model = T64CSHybrid(cfg).to(device)
    model.set_qat_scale(args.qat_scale)
    model.device_telemetry = bool(args.device_telemetry)
    model.moe_telemetry_log_only = bool(args.moe_telemetry_log_only or args.s2_no_sync)
    model.s2_no_sync = bool(args.s2_no_sync)
    if model.engram is not None and hasattr(model.engram, "device_telemetry"):
        model.engram.device_telemetry = bool(args.device_telemetry)
    model.moe_dispatch = args.moe_dispatch
    for block in model.blocks:
        if block.experts is not None:
            block.experts.dispatch_mode = args.moe_dispatch
    ddp_model = None
    ddp_find_unused = bool(args.ddp_find_unused_parameters or cfg.loops_train_range is not None or cfg.train_loops_min > 0)
    if is_distributed:
        ddp_model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            output_device=device.index if device.type == "cuda" else None,
            bucket_cap_mb=args.ddp_bucket_cap_mb,
            find_unused_parameters=ddp_find_unused,
            gradient_as_bucket_view=not args.ddp_no_gradient_as_bucket_view,
        )
        if args.ddp_grad_compression == "bf16":
            from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
            ddp_model.register_comm_hook(torch.distributed.group.WORLD, bf16_compress_hook)
        if is_main:
            print(f"[*] DDP: backend={dist_ctx['backend']} world={world_size} "
                  f"bucket_cap_mb={args.ddp_bucket_cap_mb:g} "
                  f"gradient_as_bucket_view={not args.ddp_no_gradient_as_bucket_view} "
                  f"grad_compression={args.ddp_grad_compression}", flush=True)
    if args.jit_eltwise:
        from experiments.t64_quality import eltwise_jit
        eltwise_jit.enable(args.jit_eltwise)
    active_opt_flags: List[str] = [f.strip() for f in args.opt_flags.split(",") if f.strip()]
    if args.defer_telemetry:
        active_opt_flags.append("defer_telemetry")
    if args.moe_telemetry_log_only:
        active_opt_flags.append("moe_telemetry_log_only")
    if args.s2_no_sync:
        active_opt_flags.append("s2_no_sync")
    if args.sdpa_backend != "auto":
        active_opt_flags.append(f"sdpa_{args.sdpa_backend}")
    if args.sdpa_enable_gqa:
        active_opt_flags.append("sdpa_enable_gqa")
    if args.fused_ce != "off":
        ce_map = {"bf16": "fused_ce_bf16", "chunked": "fused_ce_chunked", "triton": "fused_ce_triton",
                  "liger": "liger_flce", "cce": "cut_ce"}
        active_opt_flags.append(ce_map[args.fused_ce])
    if args.moe_fast != "off":
        moe_map = {"compact": "moe_fast_compact", "grouped_mm": "moe_grouped_mm", "triton": "moe_triton"}
        active_opt_flags.append(moe_map[args.moe_fast])
    if args.qat_fast:
        active_opt_flags.append("qat_fast")
    if args.qat_loop_cache:
        active_opt_flags.append("qat_loop_cache")
    if args.engram_fast:
        active_opt_flags.append("engram_fast")
    if args.engram_sparse_adam:
        active_opt_flags.append("engram_sparse_adam")
    for name in ("engram_defer_scatter", "engram_vector_hash", "engram_pack_projections", "pinned_prefetch"):
        if getattr(args, name):
            active_opt_flags.append(name)
    if is_distributed and "pinned_prefetch" in active_opt_flags:
        raise ValueError("pinned_prefetch currently requires single-process training")
    if args.pack_projections:
        active_opt_flags.append("pack_projections")
    if args.adamw_capturable:
        active_opt_flags.append("adamw_capturable")
    opt_ctx: Dict[str, Any] = {}
    if active_opt_flags:
        from experiments.t64_quality import kernel_optimizations as kopt
        opt_ctx = kopt.apply_optimizations(model, cfg, active_opt_flags, device=device, compile_mode=args.compile)
    g3_qat_context = None
    g3_rope_sha = None
    if args.g3_cuda_qat_export is not None:
        if device.type != "cuda" or is_distributed or args.qat_scale != "q15" or args.qat_bits != 4:
            raise ValueError("G3 CUDA QAT requires single-process CUDA and INT4 Q15")
        if args.moe_dispatch != "static" or args.kd_head_chunk_size or args.jit_eltwise:
            raise ValueError("G3 CUDA QAT requires static MoE and no chunked KD or JIT elementwise")
        unsafe = set(active_opt_flags) - {"defer_telemetry", "moe_telemetry_log_only", "s2_no_sync", "pinned_prefetch"}
        if unsafe:
            raise ValueError("G3 CUDA QAT incompatible optimizations: " + ", ".join(sorted(unsafe)))
        g3_rope_sha = hashlib.sha256((args.g3_cuda_qat_export / "x5_resident.bin").read_bytes()).hexdigest()
        if g3_rope_sha != args.g3_cuda_qat_rope_sha256:
            raise ValueError("G3 resident RoPE SHA mismatch")
        from codesign.numerics_v1.g3_cuda_qat import g3_cuda_qat
        g3_qat_context = g3_cuda_qat(model, args.g3_cuda_qat_export)
        g3_qat_context.__enter__()
        model._g3_cuda_qat = True
    elif args.g3_cuda_qat_rope_sha256 is not None:
        raise ValueError("G3 resident SHA requires --g3-cuda-qat-export")
    fwd_model = None
    if args.compile == "block":
        model.enable_compile_block()
    elif args.compile == "model":
        compile_options = {}
        if args.compile_fullgraph:
            compile_options["fullgraph"] = True
        if args.compile_dynamic == "off":
            compile_options["dynamic"] = False
        if args.compile_mode:
            compile_options["mode"] = args.compile_mode
        compile_options["backend"] = _timed_inductor_backend
        fwd_model = torch.compile(model, **compile_options)
    groups = param_groups(model, args.weight_decay, args.engram_lr_mult)
    if "adamw_capturable" in active_opt_flags and args.optimizer == "adamw" and device.type == "cuda":
        opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True, capturable=True)
    else:
        opt = build_optimizer(args.optimizer, groups, args.lr, args.weight_decay, args.muon_lr_mult, device.type == "cuda")
    for name,g in zip(("decay_2d","decay_other","no_decay","engram") if args.optimizer != "adamw" else ("decay","no_decay","engram"),opt.param_groups):
        print(f"[*] optimizer_group={name} params={sum(p.numel() for p in g['params'])} tensors={len(g['params'])}",flush=True)
    matrix_groups = opt.param_groups[:1] if args.optimizer != "adamw" else []
    adam_groups = opt.param_groups[1:] if args.optimizer != "adamw" else opt.param_groups
    print(f"[*] optimizer={args.optimizer} matrix_params={sum(p.numel() for g in matrix_groups for p in g['params'])} matrix_tensors={sum(len(g['params']) for g in matrix_groups)} adamw_params={sum(p.numel() for g in adam_groups for p in g['params'])} adamw_tensors={sum(len(g['params']) for g in adam_groups)}",flush=True)
    left_ctx_len = max(2, max(cfg.engram_v2.get("orders", (2, 3))) - 1) if cfg.engram_v2 else 2
    if canary:
        from experiments.g2b_sft_design.general_canary_replay import GeneralCanaryReplay
        sampler = GeneralCanaryReplay(canary_store, canary_path.parent / p2["root"], tokenizer._t,
                                     args.seq_len, args.seed, left_ctx_len, args.g2b_general_canary_bundle_sha)
    elif production:
        from experiments.g2b_sft_design.production_replay import ProductionReplay
        from experiments.g2b_sft_design.boundaries import Boundaries
        sampler = ProductionReplay(production_binding, tokenizer._t, args.seq_len, seed=args.seed, left_len=left_ctx_len)
        # Source bytes were checked against the immutable compact snapshot; do
        # not retain stable chat records or packed token arrays in the trainer.
        production_binding = {**production_binding, "manifest": {k: v for k, v in production_binding["manifest"].items() if k != "records"}}
        fixture_boundaries = Boundaries(branch_step=production_binding["schedule"]["branch_step"],
                                        unique_target=production_binding["schedule"]["unique_target"])
    elif fixture:
        from experiments.g2b_sft_design.source_catalog import load_fixture_manifests
        from experiments.g2b_sft_design.mapped_fixture_replay import MappedFixtureReplay
        from experiments.g2b_sft_design.boundaries import Boundaries
        train_manifest, dev_manifest = load_fixture_manifests(
            args.g2b_cpu_fixture_train, args.g2b_cpu_fixture_train_sha,
            args.g2b_cpu_fixture_dev, args.g2b_cpu_fixture_dev_sha)
        if train_manifest.get("fixture_kind") != dev_manifest.get("fixture_kind"):
            raise ValueError("G2-B CPU fixture TRAIN and DEV kinds differ")
        if train_manifest["phase"] not in {None, "stable"}:
            raise ValueError("initial G2-B CPU fixture manifest must be stable")
        decay_manifest = (load_fixture_manifests(args.g2b_cpu_fixture_decay, args.g2b_cpu_fixture_decay_sha,
                                                 args.g2b_cpu_fixture_dev, args.g2b_cpu_fixture_dev_sha)[0]
                          if args.g2b_cpu_fixture_decay is not None else None)
        if decay_manifest is not None and decay_manifest.get("fixture_kind") != train_manifest.get("fixture_kind"):
            raise ValueError("G2-B CPU fixture decay manifest kind differs")
        sampler_options = dict(seed=args.seed, left_len=left_ctx_len,
                               tokenizer_sha=args.g2b_cpu_fixture_tokenizer_sha)
        if args.g2b_cpu_fixture_p2_store is not None:
            from experiments.g2b_sft_design.p2_general_store import P2GeneralStore
            from experiments.g2b_sft_design.p2_mixed_fixture_replay import P2MixedFixtureReplay
            if train_manifest.get("fixture_kind") != "admitted_documents_synthetic_chat":
                raise ValueError("P2 store requires the mixed admitted-document CPU fixture")
            if hashlib.sha256(args.g2b_cpu_fixture_p2_receipt.read_bytes()).hexdigest() != args.g2b_cpu_fixture_p2_receipt_sha:
                raise ValueError("P2 receipt hash mismatch")
            p2_receipt = json.loads(args.g2b_cpu_fixture_p2_receipt.read_text())
            p2_store = P2GeneralStore(args.g2b_cpu_fixture_p2_store, args.g2b_cpu_fixture_p2_store_sha)
            fixture_dev_source = json.loads(args.g2b_cpu_fixture_dev.read_text())
            if (p2_receipt.get("schema") != "t64-p2-original-utf8-admission-v1"
                    or p2_receipt.get("status") != "UNCLEAN" or p2_receipt.get("admission_verdict") != "PASS"
                    or p2_store.metadata["receipt_sha256"] != args.g2b_cpu_fixture_p2_receipt_sha
                    or p2_store.metadata["tokenizer_sha256"] != args.g2b_cpu_fixture_tokenizer_sha
                    or p2_receipt.get("tokenizer_sha256") != args.g2b_cpu_fixture_tokenizer_sha
                    or p2_store.metadata["manifest_sha256"] != p2_receipt["output_files"]["TRAIN.jsonl"]["sha256"]
                    or fixture_dev_source["original_manifest_sha256"] != p2_receipt["output_files"]["DEV.jsonl"]["sha256"]):
                raise ValueError("P2 store, tokenizer, receipt or DEV binding differs")
            sampler = P2MixedFixtureReplay(train_manifest, dev_manifest, tokenizer._t, args.seq_len,
                                           store=p2_store, **sampler_options)
            decay_chat_store = None
        elif args.g2b_cpu_fixture_chat_store is not None:
            from experiments.g2b_sft_design.chat_token_store import ChatTokenStore
            from experiments.g2b_sft_design.stored_chat_fixture_replay import StoredChatFixtureReplay
            chat_store = ChatTokenStore(args.g2b_cpu_fixture_chat_store, args.g2b_cpu_fixture_chat_store_sha)
            sampler = StoredChatFixtureReplay(train_manifest, dev_manifest, tokenizer._t, args.seq_len,
                                              store=chat_store, **sampler_options)
            decay_chat_store = (ChatTokenStore(args.g2b_cpu_fixture_decay_chat_store,
                                               args.g2b_cpu_fixture_decay_chat_store_sha)
                                if args.g2b_cpu_fixture_decay_chat_store else None)
        else:
            sampler = MappedFixtureReplay(train_manifest, dev_manifest, tokenizer._t, args.seq_len,
                                          **sampler_options)
            decay_chat_store = None
        if args.g2b_cpu_fixture_dev_catalog:
            from experiments.g2b_sft_design.catalog_dev import CatalogDev
            catalog_dev = CatalogDev(args.g2b_cpu_fixture_dev_catalog, args.g2b_cpu_fixture_dev_catalog_sha,
                                     dev_manifest["manifest_sha256"], tokenizer._t, args.seq_len, left_ctx_len)
            sampler.val = catalog_dev.val
            sampler.val_batches = catalog_dev.val_batches
        elif args.g2b_cpu_fixture_admitted_dev_root:
            from experiments.g2b_sft_design.admitted_dev import AdmittedDev
            if train_manifest.get("fixture_kind") != "admitted_documents_synthetic_chat":
                raise ValueError("admitted DEV requires the mixed admitted-document CPU fixture")
            dev_source = json.loads(args.g2b_cpu_fixture_dev.read_text())
            train_source = json.loads(args.g2b_cpu_fixture_train.read_text())
            if args.g2b_cpu_fixture_p2_original_dev:
                from experiments.g2b_sft_design.p2_admitted_dev import P2AdmittedDev
                if (args.g2b_cpu_fixture_admitted_receipt_sha != args.g2b_cpu_fixture_p2_receipt_sha
                        or args.g2b_cpu_fixture_admitted_dev_root.resolve() != args.g2b_cpu_fixture_p2_receipt.resolve().parent
                        or dev_source["original_manifest_sha256"] != p2_receipt["output_files"]["DEV.jsonl"]["sha256"]):
                    raise ValueError("original P2 DEV must bind the P2 store receipt and DEV manifest")
                admitted_dev = P2AdmittedDev(args.g2b_cpu_fixture_admitted_dev_root,
                                             args.g2b_cpu_fixture_p2_receipt_sha,
                                             args.g2b_cpu_fixture_tokenizer_sha, tokenizer._t,
                                             args.seq_len, left_ctx_len)
                sampler.g2b_p2_dev = admitted_dev
            else:
                if any(source.get("original_receipt_sha256") != args.g2b_cpu_fixture_admitted_receipt_sha
                       for source in (train_source, dev_source)):
                    raise ValueError("mixed fixture and admitted DEV receipt differ")
                admitted_dev = AdmittedDev(args.g2b_cpu_fixture_admitted_dev_root,
                                           args.g2b_cpu_fixture_admitted_receipt_sha,
                                           dev_source["original_manifest_sha256"], tokenizer._t,
                                           args.seq_len, left_ctx_len)
            sampler.val = admitted_dev.val
            sampler.val_batches = admitted_dev.val_batches
        fixture_boundaries = Boundaries(branch_step=args.g2b_cpu_fixture_branch_step,
                                        unique_target=args.g2b_cpu_fixture_unique_target)
    elif args.e3v2_spec is not None:
        from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.paired_sampler import PairedSampler
        sampler = PairedSampler(args.e3v2_spec, args.e3v2_spec_sha, args.e3v2_arm, tokenizer_file, args.arch_file,
                                args.batch_size, args.grad_accum, args.seq_len, args.seed,
                                prefetch=args.e3v2_prefetch, planned_steps=args.steps,
                                global_target_ce=args.e3v2_global_target_ce, resumable=args.e3v2_resume)
    elif args.window_replay is not None:
        if args.v2_corpus_root is not None or is_distributed:
            ap.error("--window-replay is corpus-free and single-process: omit --v2-corpus-root and DDP")
        sampler = ReplaySampler(args.window_replay, args.batch_size)
        if args.g2b_window_replay_sha is not None:
            replay_meta = json.loads((args.window_replay / "record_meta.json").read_text())
            if (replay_meta.get("seed") != args.seed or sampler.xs.shape[2] != args.seq_len
                    or args.steps * args.grad_accum > len(sampler.xs)):
                raise ValueError("bound replay seed, sequence length or planned steps mismatch")
    elif args.v2_corpus_root is not None:
        family_roots = {f: v[0] for f, v in extra.items()}
        if args.general_root is not None:
            family_roots["general"] = args.general_root
        view_indices_train = ({"general": args.general_view_train} if args.general_root is not None else None)
        view_indices_val = ({"general": args.general_view_val} if args.general_root is not None else None)
        sampler = V2TrainerSamplerAdapter(args.v2_corpus_root, args.seq_len, mix,
                                         tokenizer.eos_token_id, len(tokenizer), args.seed,
                                         exclusions=exclusions,
                                         family_roots=family_roots or None,
                                         view_indices_train=view_indices_train,
                                         view_indices_val=view_indices_val,
                                         training_order_path=args.training_order_file,
                                         **({"left_ctx_len": left_ctx_len} if left_ctx_len != 2 else {}))
        excluded_docs = {f"{sp}:{fam}": st["documents_excluded"] for sp, d in sampler.exclusion_stats.items() for fam, st in d.items()}
        if is_main:
            print(f"[*] Locked-eval exclusion: {sum(excluded_docs.values())} documents excluded {excluded_docs}", flush=True)
    else:
        sampler = MixtureSampler(args.data_dir, persona_bin, mix, args.seq_len,
                                 tokenizer.eos_token_id, args.seed,
                                 vocab_size=len(tokenizer),
                                 data_format=args.data_format)
    if args.no_persona_eval:
        eval_items, seen = None, set()
    else:
        eval_items = load_eval_set(REPO_ROOT / "persona/retro_persona_eval_set.json")
        seen = seen_item_ids(eval_items, load_synth_pool())

    n_params = sum(p.numel() for p in model.parameters())
    fp = footprint_report(cfg)
    meta_args = vars(args).copy()
    if not args.kv_only_qat:
        meta_args.pop("kv_only_qat")
    if args.general_root is None:
        for key in ("general_root", "general_view_train", "general_view_val"):
            meta_args.pop(key, None)
    if not args.extra_ckpt_steps:
        meta_args.pop("extra_ckpt_steps", None)
    if not is_distributed:
        for key in ("global_batch_tokens", "ddp_backend", "ddp_bucket_cap_mb",
                    "ddp_grad_compression", "ddp_no_gradient_as_bucket_view",
                    "ddp_find_unused_parameters"):
            meta_args.pop(key, None)
    if args.lr_schedule == "cosine" and args.wsd_cooldown_frac == 0.10:
        # Preserve the argument manifest for historical default-cosine runs.
        meta_args.pop("lr_schedule")
        meta_args.pop("wsd_cooldown_frac")
    if args.fact_exposure_mult == 1.0:
        meta_args.pop("fact_exposure_mult")
    if args.accum_ramp is None:
        meta_args.pop("accum_ramp", None)
    for k_opt, d_opt in (
        ("opt_flags", ""), ("defer_telemetry", False), ("moe_telemetry_log_only", False),
        ("s2_no_sync", False), ("sdpa_backend", "auto"),
        ("sdpa_enable_gqa", False), ("fused_ce", "off"), ("moe_fast", "off"),
        ("qat_fast", False), ("qat_loop_cache", False), ("engram_fast", False),
        ("engram_sparse_adam", False), ("pack_projections", False), ("adamw_capturable", False),
        ("engram_defer_scatter", False), ("engram_vector_hash", False), ("engram_pack_projections", False), ("pinned_prefetch", False),
    ):
        if meta_args.get(k_opt) == d_opt:
            meta_args.pop(k_opt, None)
    if args.kd_head_chunk_size == 0:
        meta_args.pop("kd_head_chunk_size", None)
    run_meta = {
        "arch": T64CSHybrid.arch_name,
        "arch_config": json.loads(json.dumps(fp["config"])),
        "arch_provenance": arch_provenance,
        "kd_lambda_contract": kd_lambda_contract(args),
        "args": {k: str(v) for k, v in meta_args.items()},
        "params_total": n_params,
        "footprint": fp,
        "persona_seen_ids": sorted(seen),
        "locked_eval_exclusion": (sampler.exclusion_stats if args.v2_corpus_root is not None else None),
        "started": dt.datetime.now().astimezone().isoformat(),
    }
    if args.e3v2_spec is not None:
        run_meta["e3v2_tokenizer_identities"] = sampler.tokenizer_identities
        print("[E3V2 tokenizer identities] " + json.dumps(sampler.tokenizer_identities, sort_keys=True), flush=True)
    if sdpa_env is not None:
        run_meta["t64_sdpa_backend"] = sdpa_env
    if active_opt_flags:
        run_meta["active_opt_flags"] = sorted(set(active_opt_flags))
    if fact_exposure_profile is not None:
        run_meta["fact_exposure"] = fact_exposure_profile
    if general_root_manifest_sha is not None:
        run_meta["general_root_manifest_sha256"] = general_root_manifest_sha
        run_meta["general_root_locked_eval_fixture_sha256"] = general_root_locked_eval_fixture_sha
        run_meta["general_view_train_index_sha256"] = general_view_train_sha
        run_meta["general_view_val_index_sha256"] = general_view_val_sha
    if is_distributed:
        run_meta["distributed"] = {
            "backend": dist_ctx["backend"],
            "world_size": world_size,
            "global_batch_tokens": args.global_batch_tokens,
            "bucket_cap_mb": args.ddp_bucket_cap_mb,
            "gradient_as_bucket_view": not args.ddp_no_gradient_as_bucket_view,
            "find_unused_parameters": ddp_find_unused,
            "grad_compression": args.ddp_grad_compression,
            "sampler_schema": DDP_SAMPLER_SCHEMA,
        }
    if is_main:
        print(f"[*] T64-CS Hybrid: {n_params / 1e6:.1f}M params (incl. {fp['params']['engram_tables_sd'] / 1e6:.1f}M engram), "
              f"{fp['pi_stream']['bytes_per_token'] / 1e6:.2f} MB/token streamed, bus-bound {fp['pi_stream']['bus_bound_tok_s']:.2f} tok/s")

    start_step, tokens_seen = 0, 0
    nf_base = 0
    nf_cov_start = start_step  # first step the guard covers; moved back only by a checkpoint that was itself guarded
    nf_dev = torch.zeros((), device=device, dtype=torch.long)
    latest = save / "latest.pt"
    if (fixture or production or canary or replay_fork) and args.no_resume and any((save / name).exists() for name in
                                           ("latest.pt", "latest.pt.tmp", "latest.prev.pt",
                                            "g2b_fixture_branch.pt", "g2b_fixture_unique.pt", "g2b_production_branch.pt", "g2b_production_unique.pt")):
        raise RuntimeError("fixture checkpoints already exist; use a new save directory for a fresh run")
    e3_checkpoint_seen = args.e3v2_resume and any(q.exists() for q in
        (latest, latest.with_suffix(latest.suffix + ".tmp"), prev_generation_path(latest), corrupt_path(latest), save / "final.pt"))
    ck, resume_path = (None, None) if args.no_resume else load_resume_checkpoint(latest)
    if args.e3v2_resume and ck is None and e3_checkpoint_seen:
        raise RuntimeError("E3 v2 checkpoint exists but no resumable generation is readable")
    if not args.no_resume and ck is None and any(
            q.exists() for q in (latest, latest.with_suffix(latest.suffix + ".tmp"), prev_generation_path(latest))):
        raise RuntimeError(f"no readable checkpoint among {latest}, its .tmp and {prev_generation_path(latest)}: refusing to restart from step 0")
    main_to_sft = False
    if sft and ck is None:
        ck = torch.load(args.g2b_sft_from, map_location="cpu", weights_only=False)
        resume_path = args.g2b_sft_from
        main_to_sft = True
        if (ck.get("step") != production_binding["schedule"]["updates"]
                or ck.get("sampler_state", {}).get("phase") != "decay"
                or ck.get("qat_enabled") is not True or ck.get("g2b_sft_main_sha256") is not None):
            raise ValueError("G2-B SFT requires a complete QAT-enabled main checkpoint")
    main_to_replay = False
    if replay_fork and ck is None:
        ck = torch.load(args.g2b_replay_from, map_location="cpu", weights_only=False)
        resume_path = args.g2b_replay_from
        main_to_replay = True
        from experiments.g2b_sft_design.g2b_window_replay_binding import sha as replay_file_sha
        if (ck.get("g2b_replay_seed") != args.seed
                or ck.get("g2b_replay_tokenizer_sha256") != replay_file_sha(tokenizer_file)
                or not ck.get("g2b_replay_binding_sha256")
                or ck.get("g2b_replay_from_sha256") is not None
                or ck.get("g2b_replay_binding_sha256") == args.g2b_window_replay_sha
                or ck.get("step") != ck.get("g2b_replay_planned_steps", ck.get("g2b_replay_n_micro", 0) // args.grad_accum)
                or ck.get("sampler_state", {}).get("replay_idx") != ck.get("step", 0) * args.grad_accum
                or not ck.get("step")):
            raise ValueError("parent must be a complete, distinct bound replay with the same tokenizer")
    # All checkpoint sources, including forks, must honor the same mode. The
    # stock trainer deliberately does not offer mode-changing branches.
    from codesign.two_position_host.numerics import kv_only_qat as kv_qat
    kv_mode = kv_qat.resume_mode(ck, enabled=args.kv_only_qat)
    kv_binding = None
    if args.kv_only_qat:
        from codesign.numerics_v1 import shared_qat
        from experiments.t64_quality import model as model_source, t64cs_hybrid as hybrid_source
        def source_hash(module):
            return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        # Keep operational checkpoint/logging controls adjustable. All other
        # parsed options are pinned conservatively; paths are identities, not
        # hashes of the corpus bytes.
        operational = {"save_dir", "no_resume", "pause_file", "log_every", "val_every", "val_seqs",
                       "ckpt_every", "extra_ckpt_steps", "ckpt_at_tokens", "ckpt_every_minutes",
                       "latest_generations", "step_timing"}
        training_config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                           if k not in operational}
        kv_binding = {"hook_sha256": source_hash(kv_qat), "quantizer_sha256": source_hash(shared_qat),
                      "model_sha256": source_hash(model_source), "hybrid_sha256": source_hash(hybrid_source),
                      "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      "torch_version": str(torch.__version__), "training_config": training_config,
                      "arch_config": run_meta["arch_config"]}
        if ck is not None and ck.get("b_wza2_kv_qat_binding") != kv_binding:
            raise ValueError("checkpoint KV QAT implementation binding mismatch")
    elif ck is not None and "b_wza2_kv_qat_binding" in ck:
        raise ValueError("unexpected KV QAT binding on disabled checkpoint")
    if is_main and not args.e3v2_resume:
        (save / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    trajectory_rule = production_binding.get("trajectory") if production else None
    trajectory_state = {}
    if trajectory_rule is not None and ck is not None:
        from experiments.g2b_sft_design.trajectory import validate_state
        trajectory_state = ck.get("g2b_trajectory_state")
        validate_state(trajectory_state, ck["tokens_seen"])
    e3_contract = None
    if args.e3v2_resume:
        # Pin every parsed option other than the save directory and operational cadence.
        # Identical paths are required deliberately: the spec pins the data bytes.
        e3_contract = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                       if k not in {"save_dir", "e3v2_checkpoint_every", "pause_file", "kv_only_qat"}}
        e3_contract["active_opt_flags"] = sorted(active_opt_flags)
        e3_contract["tokenizer_identities"] = sampler.tokenizer_identities
    saved_kd_cache_state = None
    if ck is not None:
        if args.e3v2_resume:
            if ck.get("e3v2_resume_contract") != e3_contract:
                raise ValueError("E3 v2 checkpoint contract, spec, arm, seed or tokenizer identities differ")
            if ck.get("sampler_state", {}).get("cursor", {}).get("next_update") != ck.get("step"):
                raise ValueError("E3 v2 checkpoint step and sampler cursor differ")
            if not 0 <= ck["step"] <= args.steps or "python_rng" not in ck or "numpy_rng" not in ck:
                raise ValueError("invalid E3 v2 checkpoint progress or RNG state")
        saved_kd_cache_state = ck.get("kd_cache_state")
        if saved_kd_cache_state is not None and args.kd_cache is None:
            raise ValueError("cannot resume a sharded KD checkpoint without its cache")
        # Restore into the existing model/optimizer without a second GPU model.
        # Optimizer.load_state_dict moves its state to each parameter's device.
        saved_ddp = ck.get("distributed")
        if is_distributed:
            expected_ddp = ddp_checkpoint_contract(args, world_size, mix, tokenizer_path, run_meta["arch_config"])
            if saved_ddp != expected_ddp:
                raise ValueError("DDP checkpoint world/batch/seed/sampler/compression contract differs from this run")
        elif saved_ddp is not None:
            raise ValueError("refusing to resume a DDP checkpoint in the single-process path")
        if args.g2b_window_replay_sha is not None and not main_to_replay:
            # Older standalone replay checkpoints predate these fields. Preserve
            # their resume path, but never accept them as a fork parent.
            bound = ck.get("g2b_replay_binding_sha256") is not None
            if (not bound and replay_fork) or (bound and (
                    ck.get("g2b_replay_binding_sha256") != args.g2b_window_replay_sha
                    or ck.get("g2b_replay_from_sha256") != args.g2b_replay_from_sha
                    or ck.get("g2b_replay_seed") != args.seed
                    or ck.get("g2b_replay_planned_steps") != args.steps)):
                raise ValueError("diagnostic replay checkpoint binding or parent differs")
        saved_schedule = ck.get("lr_schedule", "cosine")
        saved_cooldown = ck.get("wsd_cooldown_frac", 0.10)
        if not (main_to_sft or main_to_replay) and (saved_schedule != args.lr_schedule or (args.lr_schedule == "wsd" and saved_cooldown != args.wsd_cooldown_frac)):
            raise ValueError("checkpoint LR schedule differs from requested run")
        if (fixture or production) and ck.get("qat_scale") != args.qat_scale:
            raise ValueError("fixture checkpoint QAT scale differs from requested run")
        if canary and (ck.get("g2b_general_canary_bundle_sha256") != args.g2b_general_canary_bundle_sha
                or ck.get("g2b_general_canary_update_contract") != g2b_fixture_update_contract(args, run_meta["arch_config"], active_opt_flags)):
            raise ValueError("general-only canary checkpoint contract differs")
        if fixture and ck.get("g2b_cpu_fixture_update_contract") != g2b_fixture_update_contract(
                args, run_meta["arch_config"], active_opt_flags):
            raise ValueError("fixture checkpoint update contract differs from requested run")
        if production:
            expected_contract = g2b_fixture_update_contract(args, run_meta["arch_config"], active_opt_flags)
            saved_contract = ck.get("g2b_production_update_contract")
            if main_to_sft and isinstance(saved_contract, dict):
                main_schedule = production_binding["schedule"]
                if any(saved_contract.get(k) != main_schedule[v] for k, v in (
                        ("steps", "updates"), ("warmup", "warmup"), ("lr", "lr"),
                        ("wsd_cooldown_frac", "wsd_cooldown_frac"))):
                    raise ValueError("G2-B SFT main checkpoint schedule differs from frozen main")
                changing = {"steps", "warmup", "lr", "wsd_cooldown_frac"}
                saved_contract = {k: v for k, v in saved_contract.items() if k not in changing}
                expected_contract = {k: v for k, v in expected_contract.items() if k not in changing}
            if (ck.get("g2b_production_bundle_sha256") != args.g2b_production_bundle_sha
                    or saved_contract != expected_contract):
                raise ValueError("G2-B production checkpoint binding or update contract differs")
            if sft and not main_to_sft and (ck.get("g2b_sft_main_sha256") != args.g2b_sft_from_sha
                                            or ck.get("sampler_state", {}).get("phase") != "sft"
                                            or ck.get("qat_enabled") is not True):
                raise ValueError("G2-B SFT checkpoint origin, phase or QAT differs")
            if not sft and ck.get("g2b_sft_main_sha256") is not None:
                raise ValueError("G2-B main cannot resume an SFT checkpoint")
        if args.kd_cache is not None:
            saved_kd_contract = ck.get("kd_lambda_contract")
            expected_kd_contract = kd_lambda_contract(args)
            if saved_kd_contract is None:
                if args.kd_lambda_schedule != "constant":
                    raise ValueError("scheduled KD resume requires a checkpoint with a pinned KD lambda contract")
            elif saved_kd_contract != expected_kd_contract:
                raise ValueError("checkpoint KD lambda schedule/peak differs from requested run")
        assert ck.get("accum_ramp") == args.accum_ramp, "checkpoint --accum-ramp differs from requested run"
        saved_arch_provenance = ck.get("arch_provenance")
        if saved_arch_provenance is not None:
            for key in ("design_sha256", "runtime_override_sha256"):
                if saved_arch_provenance.get(key) != arch_provenance.get(key):
                    raise ValueError(f"checkpoint architecture {key} differs from requested design")
        elif args.arch_file is not None:
            raise ValueError("architecture-file resume requires a checkpoint pinned to its design and normalized override hashes")
        model.load_state_dict(ck["model_state_dict"], strict=True)
        if not args.reset_optimizer and not main_to_sft and not main_to_replay:
            opt.load_state_dict(ck["optimizer"])
        elif is_main:
            print("[*] fresh fork optimizer" if (main_to_sft or main_to_replay) else "[*] --reset-optimizer: optimizer state NOT restored from the checkpoint")
        if not is_distributed:
            if fixture and ("stored_chat" in ck["sampler_state"]) != (args.g2b_cpu_fixture_chat_store is not None):
                raise ValueError("fixture checkpoint chat store mode differs")
            if fixture and ck["sampler_state"]["phase"] == "decay":
                if decay_manifest is None:
                    raise ValueError("decay resume requires its pinned fixture manifest")
                if decay_chat_store is None:
                    sampler.transition("decay", decay_manifest, dev_manifest, tokenizer._t)
                else:
                    sampler.transition("decay", decay_manifest, dev_manifest, tokenizer._t, store=decay_chat_store)
            if production and ck["sampler_state"]["phase"] in ("decay", "sft"):
                if branch_binding is None or ck.get("g2b_branch_bundle_sha256") != branch_binding["sha256"]:
                    raise ValueError("G2-B decay resume requires the pinned decay and SFT branch bundle")
                if scaled is not None:
                    sampler.configure_scaled(scaled)
                limits = np.frombuffer(bytes.fromhex(scaled["decay_limits_hex"]), dtype=np.uint8).copy() if scaled is not None else None
                sampler.transition_decay(branch_binding["decay"], tokenizer._t, branch_binding["decay_store"], max_exposures=limits)
                if ck["sampler_state"]["phase"] == "sft":
                    sampler.transition_sft(branch_binding["sft"], tokenizer._t, branch_binding["sft_store"], ordered=scaled is not None)
            if not main_to_replay:
                sampler.set_state(ck["sampler_state"])
            if args.e3v2_resume and ck.get("qat_enabled"):
                model.enable_qat(True)
            if main_to_replay and ck.get("qat_enabled"):
                model.enable_qat(True)
            if main_to_sft:
                sampler.transition_sft(branch_binding["sft"], tokenizer._t, branch_binding["sft_store"], ordered=scaled is not None)
                model.enable_qat(True)
            if production:
                saved = ck.get("g2b_production_boundaries")
                if not isinstance(saved, dict):
                    raise ValueError("G2-B production checkpoint lacks boundaries")
                fixture_boundaries = Boundaries(**saved)
                if (fixture_boundaries.branch_step != production_binding["schedule"]["branch_step"]
                        or fixture_boundaries.unique_target != production_binding["schedule"]["unique_target"]
                        or fixture_boundaries.branch_saved != (True if sft else ck["step"] >= fixture_boundaries.branch_step)
                        or fixture_boundaries.milestone_saved != (sampler.ledger.unique_chat_labels >= fixture_boundaries.unique_target)):
                    raise ValueError("G2-B production checkpoint boundary mismatch")
                if fixture_boundaries.branch_saved and sampler.phase == "stable":
                    if branch_binding is None:
                        raise RuntimeError("G2-B branch held: pinned decay and SFT admission bundle required")
                    limits = None
                    if scaled is not None:
                        from experiments.g2b_sft_design.admitted_cpu_canary import sha as file_sha
                        from experiments.g2b_sft_design.chat_scaled_plan import plan_branch
                        if file_sha(resume_path) != scaled["hold_checkpoint_sha256"]:
                            raise ValueError("G2-B scaled branch hold checkpoint hash mismatch")
                        actual_plan, limits = plan_branch(sampler, branch_binding["sft"], branch_binding["sft_store"], branch_binding["decay_store"], tokenizer._t)
                        if actual_plan != scaled["plan"] or limits.tobytes().hex() != scaled["decay_limits_hex"]:
                            raise ValueError("G2-B scaled branch plan differs from restored hold")
                        sampler.configure_scaled(scaled)
                    sampler.transition_decay(branch_binding["decay"], tokenizer._t, branch_binding["decay_store"], max_exposures=limits)
                if device.type == "cuda":
                    if "cuda_rng" not in ck:
                        raise ValueError("G2-B production checkpoint lacks CUDA RNG")
                    torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), device)
            if fixture:
                saved_boundaries = ck.get("g2b_cpu_fixture_boundaries")
                if not isinstance(saved_boundaries, dict):
                    raise ValueError("fixture checkpoint lacks boundary state")
                fixture_boundaries = Boundaries(**saved_boundaries)
                if (fixture_boundaries.branch_step != args.g2b_cpu_fixture_branch_step
                        or fixture_boundaries.unique_target != args.g2b_cpu_fixture_unique_target):
                    raise ValueError("fixture boundary configuration changed on resume")
                if (sampler.ledger.unique_chat_labels >= fixture_boundaries.unique_target
                        and not fixture_boundaries.milestone_saved):
                    raise ValueError("fixture checkpoint reached unique milestone without recording it")
                if (sampler.ledger.unique_chat_labels < fixture_boundaries.unique_target
                        and fixture_boundaries.milestone_saved):
                    raise ValueError("fixture checkpoint recorded unique milestone before reaching it")
                if ck["step"] >= fixture_boundaries.branch_step and not fixture_boundaries.branch_saved:
                    raise ValueError("fixture checkpoint reached branch without recording the hold")
                if ck["step"] < fixture_boundaries.branch_step and fixture_boundaries.branch_saved:
                    raise ValueError("fixture checkpoint recorded branch hold before reaching it")
                if fixture_boundaries.branch_saved and not args.g2b_cpu_fixture_resume_branch:
                    raise RuntimeError("fixture branch is held; explicitly resume the CPU fixture")
                if fixture_boundaries.branch_saved and sampler.phase == "stable":
                    if decay_manifest is None:
                        raise ValueError("fixture branch resume requires its pinned decay manifest")
                    if decay_chat_store is None:
                        sampler.transition("decay", decay_manifest, dev_manifest, tokenizer._t)
                    else:
                        sampler.transition("decay", decay_manifest, dev_manifest, tokenizer._t, store=decay_chat_store)
            if args.e3v2_resume:
                np.random.set_state(ck["numpy_rng"])
                if device.type == "cuda":
                    if "cuda_rng" not in ck:
                        raise ValueError("E3 v2 checkpoint lacks CUDA RNG")
                    torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), device)
            if canary and device.type == "cuda":
                if "cuda_rng" not in ck:
                    raise ValueError("canary checkpoint lacks CUDA RNG")
                torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), device)
            torch.set_rng_state(ck["torch_rng"].cpu())
            if "python_rng" in ck:  # elastic-depth loop-count draws; absent in flat-depth and older checkpoints
                random.setstate(ck["python_rng"])
        start_step, tokens_seen = ((0, 0) if main_to_replay else
                                   (0 if main_to_sft else ck["step"], ck["tokens_seen"]))
        if ck.get("finite_guard", "off") != "off" and args.finite_guard != "off" and ck.get("finite_guard_start_step") is not None:
            nf_base = int(ck.get("nonfinite_total", 0))
            nf_cov_start = int(ck["finite_guard_start_step"])
        else:  # historical/unguarded checkpoint, or the guard is off now: the total does not cover the earlier history
            nf_cov_start = start_step
        if is_main:
            print(f"[*] Resumed from {resume_path} at step {start_step}")
        if ck.get("g3_cuda_qat_rope_sha256") is not None and ck["g3_cuda_qat_rope_sha256"] != g3_rope_sha:
            raise ValueError("G3 CUDA QAT resident binding changed on resume")
        del ck  # Release temporary model weights and any discarded optimizer state.
    if args.kv_only_qat:
        kv_context_stack.enter_context(kv_qat.kv_only_qat(model, mode=kv_mode))
    if is_main and args.e3v2_resume and not (save / "run_meta.json").exists():
        (save / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    if production and sft and scaled is not None and scaled["plan"]["status"] == "skipped":
        (save / "g2b_sft_skipped.json").write_text(json.dumps({
            "branch_bundle_sha256": branch_binding["sha256"],
            "main_checkpoint_sha256": args.g2b_sft_from_sha,
            "plan": scaled["plan"],
        }, indent=2) + "\n", encoding="utf-8")
        print("[*] G2-B chat-scaled SFT skipped: fewer than 16 full updates")
        return
    if production and branch_binding is not None:
        # All phase views are now validated and bound; retain only the frozen
        # bundle digest, not the source records, during training.
        branch_binding = {"sha256": branch_binding["sha256"]}
    pending_token_checkpoints = ([threshold for threshold in (args.ckpt_at_tokens or ())
                                  if threshold > tokens_seen])
    if is_main:
        print(f"[*] host memory after setup: {host_mem_gib()}", flush=True)

    def checkpoint_payload(step: int, with_opt: bool) -> Dict[str, Any]:
        d = {
            "step": step,
            "tokens_seen": tokens_seen,
            "arch": T64CSHybrid.arch_name,
            "arch_config": run_meta["arch_config"],
            "qat_enabled": model.qat_enabled,
            "qat_scale": args.qat_scale,
            "model_state_dict": model.state_dict(),
            "nonfinite_total": nf_base + int(nf_dev.item()),
            "finite_guard": args.finite_guard,
            "finite_guard_start_step": nf_cov_start if args.finite_guard != "off" else None,
        }
        if args.kv_only_qat:
            d = kv_mode.checkpoint(d)
            d["b_wza2_kv_qat_binding"] = kv_binding
        if g3_rope_sha is not None:
            d["g3_cuda_qat_rope_sha256"] = g3_rope_sha
        if args.e3v2_resume and with_opt:
            d["e3v2_resume_contract"] = e3_contract
            d["python_rng"] = random.getstate()
            d["numpy_rng"] = np.random.get_state()
            if device.type == "cuda":
                d["cuda_rng"] = torch.cuda.get_rng_state(device)
        if args.e3v2_spec is not None:
            from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.paired_sampler import sha as e3v2_sha
            d["g2b_replay_tokenizer_sha256"] = e3v2_sha(tokenizer_file)
            d["e3v2_spec_sha256"] = args.e3v2_spec_sha
            d["e3v2_arm"] = args.e3v2_arm
        if args.g2b_window_replay_sha is not None:
            from experiments.g2b_sft_design.g2b_window_replay_binding import sha as replay_file_sha
            d["g2b_replay_binding_sha256"] = args.g2b_window_replay_sha
            d["g2b_replay_tokenizer_sha256"] = replay_file_sha(tokenizer_file)
            d["g2b_replay_from_sha256"] = args.g2b_replay_from_sha
            d["g2b_replay_seed"] = args.seed
            d["g2b_replay_n_micro"] = len(sampler.xs)
            d["g2b_replay_planned_steps"] = args.steps
        if canary:
            d["g2b_general_canary_bundle_sha256"] = args.g2b_general_canary_bundle_sha
            d["g2b_general_canary_update_contract"] = g2b_fixture_update_contract(args, run_meta["arch_config"], active_opt_flags)
            if with_opt and device.type == "cuda":
                d["cuda_rng"] = torch.cuda.get_rng_state(device)
        if fixture:
            d["g2b_cpu_fixture_boundaries"] = vars(fixture_boundaries).copy()
            d["g2b_cpu_fixture_update_contract"] = g2b_fixture_update_contract(
                args, run_meta["arch_config"], active_opt_flags)
        if production:
            d["g2b_production_bundle_sha256"] = args.g2b_production_bundle_sha
            if trajectory_rule is not None:
                d["g2b_trajectory_state"] = dict(trajectory_state)
            if sampler.phase in ("decay", "sft"):
                d["g2b_branch_bundle_sha256"] = branch_binding["sha256"]
            if sft:
                d["g2b_sft_main_sha256"] = args.g2b_sft_from_sha
            d["g2b_production_boundaries"] = vars(fixture_boundaries).copy()
            d["g2b_production_update_contract"] = g2b_fixture_update_contract(args, run_meta["arch_config"], active_opt_flags)
            if with_opt and device.type == "cuda":
                d["cuda_rng"] = torch.cuda.get_rng_state(device)
        if args.kd_cache is not None:
            d["kd_lambda_contract"] = kd_lambda_contract(args)
            d.update(kd_evidence)
            if hasattr(kd_cache, "state_at"):
                d["kd_cache_state"] = kd_cache.state_at((step - kd_origin) * args.grad_accum)
                d["kd_cache_state"]["exclude_target_id"] = args.kd_exclude_target_id
        if args.arch_file is not None:
            d["arch_provenance"] = {
                "design_sha256": arch_provenance["design_sha256"],
                "runtime_override_sha256": arch_provenance["runtime_override_sha256"],
            }
        if is_distributed:
            d["distributed"] = ddp_checkpoint_contract(args, world_size, mix, tokenizer_path, run_meta["arch_config"])
        if args.qat_bits != 4:
            d["qat_bits"] = args.qat_bits
        if args.lr_schedule == "wsd":
            d["lr_schedule"] = args.lr_schedule
            d["wsd_cooldown_frac"] = args.wsd_cooldown_frac
        if args.accum_ramp is not None:
            d["accum_ramp"] = args.accum_ramp
        if with_opt:
            if is_distributed:
                d.update(optimizer=opt.state_dict(), torch_rng=torch.get_rng_state())
            else:
                # Preserve historical field order and serialization for the single-GPU checkpoint path.
                d.update(optimizer=opt.state_dict(), sampler_state=sampler.state(), torch_rng=torch.get_rng_state())
                if cfg.train_loops_min > 0 or cfg.loops_train_range is not None:
                    # Elastic depth draws its loop count from Python's random (t64cs_hybrid._loops); the DDP path reseeds
                    # it every step and micro-batch, the single-process path must carry it across a pause or kill.
                    d["python_rng"] = random.getstate()
        return d

    if args.val_record is not None:
        args.val_record.mkdir(parents=True, exist_ok=True)
        arrs = {}
        for name in sampler.val:
            parts = list(sampler.val_batches(name, args.val_seqs, 16, device))
            arrs[name + "_x"] = np.concatenate([p[0].cpu().numpy() for p in parts]).astype(np.int64)
            arrs[name + "_y"] = np.concatenate([p[1].cpu().numpy() for p in parts]).astype(np.int64)
            if parts[0][2] is not None:
                arrs[name + "_left"] = np.concatenate([p[2].cpu().numpy() for p in parts]).astype(np.int64)
        np.savez(args.val_record / "val.npz", **arrs)
        print(f"[+] val-record done: {sorted(sampler.val)} x {args.val_seqs} seqs in {args.val_record / 'val.npz'}")
        return
    if args.kd_record is not None:
        if is_distributed or accum_ramp is not None:
            raise ValueError("--kd-record needs a single-process run without --accum-ramp (it may resume: draws then start at the restored sampler state)")
        from experiments.t64_quality.kd_loss_v1 import micro_sha
        args.kd_record.mkdir(parents=True, exist_ok=True)
        n_micro = (args.steps - start_step) * args.grad_accum
        xs = np.lib.format.open_memmap(args.kd_record / "x.npy", mode="w+", dtype=np.uint16, shape=(n_micro, args.batch_size, args.seq_len))
        lens = np.zeros((n_micro, args.batch_size), dtype=np.uint16)
        shas = np.zeros((n_micro, 8), dtype=np.uint8)
        # 10-22: also record targets and left context so a corpus-free replay (cloud pod) can train the identical windows
        ys = np.lib.format.open_memmap(args.kd_record / "y.npy", mode="w+", dtype=np.uint16, shape=(n_micro, args.batch_size, args.seq_len))
        lefts = None
        for i in range(n_micro):
            x, y, left = sampler.batch(args.batch_size, device)
            xa = x.cpu().numpy().astype(np.uint16)
            ya = y.cpu().numpy()
            xs[i] = xa
            ys[i] = np.where(ya < 0, 65535, ya).astype(np.uint16)  # -100 mask -> uint16 sentinel
            if left is not None:
                la = left.cpu().numpy() if hasattr(left, "cpu") else np.asarray(left)
                if lefts is None:
                    lefts = np.lib.format.open_memmap(args.kd_record / "left.npy", mode="w+", dtype=np.uint16, shape=(n_micro, *la.shape))
                lefts[i] = la.astype(np.uint16)
            lens[i] = np.array([int(np.nonzero(r != -100)[0].max()) + 1 if (r != -100).any() else 0 for r in ya], dtype=np.uint16)
            shas[i] = np.frombuffer(micro_sha(xa), dtype=np.uint8)
            if (i + 1) % 2000 == 0:
                print(f"[kd-record] {i + 1}/{n_micro}", flush=True)
        xs.flush(); ys.flush()
        if lefts is not None:
            lefts.flush()
        np.save(args.kd_record / "y_len.npy", lens)
        np.save(args.kd_record / "sha.npy", shas)
        (args.kd_record / "record_meta.json").write_text(json.dumps({
            "n_micro": n_micro, "start_step": start_step, "B": args.batch_size, "S": args.seq_len, "steps": args.steps, "grad_accum": args.grad_accum,
            "seed": args.seed, "mix": mix,
            "v2_training_contract": json.loads((save / "v2_training_contract.json").read_text()) if (save / "v2_training_contract.json").exists() else None,
            "trainer_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=str(REPO_ROOT)).stdout.strip()}, indent=1))
        print(f"[+] kd-record done: {n_micro} micro-batches in {args.kd_record}")
        return
    kd_cache = None
    kd_evidence = {}
    if args.kd_cache is not None:
        if is_distributed or accum_ramp is not None:
            raise ValueError("--kd-cache needs a single-process run without --accum-ramp")
        from experiments.t64_quality.kd_loss_v1 import KDCache, kd_term
        if args.kd_cache.is_file():
            from experiments.t64_quality.kd_shards_v1 import KDShardCache
            kd_cache = KDShardCache(args.kd_cache, args.batch_size, args.seq_len)
            if hashlib.sha256((tokenizer_path / "tokenizer.json").read_bytes()).hexdigest() != kd_cache.meta["teacher"]["student_tokenizer_sha256"]:
                raise ValueError("KD student tokenizer hash differs from trainer")
            if args.kd_semantics != "per-position":
                raise ValueError("partial sharded KD requires per-position semantics")
            if kd_cache.meta["record_meta"]["grad_accum"] != args.grad_accum:
                raise ValueError("KD shard record grad_accum differs from trainer")
            print("[kd-shards] " + json.dumps(kd_cache.validate_all()), flush=True)
            kd_evidence = {"evidence": "HOST", "label": "UNCLEAN", "residuals": kd_cache.meta["residuals"],
                           "kd_manifest_sha256": kd_cache.manifest_sha256}
            run_meta.update(kd_evidence)
            if is_main:
                (save / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
        else:
            kd_cache = KDCache(args.kd_cache, args.batch_size, args.seq_len)
        pins = kd_cache.meta.get("teacher", {})
        for key, expected in (
            ("projection_policy", args.kd_require_projection_policy),
            ("projection_sha256", args.kd_require_projection_sha256),
        ):
            if expected is not None and pins.get(key) != expected:
                raise ValueError(f"KD cache {key} {pins.get(key)!r} != required {expected!r}")
        # Draw index counts from the step the windows were recorded at, so a paused KD run resumed mid-run stays aligned.
        # Caches without record metadata keep the older meaning: the draw index counts from this process's start step.
        kd_origin = int((kd_cache.meta.get("record_meta") or {}).get("start_step", start_step))
        if kd_origin > start_step:
            raise ValueError(f"KD cache was recorded from step {kd_origin}, after this run's start step {start_step}")
        if kd_cache.n_micro < (args.steps - kd_origin) * args.grad_accum:
            raise ValueError("KD cache is shorter than the run")
        if saved_kd_cache_state is not None:
            expected_cursor = kd_cache.state_at((start_step - kd_origin) * args.grad_accum) if hasattr(kd_cache, "state_at") else {}
            expected_cursor["exclude_target_id"] = args.kd_exclude_target_id
            if saved_kd_cache_state != expected_cursor:
                raise ValueError("checkpoint KD cache manifest/cursor differs from requested run")
        elif start_step and hasattr(kd_cache, "state_at"):
            raise ValueError("sharded KD resume requires a checkpoint with a pinned cache cursor")

    if args.e3v2_resume and (start_step or (save / "progress.jsonl").exists()):
        from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.resume_log import rewind_progress
        rewind_progress(save / "progress.jsonl", start_step)
    log_f = (save / "progress.jsonl").open("a", encoding="utf-8") if is_main else None
    qat_step = (0 if sft else fixture_boundaries.branch_step) if (fixture or production) else int(args.steps * args.qat_start_frac)
    if g3_qat_context is not None and not model.qat_enabled and start_step < qat_step:
        raise ValueError("G3 CUDA QAT requires QAT enabled at continuation start")
    model.train()
    t0, tok0 = time.time(), tokens_seen
    last_latest_step, last_latest_t, paused = start_step, time.monotonic(), False

    stop_signal = []

    def save_latest(step_done: int) -> None:
        nonlocal last_latest_step, last_latest_t
        began = time.monotonic()
        if args.e3v2_resume:
            log_f.flush()
            os.fsync(log_f.fileno())
        payload = checkpoint_payload(step_done, with_opt=True)
        if args.latest_generations > 1:
            atomic_save(payload, latest, generations=args.latest_generations)
        else:
            atomic_save(payload, latest)
        last_latest_step, last_latest_t = step_done, time.monotonic()
        try:
            size = latest.stat().st_size
        except OSError:
            size = -1
        print(f"[ckpt] latest.pt step {step_done} bytes {size} save_seconds {last_latest_t - began:.2f}", flush=True)

    previous_handlers = {}
    if args.pause_file is not None:  # graceful stop: the same step-boundary save + PAUSED + exit 0 as the pause file
        for name in ("SIGTERM", "SIGBREAK"):  # SIGBREAK exists on Windows only (Task Scheduler / console close)
            if hasattr(signal, name):
                previous_handlers[getattr(signal, name)] = signal.signal(getattr(signal, name), lambda *_: stop_signal.append(1))

    active_profiler = None
    for step in range(start_step, args.steps):
        step_started = time.perf_counter()
        step_kd_lambda = (kd_lambda_at(step, args.steps, args.kd_lambda, args.kd_lambda_schedule)
                          if kd_cache is not None else args.kd_lambda)
        eff_accum = accum_ramp[0] if accum_ramp is not None and step < accum_ramp[1] else args.grad_accum
        tok_per_step = args.batch_size * args.seq_len * eff_accum * world_size
        if step >= qat_step and not model.qat_enabled:
            model.enable_qat(True)
            if is_main:
                print(f"[*] INT4 QAT enabled at step {step}")
        lr = (g2b_sft_lr_at(step, args.steps, args.warmup, args.lr, args.lr * args.min_lr_frac,
                            args.wsd_cooldown_frac) if sft else
              lr_at(step, args.steps, args.warmup, args.lr, args.lr * args.min_lr_frac,
                    args.lr_schedule, args.wsd_cooldown_frac))
        if args.rewarm_steps > 0 and start_step > 0 and step - start_step < args.rewarm_steps:
            lr *= (step - start_step + 1) / args.rewarm_steps
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"]

        if (args.torch_profile_dir is not None and step == args.torch_profile_step
                and device.type == "cuda"):
            from experiments.t64_quality.step_profiler import StepProfiler
            active_profiler = StepProfiler(model, opt, args.torch_profile_dir)
            active_profiler.start()
        opt.zero_grad(set_to_none=True)
        kd_step_stats = torch.zeros(5, device=device) if kd_cache is not None else None
        active_microbatches = 0
        byte_order_mode = bool(getattr(sampler.train, "is_byte_matched_order", False)) if args.v2_corpus_root is not None else False
        prefetched = None
        if "pinned_prefetch" in active_opt_flags:
            from experiments.t64_quality.pinned_prefetch import prefetch_batches
            prefetched = prefetch_batches(lambda: sampler.batch(args.batch_size, torch.device("cpu")), eff_accum, device)
        for micro in range(eff_accum):
            if prefetched is not None:
                x, y, left = next(prefetched)
            elif is_distributed:
                seed_ddp_step(args, sampler, rank, step, micro, device)
                x, y, left = sampler.batch(args.batch_size, device, rank=rank, world_size=world_size)
            else:
                x, y, left = sampler.batch(args.batch_size, device)
            if fixture or production:
                sampler.ledger.require_eos_floor(sampler.phase)
            if byte_order_mode and not torch.any(y != -100):
                continue
            active_microbatches += 1
            sync_context = (ddp_model.no_sync()
                            if ddp_model is not None and micro < eff_accum - 1
                            else contextlib.nullcontext())
            if (args.defer_stats or args.device_telemetry or args.defer_telemetry
                    or args.moe_telemetry_log_only or args.s2_no_sync or "defer_telemetry" in active_opt_flags
                    or "moe_telemetry_log_only" in active_opt_flags or "s2_no_sync" in active_opt_flags):
                model.collect_stats = engram_stats_on = bool(micro == eff_accum - 1 and (step + 1) % args.log_every == 0)
                if model.engram is not None:
                    model.engram.collect_stats = engram_stats_on
            chunked_kd = args.kd_head_chunk_size > 0
            if chunked_kd:
                kd_topi, kd_q, kd_tail, kd_valid = kd_cache.get((step - kd_origin) * eff_accum + micro, x)
                if args.kd_exclude_target_id is not None:
                    kd_valid = kd_valid & (y != args.kd_exclude_target_id)
            with sync_context:
                with opt_ctx.get("sdpa_ctx_fn", contextlib.nullcontext)():
                    if chunked_kd:
                        with (contextlib.nullcontext() if g3_qat_context is not None else bf16_autocast(device)):
                            hidden, aux, head_weights = model(x, left_ctx=left, return_head_features=True)
                        from experiments.t64_quality.kd_chunked_head_v1 import kd_position_chunked_head_loss
                        with (contextlib.nullcontext() if g3_qat_context is not None else bf16_autocast(device)):
                            mixed, nll, kd, kd_cov = kd_position_chunked_head_loss(
                                hidden, y, kd_topi, kd_q, kd_tail, kd_valid, step_kd_lambda,
                                head_weights, args.kd_head_chunk_size)
                        loss = (mixed + args.aux_coef * aux) / eff_accum
                        labelled = (y != -100).sum()
                        usable = (kd_valid & (y != -100)).sum()
                        kd_step_stats += torch.stack((nll.detach() * labelled, kd.detach() * usable,
                                                      usable, labelled, mixed.detach() * labelled))
                    else:
                        with (contextlib.nullcontext() if g3_qat_context is not None else bf16_autocast(device)):
                            logits, aux = (ddp_model if ddp_model is not None else (fwd_model if fwd_model is not None else model))(x, left_ctx=left)
                            loss_fn_opt = opt_ctx.get("loss_fn")
                            if loss_fn_opt is not None:
                                nll = loss_fn_opt(logits, y)
                            else:
                                nll = None
                        if nll is None:
                            nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
                        if kd_cache is not None:
                            kd_topi, kd_q, kd_tail, kd_valid = kd_cache.get((step - kd_origin) * eff_accum + micro, x)
                            if args.kd_exclude_target_id is not None:
                                kd_valid = kd_valid & (y != args.kd_exclude_target_id)
                            if args.kd_semantics == "per-position":
                                from experiments.t64_quality.kd_loss_v1 import kd_mixed_loss
                                mixed, kd, kd_cov = kd_mixed_loss(logits, y, kd_topi, kd_q, kd_tail, kd_valid, step_kd_lambda)
                            else:
                                kd = kd_term(logits, y, kd_topi, kd_q, kd_tail, kd_valid)
                                mixed = (1.0 - step_kd_lambda) * nll + step_kd_lambda * kd
                            if step_kd_lambda == 0.0:
                                mixed = nll  # preserve the CE gradient/reduction exactly at schedule endpoints
                            loss = (mixed + args.aux_coef * aux) / eff_accum
                            labelled = (y != -100).sum()
                            usable = (kd_valid & (y != -100)).sum()
                            kd_step_stats += torch.stack((nll.detach() * labelled, kd.detach() * usable,
                                                          usable, labelled, mixed.detach() * labelled))
                        else:
                            if args.e3v2_global_target_ce:
                                from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.global_target_ce import global_target_loss
                                loss = global_target_loss(nll, aux, (y != -100).sum(),
                                                          sampler.total_valid_targets, eff_accum, args.aux_coef)
                            else:
                                loss = (nll + args.aux_coef * aux) / eff_accum
                if args.finite_guard != "off":  # counts each micro-batch once if nll or the combined (aux/KD) loss is non-finite
                    nf_dev += (~(torch.isfinite(nll.detach()) & torch.isfinite(loss.detach()))).long()
                if (fixture or production or canary) and not (torch.isfinite(nll.detach()).item() and torch.isfinite(loss.detach()).item()):
                    raise FloatingPointError("non-finite G2-B fixture loss before backward")
                loss.backward()
        if prefetched is not None:
            prefetched.close()
        if "flush_grads" in opt_ctx:
            opt_ctx["flush_grads"]()
        if byte_order_mode:
            if active_microbatches == 0:
                raise RuntimeError("byte-matched order exhausted before the configured training budget")
            if active_microbatches < eff_accum:
                factor = eff_accum / active_microbatches
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(factor)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if (fixture or production or canary) and not torch.isfinite(gnorm.detach()).item():
            raise FloatingPointError("non-finite G2-B fixture gradient before optimizer step")
        if args.finite_guard != "off":
            nf_dev += (~torch.isfinite(gnorm.detach())).long()
        opt.step()
        if (active_profiler is not None
                and step + 1 == args.torch_profile_step + args.torch_profile_steps):
            active_profiler.stop(step)
            active_profiler = None
        tokens_seen += tok_per_step
        done = step + 1
        # Gate before *any* checkpoint at this step, so failure preserves the
        # previous resumable good checkpoint, including at token milestones.
        if production and not sft and trajectory_rule is not None:
            from experiments.g2b_sft_design.trajectory import POSITIONS, observe
            for boundary in POSITIONS:
                if tokens_seen >= boundary and str(boundary) not in trajectory_state:
                    metrics = validate(model, sampler, device, 2**31 - 1, 16)
                    if "val_bpb_general" not in metrics:
                        raise ValueError("G2-B trajectory gate requires complete original DEV BPB")
                    print(f"[trajectory] positions={tokens_seen} boundary={boundary} DEV_BPB={metrics['val_bpb_general']:.9f}", flush=True)
                    observe(trajectory_state, boundary, metrics["val_bpb_general"])
        fixture_hold = False
        if fixture or production:
            boundary_decisions = fixture_boundaries.decisions(done, sampler.ledger.unique_chat_labels)
            # Both checkpoints can be due on this same optimizer boundary.
            # Each payload must capture the whole decision, so that resuming
            # either one cannot pass the branch hold or repeat the milestone.
            fixture_boundaries.mark_saved(boundary_decisions)
            if "unique_checkpoint" in boundary_decisions:
                atomic_save(checkpoint_payload(done, with_opt=True), save / ("g2b_production_unique.pt" if production else "g2b_fixture_unique.pt"))
            if "branch_checkpoint" in boundary_decisions:
                atomic_save(checkpoint_payload(done, with_opt=True), save / ("g2b_production_branch.pt" if production else "g2b_fixture_branch.pt"))
                save_latest(done)
                fixture_hold = True
        while pending_token_checkpoints and tokens_seen >= pending_token_checkpoints[0]:
            threshold = pending_token_checkpoints.pop(0)
            if is_main:
                atomic_save(checkpoint_payload(done, with_opt=False), save / f"ckpt_tok_{threshold}.pt")
        if done == start_step + 1 and is_main:
            print(f"[*] first_step_seconds={time.time() - t0:.2f}", flush=True)

        rec: Optional[Dict[str, Any]] = None
        if is_main and done % args.log_every == 0:
            el = time.time() - t0
            kd_log = {}
            if kd_step_stats is not None:
                ce_sum, kd_sum, usable, labelled, mixed_sum = kd_step_stats.tolist()
                kd_log = {"ce": ce_sum / max(labelled, 1), "kd": kd_sum / max(usable, 1),
                          "kd_lambda": step_kd_lambda, "kd_mask_cov": usable / max(labelled, 1),
                          "kd_valid_targets": int(usable), "kd_labelled_positions": int(labelled),
                          "mixed_loss": mixed_sum / max(labelled, 1),
                          "step_seconds": time.perf_counter() - step_started,
                          "kd_loss_scope": "all-microbatches-in-this-optimizer-step"}
                if args.kd_semantics == "per-position":
                    kd_log["kd_contribution"] = step_kd_lambda * kd_sum / max(labelled, 1)
                    kd_log["ce_contribution"] = kd_log["mixed_loss"] - kd_log["kd_contribution"]
                if hasattr(kd_cache, "state_at"):
                    kd_log["kd_cache_state"] = kd_cache.state_at((done - kd_origin) * args.grad_accum)
            rec = {
                "step": done,
                "loss": round(nll.item(), 4),
                **({"g2b_general_canary_nll": float(nll.detach().item())} if canary else {}),
                **kd_log,
                "aux": round(float(aux), 4),
                "lr": lr,
                "grad_norm": round(float(gnorm), 3),
                **({"nonfinite_total": nf_base + int(nf_dev.item()), "finite_guard_start_step": nf_cov_start} if args.finite_guard != "off" else {}),
                "tok_s": round((tokens_seen - tok0) / max(el, 1e-6)),
                **({"elapsed_s": el} if args.step_timing else {}),
                "tokens_seen": tokens_seen,
                "qat": model.qat_enabled,
                **({"accum": eff_accum} if accum_ramp is not None else {}),
                **({"loss_scope": "rank0_local_microbatch"} if is_distributed else {}),
                "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
                "host_mem": host_mem_gib(),
                **{k: (round(v, 4) if isinstance(v, (int, float)) else v)
                   for k, v in model.stats_for_log().items()},
            }
        if rec is not None and args.e3v2_spec is not None:
            rec["e3v2"] = sampler.stats.copy()
            rec["e3v2"]["tokenizer_identities"] = sampler.tokenizer_identities
            forward_flops = 2 * fp["compute"]["macs_per_token"]
            rec["e3v2"]["estimated_forward_flops_per_byte"] = (forward_flops * sampler.stats["padded_positions"] / sampler.stats["bytes"])
            rec["e3v2"]["total_estimated_forward_flops_per_byte"] = (forward_flops * sampler.stats["total_padded_positions"] / sampler.stats["total_bytes"])
        if rec is not None and args.finite_guard == "abort" and rec.get("nonfinite_total", 0) > 0:
            raise FloatingPointError(f"non-finite loss or grad-norm seen (total {rec['nonfinite_total']}) by step {done}: aborting (--finite-guard abort)")
        if is_main and (done % args.val_every == 0 or done == args.steps):
            rec = rec or {"step": done, "tokens_seen": tokens_seen}
            rec.update(validate(model, sampler, device, args.val_seqs, 16))
        if is_main and not args.e3v2_resume and checkpoint_due(done, args.steps, args.ckpt_every, args.extra_ckpt_steps):
            save_latest(done)
            name = "final.pt" if done == args.steps else f"ckpt_step_{done}.pt"
            atomic_save(checkpoint_payload(done, with_opt=False), save / name)
            rec = rec or {"step": done}
            rec["checkpoint"] = name
            if not args.no_persona_eval:
                model.eval()
                pe = run_persona_eval(model, tokenizer, eval_items, device, samples=args.persona_samples,
                                      max_new_tokens=args.persona_max_new_tokens, seen_ids=seen)
                model.train()
                pe.update(step=done, checkpoint=str(save / name), qat=model.qat_enabled,
                          timestamp=dt.datetime.now().astimezone().isoformat())
                (save / f"persona_eval_step_{done}.json").write_text(json.dumps(pe, indent=2), encoding="utf-8")
                rec.update(persona_overall=pe["overall_score"], persona_held_out=pe["held_out_score"], persona_seen=pe["seen_score"])
            if args.keep_ckpts > 0:
                removed = prune_checkpoints(save, args.keep_ckpts, args.extra_ckpt_steps)
                if removed:
                    rec["pruned"] = removed
        if args.e3v2_resume and done == args.steps:
            rec = rec or {"step": done}
            rec["checkpoint"] = "final.pt"
        if is_main and rec is not None:
            rec.update(kd_evidence)
            if fixture or production:
                counts = sampler.ledger.counts[sampler.phase]
                rec["g2b_production" if production else "g2b_cpu_fixture"] = {
                    "phase": sampler.phase,
                    "general_targets": counts["general"], "chat_targets": counts["chat"],
                    "masked_targets": counts["masked"], "chat_eos": counts["eos"],
                    "unique_chat_targets": sampler.ledger.unique_chat_labels,
                    "chat_exposures": sampler.ledger.chat_exposures,
                    "reduced_chat_draws": sampler.reduced_chat_draws,
                    "complete_chat_eos_blocks": sampler.ledger.blocks[sampler.phase]["completed"],
                }
                if production:
                    total_valid = counts["general"] + counts["chat"]
                    metrics = rec["g2b_production"]
                    metrics["realized_chat_share"] = counts["chat"] / total_valid if total_valid else None
                    metrics["realized_general_share"] = counts["general"] / total_valid if total_valid else None
                    metrics["general_epoch_equivalents"] = sum(sampler.ledger.counts[p]["general"] for p in ("stable", "decay", "sft")) / sampler.general_eligible_labels
            rec["time"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
            line = json.dumps(rec)
            log_f.write(line + "\n")
            log_f.flush()
            snap = dict(rec, total_steps=args.steps, eta_h=round((args.steps - done) * tok_per_step / max(1, rec.get("tok_s", 1) or 1) / 3600, 2))
            (save / "progress.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")
            print(line, flush=True)
        if args.e3v2_resume and is_main:
            if done == args.steps:
                log_f.flush()
                os.fsync(log_f.fileno())
                atomic_save(checkpoint_payload(done, with_opt=False), save / "final.pt")
            elif done % args.e3v2_checkpoint_every == 0:
                save_latest(done)
        if fixture_hold:
            print(f"[hold] G2-B branch checkpoint at step {done}", flush=True)
            paused = True
            break
        if is_main and done < args.steps and last_latest_step != done:
            if args.ckpt_every_minutes > 0 and time.monotonic() - last_latest_t >= args.ckpt_every_minutes * 60:
                save_latest(done)
                print(f"[ckpt] periodic latest.pt at step {done}", flush=True)
        if canary and args.g2b_general_canary_stop_at == done and done < args.steps:
            if last_latest_step != done:
                save_latest(done)
            print(f"[CANARY] diagnostic stop at {done}", flush=True)
            paused = True
            break
        if args.pause_file is not None and done < args.steps and (stop_signal or args.pause_file.exists()):
            if last_latest_step != done:
                save_latest(done)
            (save / "PAUSED").write_text(json.dumps({"step": done, "tokens_seen": tokens_seen,
                                                     **kd_evidence,
                                                     "time": dt.datetime.now().astimezone().isoformat(timespec="seconds")}) + "\n",
                                         encoding="utf-8")
            print(f"[pause] {'stop signal' if stop_signal else str(args.pause_file) + ' present'}: saved latest.pt at step {done}, wrote PAUSED, exiting 0", flush=True)
            paused = True
            break

    if args.e3v2_spec is not None:
        sampler.close()
    for sig, handler in previous_handlers.items():
        signal.signal(sig, handler)
    if log_f is not None:
        log_f.close()
    if is_main:
        print(f"[+] {'Training PAUSED' if paused else 'Training complete'}: {tokens_seen:,} tokens. Outputs in {save}")
        if args.compile == "model":
            print(f"[*] compile_backend_seconds={_COMPILE_BACKEND_SECONDS:.6f}", flush=True)
    if is_distributed:
        torch.distributed.destroy_process_group()


def main() -> None:
    with contextlib.ExitStack() as kv_context_stack:
        _main(kv_context_stack)


if __name__ == "__main__":
    main()
