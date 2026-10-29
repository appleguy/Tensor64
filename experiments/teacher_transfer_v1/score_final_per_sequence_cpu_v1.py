#!/usr/bin/env python3
"""CPU-only, HOST / UNCLEAN per-sequence scorer for T64-CS final checkpoints.

The score path imports the model and QAT implementation from an explicitly
selected trainer source tree. It follows train_t64cs.validate(): eval mode,
the checkpoint's saved QAT state, trainer bf16_autocast policy, token-summed
cross entropy, and ignore_index=-100. The output contains token IDs' hashes
and NLL numbers only; it never decodes or writes text.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


RESIDUALS = [
    "Legacy General-root 178 train + 4 validation hits have no current-Q16 crosswalk.",
    "297 train and 2 Q16 selection lexical candidates were excluded; independent disposition is incomplete.",
    "No complete semantic/source-family, pretraining-window MinHash or SFT all-turn overlap scan.",
    "Frozen Stage B historical sidecar is against g4a_final; an exact-current-train containment scan remains absent.",
    "FineWeb, TinyStories and instruct validation arrays are byte-identical; no distinct-domain claim.",
    "No clean-data, held-out independence, deployed packed-arithmetic parity or physical N64 fit claim.",
    "LFM runtime/logit parity, shared-boundary conditioning, projected mass and top-k diagnostics await SCO-139.",
    "CPU synthetic verification does not establish 4090 memory fit, CUDA resume parity, throughput or student quality.",
]
SCHEMA = "t64-final-checkpoint-per-sequence-nll-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(*arrays: np.ndarray | None) -> str:
    digest = hashlib.sha256()
    for name, array in zip(("x", "y", "left"), arrays):
        digest.update(name.encode("ascii") + b"\0")
        if array is None:
            digest.update(b"none\0")
            continue
        value = np.ascontiguousarray(array)
        digest.update(value.dtype.str.encode("ascii") + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("ascii") + b"\0")
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def load_backend(trainer_root: Path):
    root = trainer_root.resolve()
    required = root / "experiments/t64_quality/t64cs_hybrid.py"
    if not required.is_file():
        raise FileNotFoundError(f"trainer source is missing {required}")
    root_text = str(root)
    if root_text in sys.path:
        sys.path.remove(root_text)
    sys.path.insert(0, root_text)
    importlib.invalidate_caches()
    hybrid = importlib.import_module("experiments.t64_quality.t64cs_hybrid")
    qat_bits = importlib.import_module("experiments.t64_quality.qat_bits_v1")
    if Path(hybrid.__file__).resolve().is_relative_to(root) is False:
        raise RuntimeError(f"model import escaped the requested trainer source tree: {hybrid.__file__}")
    return root, hybrid, qat_bits


def source_hashes(trainer_root: Path) -> dict[str, str]:
    names = (
        "experiments/t64_quality/train_t64cs.py",
        "experiments/t64_quality/t64cs_hybrid.py",
        "experiments/t64_quality/model.py",
        "experiments/t64_quality/qat_bits_v1.py",
    )
    result = {}
    for name in names:
        path = trainer_root / name
        if path.is_file():
            result[name] = sha256_file(path)
    return result


def score_family(model, hybrid, arrays: tuple[np.ndarray, np.ndarray, np.ndarray | None],
                 batch_size: int) -> dict[str, Any]:
    xs, ys, lefts = arrays
    if xs.ndim != 2 or ys.shape != xs.shape:
        raise ValueError(f"x/y must be matching rank-2 arrays, got {xs.shape} and {ys.shape}")
    if lefts is not None and (lefts.ndim != 2 or lefts.shape[0] != xs.shape[0]):
        raise ValueError(f"left context must be rank 2 with {xs.shape[0]} rows, got {lefts.shape}")
    if xs.shape[0] == 0 or xs.shape[1] == 0:
        raise ValueError("validation family is empty")

    per_sequence_sum = np.zeros(xs.shape[0], dtype=np.float64)
    per_sequence_count = np.zeros(xs.shape[0], dtype=np.int64)
    total_loss = 0.0
    total_count = 0
    device = torch.device("cpu")

    for start in range(0, xs.shape[0], batch_size):
        end = min(start + batch_size, xs.shape[0])
        x = torch.from_numpy(np.ascontiguousarray(xs[start:end], dtype=np.int64))
        y = torch.from_numpy(np.ascontiguousarray(ys[start:end], dtype=np.int64))
        left = None if lefts is None else torch.from_numpy(np.ascontiguousarray(lefts[start:end], dtype=np.int64))
        if y.numel() and (int(y.min()) < -100 or int(y.max()) >= model.cfg.vocab_size):
            raise ValueError("validation target is outside the student vocabulary or uses an unsupported mask")
        if x.numel() and (int(x.min()) < 0 or int(x.max()) >= model.cfg.vocab_size):
            raise ValueError("validation input is outside the student vocabulary")

        with torch.no_grad():
            with hybrid.bf16_autocast(device):
                logits, _ = model(x, left_ctx=left)
            token_losses = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape(end - start, xs.shape[1])
            # Match validate()'s per-batch reduction for the logged aggregate.
            batch_total = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
        counts = (y != -100).sum(dim=1).cpu().numpy().astype(np.int64, copy=False)
        sums = token_losses.sum(dim=1).cpu().numpy().astype(np.float64, copy=False)
        if np.any(counts == 0):
            raise ValueError("validation sequence contains no labelled targets")
        per_sequence_sum[start:end] = sums
        per_sequence_count[start:end] = counts
        total_loss += float(batch_total.item())
        total_count += int(counts.sum())

    sequence_nll = per_sequence_sum / per_sequence_count
    n = int(sequence_nll.size)
    return {
        "n_sequences": n,
        "sequence_length": int(xs.shape[1]),
        "labelled_tokens": int(per_sequence_count.sum()),
        "mean_nll": float(sequence_nll.mean()),
        "standard_error": float(sequence_nll.std(ddof=1) / math.sqrt(n)) if n > 1 else None,
        "token_weighted_nll": float(total_loss / total_count),
        "sequence_valid_token_counts": per_sequence_count.tolist(),
        "per_sequence_nll": sequence_nll.tolist(),
    }


def command_score(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    checkpoint_path = args.checkpoint.resolve()
    val_path = args.val_npz.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not val_path.is_file():
        raise FileNotFoundError(val_path)
    trainer_root, hybrid, qat_module = load_backend(args.trainer_root)

    if args.torch_threads is not None:
        if args.torch_threads < 1:
            raise ValueError("--torch-threads must be positive")
        torch.set_num_threads(args.torch_threads)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU-only evaluator found an initialized CUDA context")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("arch") != hybrid.T64CSHybrid.arch_name:
        raise ValueError(f"checkpoint architecture {checkpoint.get('arch')!r} is not {hybrid.T64CSHybrid.arch_name!r}")
    if "arch_config" not in checkpoint or "model_state_dict" not in checkpoint:
        raise ValueError("checkpoint lacks arch_config or model_state_dict")
    if "qat_enabled" not in checkpoint:
        raise ValueError("checkpoint lacks the saved qat_enabled state")

    qat_bits = int(checkpoint.get("qat_bits", 4))
    qat_module.apply_qat_bits(qat_bits)
    model = hybrid.build_model(checkpoint["arch_config"]).to(torch.device("cpu"))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.enable_qat(bool(checkpoint["qat_enabled"]))
    model.eval()
    qat_enabled = bool(checkpoint["qat_enabled"])
    del checkpoint
    gc.collect()

    panel_started = time.perf_counter()
    with np.load(val_path, allow_pickle=False) as archive:
        keys = set(archive.files)
        family_names = sorted(key[:-2] for key in keys if key.endswith("_x"))
        if not family_names:
            raise ValueError(f"no <family>_x arrays found in {val_path}")
        panel_scores: dict[str, Any] = {}
        exact_cache: dict[str, tuple[dict[str, Any], str]] = {}
        for family in family_names:
            x_key, y_key, left_key = f"{family}_x", f"{family}_y", f"{family}_left"
            if x_key not in keys or y_key not in keys:
                raise ValueError(f"family {family!r} lacks its x or y token array")
            xs = np.asarray(archive[x_key])
            ys = np.asarray(archive[y_key])
            lefts = np.asarray(archive[left_key]) if left_key in keys else None
            content_hash = array_sha256(xs, ys, lefts)
            if content_hash in exact_cache:
                prior_score, prior_family = exact_cache[content_hash]
                result = copy.deepcopy(prior_score)
                result["reused_exact_duplicate_array_from"] = prior_family
            else:
                result = score_family(model, hybrid, (xs, ys, lefts), args.batch_size)
                exact_cache[content_hash] = (copy.deepcopy(result), family)
            result["array_sha256"] = content_hash
            result["family"] = family
            panel_scores[family] = result
    panel_seconds = time.perf_counter() - panel_started
    del model
    gc.collect()

    expected = None
    gate_outcome = None
    if args.expected_nll is not None:
        if args.expected_array not in panel_scores:
            raise ValueError(f"gate array {args.expected_array!r} is not present in {sorted(panel_scores)}")
        observed = round(panel_scores[args.expected_array]["token_weighted_nll"], 4)
        expected = float(args.expected_nll)
        gate_outcome = "PASS" if observed == expected else "FAIL"

    result = {
        "schema": SCHEMA,
        "evidence": "HOST",
        "label": "UNCLEAN",
        "residuals": RESIDUALS,
        "checkpoint_label": args.label,
        "checkpoint_path": str(checkpoint_path),
        "trainer_root": str(trainer_root),
        "trainer_source_sha256": source_hashes(trainer_root),
        "checkpoint_qat_enabled": qat_enabled,
        "checkpoint_qat_bits": qat_bits,
        "device": "cpu",
        "cuda_initialized": torch.cuda.is_initialized(),
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "panel_label": args.panel_label,
        "val_npz": str(val_path),
        "val_npz_sha256": sha256_file(val_path),
        "batch_size": args.batch_size,
        "families": panel_scores,
        "gate": None if expected is None else {
            "array": args.expected_array,
            "expected_token_weighted_nll_rounded_4": expected,
            "observed_token_weighted_nll_rounded_4": round(panel_scores[args.expected_array]["token_weighted_nll"], 4),
            "outcome": gate_outcome,
        },
        "wall_seconds": {
            "model_load_and_setup_included": time.perf_counter() - started - panel_seconds,
            "panel_scoring": panel_seconds,
            "total": time.perf_counter() - started,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "label": "UNCLEAN",
        "checkpoint_label": args.label,
        "panel_label": args.panel_label,
        "families": {name: {
            "n_sequences": row["n_sequences"],
            "mean_nll": row["mean_nll"],
            "standard_error": row["standard_error"],
            "token_weighted_nll": row["token_weighted_nll"],
            "array_sha256": row["array_sha256"],
            "reused_exact_duplicate_array_from": row.get("reused_exact_duplicate_array_from"),
        } for name, row in panel_scores.items()},
        "gate": result["gate"],
        "wall_seconds": result["wall_seconds"],
        "output": str(args.output.resolve()),
    }, sort_keys=True))
    return 0 if gate_outcome != "FAIL" else 2


def parse_named(value: str, option: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name or not raw_path:
        raise argparse.ArgumentTypeError(f"{option} must be NAME=PATH")
    return name, Path(raw_path)


def percentile_bootstrap(values: np.ndarray, n_resamples: int, seed: int) -> dict[str, Any]:
    n = int(values.size)
    if n < 2:
        raise ValueError("paired bootstrap requires at least two sequences")
    rng = np.random.default_rng(seed)
    samples = np.empty(n_resamples, dtype=np.float64)
    chunk = max(1, min(512, 1_000_000 // n))
    for start in range(0, n_resamples, chunk):
        count = min(chunk, n_resamples - start)
        indices = rng.integers(0, n, size=(count, n), endpoint=False)
        samples[start:start + count] = values[indices].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    mean = float(values.mean())
    return {
        "difference_mean": mean,
        "difference_standard_error": float(values.std(ddof=1) / math.sqrt(n)),
        "ci95_percentile": [float(low), float(high)],
        "ci_method": "paired percentile bootstrap over sequence indices",
        "bootstrap_resamples": int(n_resamples),
        "bootstrap_seed": int(seed),
        "interval_includes_zero": bool(low <= 0.0 <= high),
        "direction": "right_minus_left; negative means the right checkpoint has lower NLL",
    }


def command_compare(args: argparse.Namespace) -> int:
    scores = {}
    for item in args.score:
        name, path = parse_named(item, "--score")
        if name in scores:
            raise ValueError(f"duplicate score label {name!r}")
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema") != SCHEMA or doc.get("label") != "UNCLEAN":
            raise ValueError(f"score file is not a compatible UNCLEAN result: {path}")
        scores[name] = (path, doc)
    if not scores:
        raise ValueError("at least one --score NAME=PATH is required")

    pair_docs = []
    for pair in args.pair:
        left_name, separator, right_name = pair.partition("=")
        if not separator or left_name not in scores or right_name not in scores:
            raise ValueError(f"--pair must name two supplied --score labels: {pair!r}")
        left_path, left_doc = scores[left_name]
        right_path, right_doc = scores[right_name]
        if left_doc["val_npz_sha256"] != right_doc["val_npz_sha256"]:
            raise ValueError(f"paired score files do not use the same panel bytes: {left_name}, {right_name}")
        families = {}
        if set(left_doc["families"]) != set(right_doc["families"]):
            raise ValueError(f"paired score files have different family labels: {left_name}, {right_name}")
        for family in sorted(left_doc["families"]):
            left = left_doc["families"][family]
            right = right_doc["families"][family]
            if left["array_sha256"] != right["array_sha256"]:
                raise ValueError(f"paired inputs differ for family {family!r}")
            left_values = np.asarray(left["per_sequence_nll"], dtype=np.float64)
            right_values = np.asarray(right["per_sequence_nll"], dtype=np.float64)
            if left_values.shape != right_values.shape:
                raise ValueError(f"paired sequence counts differ for family {family!r}")
            pair_seed = int.from_bytes(hashlib.sha256(
                f"{args.seed}|{left_name}|{right_name}|{family}".encode("utf-8")
            ).digest()[:8], "little")
            families[family] = {
                "left_checkpoint": left_name,
                "right_checkpoint": right_name,
                "n_sequences": int(left_values.size),
                "array_sha256": left["array_sha256"],
                **percentile_bootstrap(right_values - left_values, args.bootstrap_resamples, pair_seed),
            }
        pair_docs.append({"left": left_name, "right": right_name, "families": families})

    summary = {}
    for name, (_, doc) in sorted(scores.items()):
        summary[name] = {
            family: {
                "n_sequences": row["n_sequences"],
                "mean_nll": row["mean_nll"],
                "standard_error": row["standard_error"],
                "token_weighted_nll": row["token_weighted_nll"],
                "array_sha256": row["array_sha256"],
            }
            for family, row in sorted(doc["families"].items())
        }
    result = {
        "schema": "t64-paired-checkpoint-nll-bootstrap-v1",
        "evidence": "HOST",
        "label": "UNCLEAN",
        "residuals": RESIDUALS,
        "panel_label": args.panel_label,
        "panel_sha256": next(iter(scores.values()))[1]["val_npz_sha256"],
        "summary": summary,
        "paired_differences": pair_docs,
        "bootstrap_resamples": args.bootstrap_resamples,
        "master_seed": args.seed,
        "interpretation": "A paired NLL difference whose 95% interval includes zero is not a distillation effect.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "label": "UNCLEAN",
        "panel_label": args.panel_label,
        "panel_sha256": result["panel_sha256"],
        "summary": summary,
        "paired_differences": pair_docs,
        "output": str(args.output.resolve()),
    }, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", help="score one checkpoint on every array in a val.npz (CPU only)")
    score.add_argument("--label", required=True, help="stable checkpoint label for reports")
    score.add_argument("--checkpoint", required=True, type=Path)
    score.add_argument("--val-npz", required=True, type=Path)
    score.add_argument("--panel-label", required=True)
    score.add_argument("--trainer-root", required=True, type=Path,
                       help="pinned trainer source tree containing experiments/t64_quality")
    score.add_argument("--output", required=True, type=Path)
    score.add_argument("--batch-size", type=int, default=16,
                       help="defaults to validate()'s batch size")
    score.add_argument("--torch-threads", type=int, default=None)
    score.add_argument("--expected-nll", type=float, default=None,
                       help="optional gate against rounded token-weighted NLL")
    score.add_argument("--expected-array", default="fineweb")
    score.set_defaults(func=command_score)

    compare = commands.add_parser("compare", help="paired sequence bootstrap over saved score JSONs")
    compare.add_argument("--score", action="append", default=[], metavar="NAME=PATH")
    compare.add_argument("--pair", action="append", default=[], metavar="LEFT=RIGHT",
                         help="reports right-minus-left; repeat for matched arms")
    compare.add_argument("--panel-label", required=True)
    compare.add_argument("--output", required=True, type=Path)
    compare.add_argument("--bootstrap-resamples", type=int, default=20000)
    compare.add_argument("--seed", type=int, default=20261029)
    compare.set_defaults(func=command_compare)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "score" and args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.command == "compare" and args.bootstrap_resamples < 1000:
        raise ValueError("--bootstrap-resamples must be at least 1000")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
