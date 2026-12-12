"""Typed experiment descriptions and shell-free, inspectable launch plans."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys

from .l1.architecture import CONTEXT, R1Architecture
from .l1.recipe import L1


@dataclass(frozen=True)
class C2K:
    """Train a registry model with its architecture, recipe and device profile."""

    model: str
    profile: str
    mix_json: Path
    val_bin: Path
    out_dir: Path
    tokens: int | None = None
    steps: int | None = None
    resume: bool = False
    pin: tuple[str, ...] = ()
    """Explicit op=variant pairs. The engine rejects unavailable or unknown pins."""
    adopt: str | None = None
    """Comma-separated kernel names eligible for the benchmark winner."""
    no_compile: bool = False
    seed: int = 0
    log_every: int | None = None
    save_every_tokens: int | None = None
    ckpt_every_tokens: int | None = None
    eval_every: int | None = None
    val_tokens: int | None = None
    dry_run: bool = False


@dataclass(frozen=True)
class Benchmark:
    """Compare registered kernels on matched input, using the C2K engine."""

    model: str
    profile: str
    mix_json: Path
    val_bin: Path | None = None
    out_dir: Path | None = None
    steps: int = 20
    warmup_steps: int = 0
    ops: str | None = None
    variants: str | None = None
    baseline_pin: tuple[str, ...] = ()
    seed: int = 0
    loss_tol: float = 0.02
    no_compile: bool = False
    dry_run: bool = False


EXPERIMENTS = {"l1": L1, "c2k": C2K, "benchmark": Benchmark}
_MODULES = {L1: "trainer_core.l1.train_dual", C2K: "trainer_core.train",
            Benchmark: "trainer_core.benchmark"}


def worker_args(recipe: L1 | C2K | Benchmark) -> list[str]:
    """Serialize typed fields to the existing workers without shell interpolation."""
    args = []
    for field, value in asdict(recipe).items():
        # L1.model_json compiles to the validated width. Do not let workers
        # reread a mutable path between planning and execution.
        if field in ("dry_run", "model_json") or value is None:
            continue
        name = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            if value:
                args.append(name)
        else:
            for v in value if isinstance(value, tuple) else (value,):
                args.extend([name, str(v)])
    return args


def plan(recipe: L1 | C2K | Benchmark) -> dict:
    """A portable configuration digest and the exact invocation on this host.

    The digest identifies launch arguments. The worker checks the actual
    corpus and code and binds those digests to the checkpoint on every start.
    """
    module = _MODULES[type(recipe)]
    args = worker_args(recipe)
    encoded = json.dumps([module, *args], separators=(",", ":")).encode()
    cmd = [sys.executable, "-B", "-u", "-m"]
    result = {"module": module, "config_sha256": hashlib.sha256(encoded).hexdigest()}
    if isinstance(recipe, L1):
        result.update(ranks=recipe.ranks, accumulation=recipe.accumulation,
                      architecture_sha256=R1Architecture(recipe.refinement).digest,
                      slots_per_update=recipe.global_rows * CONTEXT)
        if recipe.ranks > 1:
            # Prevent torchrun from consuming trainer option prefixes such as --run.
            cmd.extend(["torch.distributed.run", "--standalone", "--local-addr=127.0.0.1",
                        f"--nproc-per-node={recipe.ranks}",
                        "-m", "--"])
    elif recipe.steps is not None and recipe.steps < 1:
        raise ValueError("steps must be positive")
    result["argv"] = [*cmd, module, *args]
    return result

