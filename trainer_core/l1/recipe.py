"""The L1 experiment schema. Importing this module does not initialize CUDA."""
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Literal

from .architecture import R1Architecture


@dataclass(frozen=True)
class L1:
    """Train a three-pass R1. Defaults match the dual 4090 continuation."""

    data: Path
    """Directory with manifest.json and train.npy."""
    manifest_sha256: str
    """SHA-256 of the exact manifest, including tokenizer and row file pins."""
    run: Path
    """A new directory, or the existing directory for an exact resume."""
    steps: int
    """Absolute stopping update, including any completed updates."""
    ranks: Literal[1, 2] = 2
    device: Literal["cuda", "cpu"] = "cuda"
    backend: Literal["torch", "ddp", "ada", "ada-tiled"] = "ada-tiled"
    """torch uses manual SUM, ddp overlaps SUM, ada fuses routing, ada-tiled also changes GEMM order."""
    global_rows: int = 256
    """Global rows per update. Each row has 128 input slots."""
    micro: int = 128
    """Rows in one forward per rank. Accumulation is inferred."""
    refinement: Literal[64, 128] | None = None
    """Width of the shared refinement. Defaults to F128 when no program is supplied."""
    model_json: Path | None = field(default=None, compare=False)
    """Canonical L1 architecture document. Must agree with any explicit refinement."""
    bucket: int = 25
    """Dense DDP bucket capacity in MiB."""
    writer: Literal["sync", "native", "pinned"] = "pinned"
    checkpoint_every: int = 128
    """Updates between durable save requests. First and last are always saved."""
    seed: int = 73
    resume: bool = False
    qat: Literal["none", "w4", "full"] = "none"
    qat_start: int = 0
    """First absolute update with fake quantization enabled."""
    trace_steps: int = 0
    """Number of torch.profiler steps per rank after warmup. Zero disables tracing."""
    trace_wait: int = 3
    """Initial updates to skip, followed by one profiler warmup update."""
    dry_run: bool = False
    """Print the resolved command, batch geometry and configuration digest only."""

    def __post_init__(self):
        if not re.fullmatch("[a-f0-9]{64}", self.manifest_sha256):
            raise ValueError("manifest_sha256 must be 64 lowercase hex digits")
        if self.ranks not in (1, 2) or self.device not in ("cpu", "cuda"):
            raise ValueError("expected one or two local ranks on CPU or CUDA")
        if self.model_json is not None:
            parsed = R1Architecture.from_document(json.loads(self.model_json.read_bytes()))
            if self.refinement is not None and parsed.refinement != self.refinement:
                raise ValueError("model document and requested refinement disagree")
            object.__setattr__(self, "refinement", parsed.refinement)
        elif self.refinement is None:
            object.__setattr__(self, "refinement", 128)
        R1Architecture(self.refinement)
        if min(self.steps, self.micro, self.global_rows, self.checkpoint_every, self.bucket) < 1:
            raise ValueError("step, batch, bucket and save sizes must be positive")
        if self.global_rows % (self.micro * self.ranks):
            raise ValueError("global_rows must be divisible by micro times ranks")
        if self.backend not in ("torch", "ddp", "ada", "ada-tiled"):
            raise ValueError("unknown trainer backend")
        if self.writer not in ("sync", "native", "pinned"):
            raise ValueError("unknown checkpoint writer")
        if self.device == "cpu" and (self.backend.startswith("ada") or self.writer == "pinned"):
            raise ValueError("CPU runs require torch or ddp and a native or sync writer")
        if self.backend == "ddp" and self.ranks == 1:
            raise ValueError("use torch for a single device without fused routing")
        if self.qat not in ("none", "w4", "full") or self.qat_start < 0 or (self.qat == "none" and self.qat_start):
            raise ValueError("invalid QAT schedule")
        if min(self.trace_steps, self.trace_wait) < 0:
            raise ValueError("profiler lengths must be nonnegative")

    @property
    def accumulation(self) -> int:
        return self.global_rows // (self.micro * self.ranks)

