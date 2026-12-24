"""Score one pinned doc panel through a checkpoint-backed Keras N1 graph.

The checkpoint must be the training export with a bare R1 state dict and
identity pins matching the graph and resolved arm configuration.
Run one fresh worker per arm and context width with exactly one visible CUDA GPU.
"""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from n1stack.manifest import verify_sources
from training.identity import check_arm

BUCKETS = (0, 16, 32, 64, 96, 128, 256, 384, 512)
# Frozen document panels, each built from the same 8,192 held-out starts.
# Values are the whole .npy SHA-256, row count and valid-target count.
PANELS = {
    128: ("3f67dee2aa6fedf923e06b4f5386b83ccc386b5584873a0e318494180e21c8cb", 8192, 1048061),
    256: ("05258a0b37f46fbe971231b6205ef3fea46171d6e2fbb1ccfdd7d721c037f0ed", 8192, 2074373),
    512: ("b2582fc311748722d823d9c000a0e5ab1ed6843f5f528407fa017d950cb2d506", 8192, 3922922),
}
WIDTHS = tuple(PANELS)
EXPORT_PINS = ("run_id", "graph_sha", "binding_sha", "commit", "data_sha",
               "trainer_commit", "trainer_tag")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hash_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_pin(path, expected, label):
    require(isinstance(expected, str) and re.fullmatch(r"[a-f0-9]{64}", expected),
            f"invalid {label} SHA-256")
    require(hash_file(path) == expected, f"{label} SHA-256 mismatch")


def check_checkpoint(state, arm):
    require(isinstance(state, dict) and isinstance(state.get("model"), dict) and state["model"],
            "expected checkpoint with nonempty bare model state dict")
    pins = {key: arm[key] for key in ("run_id", "graph_sha", "binding_sha")} | arm["revision"]
    for key in EXPORT_PINS:
        require(state.get(key) == pins[key], f"checkpoint {key} identity mismatch")
    resolved = arm["resolved"]
    progress = state.get("progress")
    require(isinstance(progress, (list, tuple)) and len(progress) == 4 and
            all(type(value) is int and value >= 0 for value in progress),
            "checkpoint progress must contain four nonnegative integers")
    cursor, step, live, supervised = progress
    require(0 < step <= resolved["updates"] and cursor == step * resolved["data"]["global_rows"] and
            0 < supervised <= live <= cursor * resolved["data"]["context"],
            "checkpoint progress disagrees with resolved training geometry")
    return list(progress)


def validate_panel(rows, *, width=None):
    import numpy as np

    require(rows.ndim == 3 and rows.shape[0] > 0 and rows.shape[1] == 5 and
            rows.shape[2] in WIDTHS and rows.dtype == np.dtype("<i2"),
            "panel must have shape (rows, 5, 128/256/512) and little-endian int16 data")
    if width is not None:
        require(width in PANELS and rows.shape[2] == width,
                "panel width differs from the declared width")
        _, expected_rows, expected_targets = PANELS[width]
        require(len(rows) == expected_rows, "panel row count differs from the frozen panel")
        mask = rows[:, 4]
        require(np.all((mask == 0) | (mask == 1)) and int(mask.sum()) == expected_targets,
                "panel mask or target count differs from the frozen panel")


def read_panel(path, width, expected_sha):
    import numpy as np

    require(width in PANELS and expected_sha == PANELS[width][0],
            "panel SHA-256 pin differs from the frozen panel for the declared width")
    verify_pin(path, expected_sha, "panel")
    rows = np.load(path, allow_pickle=False, mmap_mode="r")
    validate_panel(rows, width=width)
    return rows


def score_rows(model, rows, device, micro):
    """Return archived score arrays, with exactly one forward per microbatch."""
    import numpy as np
    import torch
    from torch.nn import functional as F

    validate_panel(rows)
    require(type(micro) is int and micro > 0, "microbatch size must be positive")
    require(device.type in {"cpu", "cuda"}, "expected CPU or CUDA scoring device")
    require(all(tensor.device == device for tensor in (*model.parameters(), *model.buffers())),
            "model is on the wrong scoring device")
    model.eval()
    n = len(rows)
    nll = np.zeros(n, dtype=np.float64)
    targets = np.zeros(n, dtype=np.int64)
    bucket_nll = np.zeros((n, len(BUCKETS) - 1), dtype=np.float64)
    bucket_targets = np.zeros((n, len(BUCKETS) - 1), dtype=np.int64)
    edges = torch.tensor(BUCKETS[1:-1], device=device)
    with torch.no_grad():
        for start in range(0, n, micro):
            section = slice(start, start + micro)
            batch = torch.as_tensor(rows[section].astype(np.int64), device=device)
            x, y, segment, pos, mask = batch.unbind(1)
            require(torch.all((mask == 0) | (mask == 1)).item(), "panel mask must be binary")
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits, _ = model(x, segment, pos)
            require(logits.device == device and logits.shape[:2] == x.shape,
                    "unexpected logits device or shape")
            ce = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(),
                                 reduction="none").view_as(y).double() * mask
            nll[section] = ce.sum(1).cpu().numpy()
            targets[section] = mask.sum(1).cpu().numpy()
            position_bucket = torch.bucketize(pos.clamp(min=0), edges, right=True)
            membership = F.one_hot(position_bucket, len(BUCKETS) - 1).double() * mask[..., None]
            bucket_nll[section] = (membership * ce[..., None]).sum(1).cpu().numpy()
            bucket_targets[section] = membership.sum(1).long().cpu().numpy()
    require(np.isfinite(nll).all() and targets.sum() > 0, "empty or nonfinite panel score")
    window_sha = np.array([
        int.from_bytes(hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest()[:8], "big")
        for row in rows
    ], dtype=np.uint64)
    return dict(nll=nll, targets=targets, window_sha=window_sha,
                bucket_nll=bucket_nll, bucket_targets=bucket_targets)


def write_score(path, arrays, meta):
    import numpy as np

    dest = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(dest.name)
    try:
        with dest:
            np.savez(dest, **arrays, meta=np.array(json.dumps(meta, allow_nan=False)))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def study_metadata(resolved):
    """Keep Compass recipe labels bound to the canonical resolved run identity."""
    if resolved.get("study") != "n1-compass":
        return {}
    require(resolved.get("arm") == "ctrl" and resolved.get("variant") in ("ce", "kd1"),
            "invalid Compass study or variant")
    return {"study": resolved["study"], "variant": resolved["variant"]}


def run(args):
    arm = check_arm(args.arm_dir)
    raw, resolved = arm["graph"].decode(), arm["resolved"]
    study = study_metadata(resolved)
    verify_pin(args.checkpoint, args.checkpoint_sha, "checkpoint")
    protected = {path.resolve() for path in (
        args.panel, args.checkpoint, args.arm_dir / "model.keras.json", args.arm_dir / "resolved.json"
    )}
    destination = args.out.resolve()
    require(destination not in protected and args.l1.resolve() not in destination.parents,
            "output would replace a scoring input")
    require(args.micro > 0, "microbatch size must be positive")
    width = args.width
    rows = read_panel(args.panel, width, args.panel_sha)

    require(not any(name == "keras" or name == "l1" or name.startswith(("l1.", "trainer_core.l1"))
                    for name in sys.modules), "use a fresh worker for each arm and context width")
    require(args.l1.name == "l1", "--l1 must point to the trusted l1 package")
    sources = verify_sources(args.l1, trainer_commit=resolved["model"]["commit"])
    for name in tuple(os.environ):
        if name.startswith("T64_"):
            del os.environ[name]
    os.environ.update(resolved["env"])
    os.environ.update(T64_CONTEXT=str(width), KERAS_BACKEND="torch")
    sys.path.insert(0, str(args.l1.resolve().parent))

    import torch
    from n1stack.blocks import executable

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    progress = check_checkpoint(state, arm)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "scoring requires exactly one visible CUDA GPU")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    library = importlib.import_module("l1.model")
    require(Path(library.__file__).resolve() == args.l1.resolve() / "model.py"
            and library.CONTEXT == width, "wrong trainer source or context")
    expert = "ragged.py" if library.TILE == 1 else "tiled.py"
    sources[expert] = hash_file(args.l1 / expert)
    base = library.R1(gqa=True, grouped=True, backend="torch").to(device)
    base.load_state_dict(state["model"], strict=True)
    del state
    model = executable(raw, base.eval(), engine="keras")
    arrays = score_rows(model, rows, device, args.micro)
    count = int(arrays["targets"].sum())
    require(count == PANELS[width][2], "scored target count differs from the frozen panel")
    meta = dict(ckpt=args.checkpoint.name, ckpt_sha256=args.checkpoint_sha, progress=progress,
                set=args.panel.name, set_sha256=args.panel_sha, width=width,
                layout=[str(library.EXPERTS), str(library.EXPERT_HIDDEN), str(library.TOPK)],
                buckets=list(BUCKETS), mean_nll=float(arrays["nll"].sum() / count), targets=count,
                scorer=hash_file(Path(__file__)), run_id=resolved["run_id"],
                graph_sha=arm["graph_sha"], binding_sha=arm["binding_sha"],
                resolved_sha=arm["resolved_sha"], arm=arm["arm"], engine="keras",
                source=sources, torch=str(torch.__version__), micro=args.micro, **arm["revision"], **study)
    write_score(args.out, arrays, meta)
    return {key: meta[key] for key in ("progress", "width", "layout", "mean_nll", "targets")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("arm-dir", "checkpoint", "l1", "panel", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("panel-sha", "checkpoint-sha"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--width", required=True, type=int, choices=WIDTHS)
    parser.add_argument("--micro", type=int, default=32)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args), allow_nan=False))
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(1, f"Scoring failed: {exc}\n")


if __name__ == "__main__":
    main()
