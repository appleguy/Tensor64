"""Resolve the data-only N1 study without loading a model or submitting work."""

import hashlib
import json
import math
import re
import tomllib
from pathlib import Path, PurePosixPath

_HISTORICAL_MANIFEST = "3d83caf8e20dd644c045f8ee1669be00a40b7dc1126e8c73dbc07edace3847c8"
_GIT_ID = r"(?:[0-9a-f]{40}|[0-9a-f]{64})"
_GEOMETRY_ENV = {
    "T64_PREGATE": "1", "T64_SHARED_FFN": "128", "T64_EXPERTS": "256",
    "T64_EXPERT_HIDDEN": "64", "T64_TOPK": "32", "T64_EXPERT_FORM": "hybrid",
    "T64_HYBRID_SHARED": "32",
}
_SHARED_ENV = {
    "T64_PREGATE", "T64_SHARED_FFN", "T64_EXPERTS", "T64_EXPERT_HIDDEN",
    "T64_TOPK", "T64_FUSED_ATTN", "T64_EXPERT_FORM", "T64_EXPERT_GAIN",
    "T64_HYBRID_SHARED", "T64_TILE", "T64_ROUTE_CLAMP",
}
_ARMS = {
    "ctrl": {"T64_PASS_BIAS": "0", "T64_KEEP": "0"},
    "passbias": {"T64_PASS_BIAS": "1", "T64_KEEP": "0"},
    "keep8": {"T64_PASS_BIAS": "0", "T64_KEEP": "8"},
}


def _fields(value, expected, where):
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a table")
    unknown = value.keys() - expected
    missing = expected - value.keys()
    if unknown or missing:
        raise ValueError(f"{where}: unknown {sorted(unknown)}, missing {sorted(missing)}")


def _hex(value, pattern, name):
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"{name} must be a full lowercase hexadecimal ID")
    return value


def _path(value, name, *, absolute):
    if not isinstance(value, str) or not value or re.search(r"[\s\\\x00-\x1f\x7f]", value):
        raise ValueError(f"{name} must be a canonical POSIX path")
    path = PurePosixPath(value)
    if (path.is_absolute() != absolute or not path.name or ".." in path.parts
            or value.startswith("//") or path.as_posix() != value):
        raise ValueError(f"{name} must be a canonical POSIX path")
    return path


def resolve(study_path, arm, *, commit, graph_sha, data_sha):
    """Return the arm config and SHA-256 run ID.

    The caller supplies the full Git object ID of the verified graph project,
    the graph artifact SHA-256 and the SHA-256 computed from the packed-data
    manifest. Each model entry separately pins its trainer commit. This study
    only supports the historical Job 42 packed-data manifest.

    Before importing Tensor64 modules, the launcher must remove every ambient
    T64_* variable and apply exactly result["env"]. It must also pass the
    resolved execution and optimizer settings. Output paths are relative to the
    directory for result["run_id"]. They name required artifacts, not receipts.
    """
    commit = _hex(commit, _GIT_ID, "commit")
    graph_sha = _hex(graph_sha, r"[0-9a-f]{64}", "graph_sha")
    data_sha = _hex(data_sha, r"[0-9a-f]{64}", "data_sha")
    if arm not in _ARMS:
        raise ValueError(f"Unknown arm {arm!r}")
    with Path(study_path).open("rb") as source:
        study = tomllib.load(source)
    _fields(study, {"graph_id", "updates", "seed", "data", "optimizer", "execution",
                    "env", "outputs", "arms"}, "study")
    _fields(study["data"], {"path", "order", "context", "global_rows", "micro_rows",
                            "historical_manifest_sha256"}, "data")
    _fields(study["optimizer"], {"name", "schedule", "lr", "lr_final", "warmup",
                                 "start_step"}, "optimizer")
    _fields(study["execution"], {"backend", "writer", "bucket_mb", "checkpoint_every",
                                 "qat", "qat_start", "world", "grouped", "gqa"}, "execution")
    _fields(study["outputs"], {"checkpoint", "doc128", "doc256", "doc512", "gate5",
                               "ordered_routes", "packed_image"}, "outputs")
    if study["graph_id"] != "N1_32x3":
        raise ValueError("Unsupported graph identity")
    if type(study["seed"]) is not int or not 0 <= study["seed"] < 2**32:
        raise ValueError("Invalid seed")
    if type(study["updates"]) is not int or study["updates"] < 1:
        raise ValueError("Invalid update count")
    opt = study["optimizer"]
    if opt["name"] != "muon" or opt["schedule"] != "cosine":
        raise ValueError("Unsupported optimizer or schedule")
    if (any(type(opt[key]) not in (int, float) or not math.isfinite(opt[key])
            for key in ("lr", "lr_final"))
            or not 0 <= opt["lr_final"] <= opt["lr"] or opt["lr"] <= 0):
        raise ValueError("Invalid learning rate")
    if (type(opt["warmup"]) is not int or not 0 <= opt["warmup"] <= study["updates"]
            or type(opt["start_step"]) is not int or opt["start_step"] != 1):
        raise ValueError("Invalid training interval")
    output_paths = [_path(path, f"outputs.{key}", absolute=False)
                    for key, path in study["outputs"].items()]
    if (len(set(output_paths)) != len(output_paths)
            or any(parent in output_paths for path in output_paths for parent in path.parents)):
        raise ValueError("Output paths must name distinct files")

    data = study["data"]
    _path(data["path"], "data.path", absolute=True)
    if data["historical_manifest_sha256"] != _HISTORICAL_MANIFEST or data_sha != _HISTORICAL_MANIFEST:
        raise ValueError("data_sha must match the historical Job 42 manifest")
    execution = study["execution"]
    if (execution["qat"] != "none" or type(execution["qat_start"]) is not int
            or execution["qat_start"] != 0 or execution["writer"] != "pinned"
            or any(type(execution[k]) is not int or execution[k] < 1
                   for k in ("checkpoint_every", "bucket_mb"))):
        raise ValueError("Unsupported execution settings")
    geometry = (data["context"], data["global_rows"], data["micro_rows"], execution["world"])
    if (data["order"] != "manifest-order" or any(type(n) is not int for n in geometry)
            or geometry != (512, 64, 16, 1)):
        raise ValueError("Historical geometry requires c512, 64 rows and microbatch 16 on one rank")
    if execution["backend"] != "torch" or execution["grouped"] is not True or execution["gqa"] is not True:
        raise ValueError("N1 requires the grouped GQA Torch path")

    _fields(study["env"], _SHARED_ENV, "env")
    env = study["env"]
    if any(not isinstance(v, str) or not v or "\x00" in v for v in env.values()):
        raise ValueError("Environment values must be non-empty strings without NUL")
    if any(env[key] != value for key, value in _GEOMETRY_ENV.items()):
        raise ValueError("Environment geometry does not match the N1 top-32 study")
    if not re.fullmatch(r"[1-9][0-9]*", env["T64_TILE"]) or env["T64_FUSED_ATTN"] not in {"0", "1"}:
        raise ValueError("Invalid T64_TILE or T64_FUSED_ATTN")
    for key in ("T64_EXPERT_GAIN", "T64_ROUTE_CLAMP"):
        try:
            number = float(env[key])
        except ValueError:
            raise ValueError(f"{key} must be a positive finite number") from None
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"{key} must be a positive finite number")
    _fields(study["arms"], _ARMS.keys(), "arms")
    for name, variant in study["arms"].items():
        _fields(variant, {"model", "env"}, f"arms.{name}")
        _fields(variant["model"], {"job", "name", "repository", "tag", "commit"},
                f"arms.{name}.model")
        _path(variant["model"]["repository"], f"arms.{name}.model.repository", absolute=True)
        _hex(variant["model"]["commit"], _GIT_ID, f"arms.{name}.model.commit")
        _fields(variant["env"], _ARMS[name].keys(), f"arms.{name}.env")
        if variant["env"] != _ARMS[name]:
            raise ValueError(f"arms.{name}.env does not match its routing variant")

    model = study.pop("arms")[arm]["model"]
    env = env | _ARMS[arm] | {
        "T64_CONTEXT": str(data["context"]),
        "T64_GLOBAL_ROWS": str(data["global_rows"]),
        "T64_MICRO_ROWS": str(data["micro_rows"]),
        "T64_OPT": study["optimizer"]["name"],
    }
    resolved = dict(study, env=env, model=model, arm=arm, commit=commit,
                    graph_sha=graph_sha, data_sha=data_sha)
    canonical = json.dumps(resolved, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return dict(resolved, run_id=hashlib.sha256(canonical.encode("utf-8")).hexdigest())
