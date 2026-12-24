"""Preserve the production scalar trace and independently verify row identities.

The original trainer digested 256 rows but consumed 64. Jobs 79 and 92 saved
the actual 64-row digests and a copy of job 42 losses. Their own floating-point
trajectories differ from the production run and stay visible as diagnostics.
"""
import hashlib
import json
from pathlib import Path

from n1stack.parity import FIELDS, read_trace

LOG_SHA = "dc5ab324f01ecf3d26f01f4ec21699cce0d965bdcd6f9f44cca65354471bda59"
CONTROL_SHA = "e4e4570686b9c646bbc2be59b5a334d51a11a18ba9219ef9fd42fb5897fce3e6"
CONTROL_FILE = Path("evidence/job42-prefix.jsonl")
UPDATES = 222


def require(ok, message):
    if not ok:
        raise ValueError(message)


def project(body):
    """Extract only the pinned public-safe metadata, scalar metrics and batch digests."""
    require(hashlib.sha256(body).hexdigest() == LOG_SHA, "wrong production log")
    records = list(map(json.loads, body.splitlines()))
    source = records[0]
    updates = [x for x in records if x["event"] == "update"]
    require(source["event"] == "initializing" and [x["step"] for x in updates] == list(range(1, 4097)),
            "incomplete production log")
    header = {"event": "config", "job": 42, "log_sha256": LOG_SHA,
              "source": source["implementation"]["model.py"],
              **{key: source[key] for key in ("manifest", "ctx", "global_rows", "micro", "seed",
                                             "torch", "opt", "schedule", "moe", "passes")}}
    rows = [{"batch_sha256_rows": 256,
             **{key: item[key] for key in ("event", "step", "live_inputs", "batch_sha256", *FIELDS)}}
            for item in updates[:UPDATES]]
    return b"".join((json.dumps(item, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
                    for item in (header, *rows))


def production_trace(path, arm, benchmark, benchmark_path, *, data):
    """Link the narrow production log to both batch widths and the pinned benchmark.

    Only the post-run, weights-free reader may use data=None. It recomputes the
    scalar and exact batch comparisons using archived attestation of the wide hash.
    """
    body = Path(path).read_bytes()
    require(hashlib.sha256(body).hexdigest() == CONTROL_SHA, "wrong job 42 reference")
    header, *records = map(json.loads, body.splitlines())
    raw = arm["resolved"]
    inputs, opt = raw["data"], raw["optimizer"]
    config, *steps = map(json.loads, Path(benchmark_path).read_bytes().splitlines())
    steps = [x for x in steps if x["event"] == "step"]
    require(arm["arm"] == "ctrl" and header["job"] == raw["model"]["job"] == 42
            and header["manifest"] == raw["data_sha"] and header["log_sha256"] == LOG_SHA
            and header["source"] == config["source"] and header["torch"] == config["torch"]
            and header["moe"] == [256, 64, 32] and header["passes"] == 3
            and header["seed"] == raw["seed"] and header["ctx"] == inputs["context"]
            and header["global_rows"] == inputs["global_rows"] == 64
            and header["micro"] == inputs["micro_rows"] and header["opt"] == opt["name"]
            and header["schedule"] == {"kind": opt["schedule"], "lr": opt["lr"], "warmup": opt["warmup"],
                                      "lr_final": opt["lr_final"], "start_step": opt["start_step"],
                                      "updates": raw["updates"], "end_step": raw["updates"]},
            "wrong production recipe")
    rows = read_trace(path, updates=UPDATES, data=data, rows=inputs["global_rows"])
    require(len(rows) == len(records) == len(benchmark) == len(steps) == UPDATES,
            "wrong reference length")
    for row, legacy, other, step in zip(rows, records, benchmark, steps, strict=True):
        require(step["step"] == row["step"] == other["step"] and step["ref_loss"] == row["loss"]
                and row["valid_targets"] == other["valid_targets"] and row["lr"] == other["lr"]
                and legacy["batch_sha256_rows"] == 256 and other["batch_evidence"] == "recorded_exact",
                "job 42 and benchmark references disagree")
        if data is not None:
            require(row["batch_evidence"] == "recomputed" and row["batch_sha"] == other["batch_sha"],
                    "wide and actual batch identities disagree")
        row.update(batch_sha=other["batch_sha"], batch_evidence="recomputed", live_inputs=legacy["live_inputs"])
    return rows


def metadata():
    return {"job": 42, "log_sha256": LOG_SHA, "projection_sha256": CONTROL_SHA,
            "updates": UPDATES, "legacy_rows_verified": 256, "actual_rows_verified": 64,
            "scope": "Production scalars and batch identities. No reference checkpoint-state comparison."}
