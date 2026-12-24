"""Qualify an exact bounded N1 ctrl restart, optionally against a pinned 222-step trace."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import stat
import pickle
import re
from types import SimpleNamespace

from experiments import control_reference
from n1stack.parity import FIELDS, Policy, compare, read_trace
from training.identity import atomic_json, check_arm, sha256_file

BASELINES = {
    "0c4817cd2f9f0686521697e5beb405c9ff0bc0f4561be0a1293550e2c46c6615": "79",
    "4070dbc00932d875ec858e05afd4a0d3baf674fb49c7b556ab8769248420de77": "92",
}
SMALL_ABS_DELTA = 1e-6


class EvidenceError(ValueError):
    """A fixed diagnostic safe to include in an evidence receipt."""


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def positive_seconds(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def throughput(rows, invocation_seconds=None):
    """Keep kernel/update timings separate from elapsed invocation time."""
    result = {}
    for field in ("seconds", "step_seconds", "wall_seconds"):
        timed = [row for row in rows if positive_seconds(row.get(field))]
        if timed and len(timed) == len(rows):
            seconds = math.fsum(row[field] for row in timed)
            targets = sum(row["valid_targets"] for row in timed)
            result[field] = {"updates": len(rows), "targets": targets, "seconds": seconds,
                             "targets_per_second": targets / seconds}
    if rows and positive_seconds(invocation_seconds):
        targets = sum(row["valid_targets"] for row in rows)
        result["invocation_wall"] = {
            "first_step": rows[0]["step"], "last_step": rows[-1]["step"],
            "updates": len(rows), "targets": targets, "seconds": invocation_seconds,
            "targets_per_second": targets / invocation_seconds,
        }
    return result or None


def require_sha(value, label):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value),
            f"invalid {label} SHA-256")


def load_json(path):
    return json.loads(path.read_bytes())


def run_trace(path, steps):
    rows = []
    for step, line in enumerate(path.read_bytes().splitlines(), start=1):
        original = json.loads(line)
        require(type(original["step"]) is int and original["step"] == step,
                "training trace must cover every sequential update from 1")
        count, live = original["valid_targets"], original["live_inputs"]
        require(type(count) is int and type(live) is int and 0 < count <= live,
                f"invalid target or live input count at update {step}")
        require(all(type(original[field]) in (float, int) and math.isfinite(original[field])
                    and original[field] >= 0 for field in FIELDS[1:]),
                f"invalid training scalar at update {step}")
        digest = original["batch_sha256"]
        require_sha(digest, f"step {step} exact batch")
        timing = {field: original[field] for field in ("seconds", "step_seconds", "wall_seconds")
                  if field in original and positive_seconds(original[field])}
        rows.append({**{key: original[key] for key in ("step", "live_inputs", *FIELDS)}, **timing,
                     "batch_sha": digest, "batch_evidence": "recorded_exact"})
    require(len(rows) == steps, f"expected exactly {steps} updates from the beginning")
    return rows


def progress_of(rows, row_count):
    return [len(rows) * row_count, len(rows), sum(row["live_inputs"] for row in rows),
            sum(row["valid_targets"] for row in rows)]


def state_sha(value):
    """Hash typed optimizer/RNG content, independent of dictionary and archive order."""
    import torch

    digest = hashlib.sha256()

    def frame(payload):
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)

    def visit(item):
        if torch.is_tensor(item):
            require(item.layout == torch.strided and item.device.type == "cpu",
                    "checkpoint state must use dense CPU tensors")
            frame(b"tensor")
            frame(json.dumps([str(item.dtype), list(item.shape)]).encode())
            frame(item.detach().contiguous().reshape(-1).view(torch.uint8).numpy())
        elif isinstance(item, dict):
            require(all(type(key) in (int, str) for key in item), "unsupported state key")
            frame(b"dict")
            frame(str(len(item)).encode())
            for key in sorted(item, key=lambda key: (type(key).__name__, key)):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            frame(type(item).__name__.encode())
            frame(str(len(item)).encode())
            for member in item:
                visit(member)
        else:
            require(type(item) in (int, float, str, bool, type(None)) and
                    (type(item) is not float or math.isfinite(item)), "unsupported state value")
            frame(b"scalar")
            frame(json.dumps(item, allow_nan=False).encode())

    visit(value)
    return digest.hexdigest()


def checkpoint_metadata(path, identity, progress):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    meta = state["n1"]
    require(meta["identity"] == identity and meta["progress"] == progress,
            "Lightning checkpoint identity or progress mismatch")
    require_sha(meta["next_batch"], "checkpoint next batch")
    sparse = meta["sparse"]
    rng = {key: meta[key] for key in ("rng", "cuda_rng")}
    optimizers = state.get("optimizer_states")
    require(isinstance(sparse, dict) and set(sparse) == {"m", "v", "t"} and
            all(torch.is_tensor(value) and value.numel() > 0 for value in sparse.values()) and
            all(torch.is_tensor(value) and value.dtype == torch.uint8 and
                value.ndim == 1 and value.numel() > 0 for value in rng.values()) and
            isinstance(optimizers, list) and len(optimizers) == 2 and
            all(isinstance(optimizer, dict) and isinstance(optimizer.get("state"), dict)
                and bool(optimizer["state"]) and isinstance(optimizer.get("param_groups"), list)
                and bool(optimizer["param_groups"]) for optimizer in optimizers),
            "checkpoint lacks restart optimizer or RNG evidence")
    require(isinstance(state.get("state_dict"), dict) and bool(state["state_dict"]),
            "checkpoint lacks model state")
    hashes = {"dense_optimizer_sha256": state_sha(
                  [{key: optimizer[key] for key in ("state", "param_groups")} for optimizer in optimizers]),
              "sparse_state_sha256": state_sha(sparse), "rng_state_sha256": state_sha(rng),
              "next_batch_sha256": meta["next_batch"]}
    return meta, state["state_dict"], hashes


def matched_path(raw, expected):
    # The original receipt may name an absolute path on another host. Never open it.
    reported = Path(raw)
    require(reported.parts[-2:] == (expected.parent.name, expected.name),
            f"receipt does not name {expected.name}")
    require(not expected.parent.is_symlink() and stat.S_ISREG(expected.lstat().st_mode),
            f"invalid checkpoint or export file {expected.name}")
    return expected


def read_run(folder, arm, steps, *, resumed=False):
    import torch
    from training.module import state_digest

    folder = folder.resolve()
    run = load_json(folder / "identity.json")
    identity, args = run["identity"], run["args"]
    receipt = load_json(folder / "receipt.json")
    resolved = arm["resolved"]
    expected = {**{key: arm[key] for key in ("run_id", "graph_sha", "binding_sha", "resolved_sha", "arm")},
                **arm["revision"], "data_digest": resolved["data_sha"]}
    require(all(identity.get(key) == value == receipt.get(key) for key, value in expected.items()),
            "run, receipt, graph or data identity mismatch")
    require(identity["seed"] == resolved["seed"] and identity["engine"] == "keras"
            and args["accelerator"] == "gpu", "qualification requires the resolved Keras GPU arm")
    require(run["data"]["full_hash"] is True and run["data"]["manifest_sha"] == resolved["data_sha"],
            "run lacks full packed-data verification")
    require_sha(run["data"]["train_sha"], "packed training file")
    require(args["stop_after"] == receipt["step"] == steps
            and receipt["updates"] == resolved["updates"] >= steps
            and receipt["status"] == ("complete" if steps == resolved["updates"] else "partial")
            and run["versions"] == receipt["versions"] and identity["torch"] == run["versions"]["torch"],
            "run and receipt completion metadata disagree")

    trace_path = folder / "steps.jsonl"
    traces = run_trace(trace_path, steps)
    row_count = resolved["data"]["global_rows"]
    context = resolved["data"]["context"]
    require(all(row["live_inputs"] <= row_count * context for row in traces),
            "trace exceeds resolved batch geometry")
    progress = progress_of(traces, row_count)
    require(receipt["progress"] == progress and
            receipt["losses"] == [{key: row[key] for key in ("step", "loss", "grad_norm")}
                                  for row in traces],
            "receipt progress or loss transcript disagrees with trace")

    final = matched_path(receipt["lightning_ckpt"], folder / "checkpoints" / f"step-{steps:08d}.ckpt")
    require(final.stat().st_size == receipt["checkpoint_bytes"], "checkpoint byte size mismatch")
    final_meta, checkpoint_weights, final_hashes = checkpoint_metadata(final, identity, progress)
    export = matched_path(receipt["export"], folder / "export" / "model.pt")
    require_sha(receipt["export_sha256"], "export")
    require(sha256_file(export) == receipt["export_sha256"], "export hash mismatch")
    state = torch.load(export, map_location="cpu", weights_only=True, mmap=True)
    export_identity = {key: expected[key] for key in ("run_id", "graph_sha", "binding_sha", *arm["revision"])}
    require(all(state.get(key) == value for key, value in export_identity.items())
            and state["progress"] == progress, "export metadata mismatch")
    require(isinstance(state["model"], dict) and bool(state["model"]), "export has no model weights")
    require(set(checkpoint_weights) == {"model." + key for key in state["model"]}
            and all(torch.is_tensor(tensor) and tensor.dtype == checkpoint_weights["model." + key].dtype
                    and torch.equal(tensor, checkpoint_weights["model." + key])
                    for key, tensor in state["model"].items()),
            "export weights differ from final Lightning checkpoint")
    model_sha = state_digest(SimpleNamespace(state_dict=lambda: state["model"]),
                             SimpleNamespace(state_dict=lambda: final_meta["sparse"]))
    require(model_sha == receipt["model_state_sha256"], "model and sparse state digest mismatch")

    restart = None
    step4 = folder / "checkpoints" / "step-00000004.ckpt"
    if resumed:
        require(isinstance(args["resume"], str), "missing step-4 resume argument")
        matched_path(args["resume"], step4)
        restart_progress = progress_of(traces[:4], row_count)
        initial_meta, _, initial_hashes = checkpoint_metadata(step4, identity, restart_progress)
        require(initial_meta["next_batch"] == traces[4]["batch_sha"],
                "step-4 checkpoint next batch disagrees with update 5")
        restart = {"step": 4, "checkpoint_sha256": sha256_file(step4),
                   "progress": restart_progress, **initial_hashes}
        loaded = receipt.get("restart")
        require(isinstance(loaded, dict) and all(loaded.get(key) == restart[key] for key in
                ("checkpoint_sha256", "progress", "next_batch_sha256")),
                "missing or mismatched observed restart receipt")
        restart["evidence"] = "load_receipt_and_checkpoint"

    else:
        require(args["resume"] is None and receipt.get("restart") is None,
                "expected uninterrupted training")
    return {
        "identity": identity, "data": run["data"], "versions": run["versions"], "traces": traces,
        "evidence": {"progress": progress, "model_state_sha256": model_sha, "restart": restart,
                     **final_hashes,
                     "throughput": {
                         "trace": throughput(traces),
                         "steady_updates_115_222": throughput(traces[114:]) if steps == 222 else None,
                         "invocation_wall": (throughput(traces[4:] if resumed else traces,
                                                        receipt.get("seconds")) or {}).get("invocation_wall"),
                     },
                     "checkpoint_sha256": sha256_file(final),
                     "identity_sha256": sha256_file(folder / "identity.json"),
                     "trace_sha256": sha256_file(trace_path), "export_sha256": receipt["export_sha256"],
                     "receipt_sha256": sha256_file(folder / "receipt.json")},
    }


def long_baseline(path, arm, run):
    digest = sha256_file(path)
    require(digest in BASELINES, "baseline must match an archived job 79 or 92 trace")
    job = BASELINES[digest]
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    config = records[0]
    resolved = arm["resolved"]
    require(config["event"] == "config" and config["job"] == job and
            records[-1] == {"event": "done", "steps": 222}
            and sum(record["event"] == "step" for record in records) == 222,
            "historical trace is incomplete")
    require(config["seed"] == resolved["seed"] and config["rows"] == resolved["data"]["global_rows"]
            and config["micro"] == resolved["data"]["micro_rows"]
            and config["context"] == resolved["data"]["context"]
            and config["tile"] == int(resolved["env"]["T64_TILE"])
            and config["torch"] == run["identity"]["torch"]
            and config["source"] == run["identity"]["sources"]["model.py"]
            and config["optimizer"] == resolved["optimizer"]["name"],
            "historical baseline runtime or training configuration disagrees")
    timed = [{**record, "valid_targets": record["targets"]} for record in records
             if record["event"] == "step"]
    windows = [record for record in records if record["event"] == "window" and record["phase"] >= 2]
    wall_seconds = math.fsum(window["wall"] for window in windows)
    wall_targets = sum(window["targets"] for window in windows)
    return read_trace(path, updates=222), {"job": job, "sha256": digest,
        "scope": "Recorded scalar and exact batch trace only; historical final weights unavailable.",
        "throughput": {"trace": throughput(timed), "steady_updates_115_222": throughput(timed[114:]),
                       "measured_window_wall": {
            "targets": wall_targets, "seconds": wall_seconds,
            "targets_per_second": wall_targets / wall_seconds,
        }}}


def trace_status(report, updates):
    if report["batches"]["matches"] != updates:
        return "failed"
    if report["scalar_match"]:
        return "exact"
    small = (all(report["fields"][field]["mismatches"] == 0 for field in ("valid_targets", "lr"))
             and all(report["fields"][field]["max_abs_delta"] <= SMALL_ABS_DELTA
                     for field in ("loss", "grad_norm")))
    return "manual_review" if small else "failed"


def qualify(arm_dir, continuous, resumed, *, long=None, baseline=None, production_reference=None):
    require((long is None) == (baseline is None), "--long and --baseline must be provided together")
    require(production_reference is None or long is not None, "production reference requires full trace")
    folders = [continuous, resumed] if long is None else [continuous, resumed, long]
    require(len({folder.resolve() for folder in folders}) == len(folders),
            "each training run must use a distinct directory")
    arm = check_arm(arm_dir)
    require(arm["arm"] == "ctrl", "bounded qualification supports only the ctrl graph")
    first = read_run(continuous, arm, 8)
    second = read_run(resumed, arm, 8, resumed=True)
    require(all(first[key] == second[key] for key in ("identity", "data", "versions")),
            "continuous and resumed environments differ")
    trace = compare(first["traces"], second["traces"], policy=Policy())
    verdict = trace_status(trace, 8)
    matched_progress = first["evidence"]["progress"] == second["evidence"]["progress"]
    matched_weights = first["evidence"]["model_state_sha256"] == second["evidence"]["model_state_sha256"]
    require(matched_progress, "continuous and resumed final progress differ")
    matched_live = all(left["live_inputs"] == right["live_inputs"]
                       for left, right in zip(first["traces"], second["traces"], strict=True))
    state_fields = ("dense_optimizer_sha256", "sparse_state_sha256", "rng_state_sha256",
                    "next_batch_sha256")
    state_matches = {field.removesuffix("_sha256") + "_match":
                     first["evidence"][field] == second["evidence"][field] for field in state_fields}
    if not matched_live or not all(state_matches.values()) or (verdict == "exact" and not matched_weights):
        verdict = "failed"
    result = {"schema": 1, "status": verdict, "qualified": verdict == "exact",
              "arm": arm["arm"], "run_id": arm["run_id"], "graph_sha": arm["graph_sha"],
              "binding_sha": arm["binding_sha"], "manual_review_abs_delta": SMALL_ABS_DELTA,
              "drill": {"status": verdict, "exact_trace": trace, "progress_match": matched_progress,
                        "model_state_match": matched_weights, "live_inputs_match": matched_live,
                        **state_matches,
                        "continuous": first["evidence"],
                        "resumed": second["evidence"]}}
    if long is not None:
        extended = read_run(long, arm, 222)
        require(all(first[key] == extended[key] for key in ("identity", "data", "versions")),
                "long run environment differs from the bounded drill")
        saved, historical = long_baseline(baseline, arm, extended)
        trace = compare(extended["traces"], saved, policy=Policy())
        if production_reference is not None:
            # Job 79 is a kernel benchmark. Keep its exact delta visible, and independently
            # require the same input digests and the original trainer's exact scalars.
            benchmark = {"baseline": historical, "exact_trace": trace,
                         "status": trace_status(trace, 222)}
            require(trace["batches"]["matches"] == 222, "benchmark inputs differ")
            production = control_reference.production_trace(
                production_reference, arm, saved, baseline,
                data=Path(arm["resolved"]["data"]["path"]) / "train.npy")
            require(all(a["live_inputs"] == b["live_inputs"]
                        for a, b in zip(extended["traces"], production, strict=True)),
                    "production live inputs differ")
            trace = compare(extended["traces"], production, policy=Policy())
            historical = control_reference.metadata()
        long_status = trace_status(trace, 222)
        result["long"] = {"status": long_status, "exact_trace": trace,
                          "baseline": historical, "run": extended["evidence"]}
        if production_reference is not None:
            result["long"]["benchmark"] = benchmark
        result["status"] = ("failed" if "failed" in (verdict, long_status) else
                            "manual_review" if "manual_review" in (verdict, long_status) else "exact")
        result["qualified"] = result["status"] == "exact"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("arm-dir", "continuous", "resumed", "out", "long", "baseline"):
        parser.add_argument(f"--{option}", type=Path, required=option not in ("long", "baseline"))
    parser.add_argument("--production-reference", type=Path)
    args = parser.parse_args()
    folders = (args.arm_dir, args.continuous, args.resumed, args.long)
    if any(folder is not None and (folder.resolve() == args.out.resolve() or
           folder.resolve() in args.out.resolve().parents) for folder in folders):
        parser.error("--out must be outside the input directories")
    if args.baseline is not None and args.baseline.resolve() == args.out.resolve():
        parser.error("--out must differ from --baseline")
    if args.production_reference is not None and args.production_reference.resolve() == args.out.resolve():
        parser.error("--out must differ from --production-reference")
    try:
        result = qualify(args.arm_dir, args.continuous, args.resumed,
                         long=args.long, baseline=args.baseline, production_reference=args.production_reference)
    except (ImportError, KeyError, OSError, TypeError, ValueError, RuntimeError, pickle.UnpicklingError) as exc:
        reason = str(exc) if isinstance(exc, EvidenceError) else type(exc).__name__
        result = {"schema": 1, "status": "invalid_evidence", "qualified": False, "reason": reason}
    atomic_json(args.out, result)
    print(json.dumps({"status": result["status"], "qualified": result["qualified"]}))
    return 0 if result["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
