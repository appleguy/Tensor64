"""Compare two T64S_PAIR_STATE=1 profile_training runs on the same GPU and shape.

Usage: python compare_updates.py CONTROL_DIR CANDIDATE_DIR
No training or tracking calls. Read the existing profile summaries and fit records.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median


MODES = ("T64_RAGGED_LAYOUT", "T64_MUON_FUSED_FP32", "T64_RAGGED_COMPACT_TILES", "T64_RAGGED_FUSED_SILU", "T64_RAGGED_WG_SPLIT")


def read_profile(root):
    summary = json.loads((root / "summary.json").read_bytes())
    run = root / "run"
    identity = json.loads((run / "identity.json").read_bytes())
    offset = summary["start_step"]
    n = summary["updates"]["memory"][1]
    with (run / "steps.jsonl").open() as stream:
        steps = [row for row in map(json.loads, stream) if row["step"] > offset]
    if [s["step"] for s in steps] != list(range(offset + 1, offset + n + 1)):
        raise ValueError("Expected one complete profile window")
    if not summary.get("mlflow_run_id"):
        raise ValueError("Missing MLflow profile link")
    runtime = summary["runtime"]
    env = summary["env"]
    loaded = "syrk" if runtime["syrk_loaded"] else "torch"
    if summary.get("effective_muon", loaded) != loaded:
        raise ValueError("Loaded Muon mode differs from the observed trace")
    if runtime["syrk_loaded"] != (env.get("T64_MUON_FUSED_FP32", "0") == "1"):
        raise ValueError("Requested Muon mode differs from the loaded implementation")
    if (runtime["head_gate"] != (env.get("T64_ATTN_GATE") == "head")
            or runtime["layout"] != env.get("T64_RAGGED_LAYOUT", "0")):
        raise ValueError("Requested gate or layout is absent from the running model")
    if runtime.get("fused_silu", False) != (env.get("T64_RAGGED_FUSED_SILU", "0") == "1"):
        raise ValueError("Requested fused SiLU is absent from the active compact path")
    if runtime.get("fused_silu", False):
        cap, hidden = summary["capability"], runtime.get("hidden")
        tiles = {((8, 6), 128): ([4, 32], [64, 4]), ((8, 6), 256): ([8, 32], [128, 4]),
                 ((8, 9), 128): ([4, 32], [128, 4]), ((8, 9), 256): ([4, 32], [128, 4])}
        expected = tiles.get((tuple(cap), hidden))
        # "compact" records sparse optimizer storage, independent of the ragged layout.
        if (not runtime.get("visit") or runtime["layout"] != "compact" or expected is None
                or runtime["head_gate"] != (hidden == 256)
                or (runtime["tiles"][0], runtime["tiles"][2]) != expected
                or summary["micro_rows"] != (8 if cap == [8, 6] else 32)):
            raise ValueError("Fused SiLU study did not run the adopted card and shape path")
    if env.get("T64_RAGGED_WG_SPLIT") == "1":
        if runtime.get("weight_grad_parts") != 2 or not summary.get("candidate_calls_per_update", {}).get("_weight_grad"):
            raise ValueError("Requested split weight gradient was not observed on the active path")
    return summary, identity, steps


def matching(left, right, keys):
    for key in keys:
        if left[key] != right[key]:
            raise ValueError(f"Unpaired profiles: different {key}")


def describe(summary, identity, steps):
    lo, hi = summary["updates"]["clean"]
    clean = steps[lo - 1:hi]
    seconds = summary["clean_elapsed_s"]
    times = [s["seconds"] for s in clean]
    center = median(times)
    env = summary["env"]
    return dict(mlflow_run_id=summary["mlflow_run_id"], run_id=identity["identity"]["run_id"],
                requested_engine=summary.get("requested_engine", identity["identity"]["engine"]),
                engine=identity["identity"]["engine"], effective_muon=summary.get("effective_muon"),
                layout=summary["runtime"]["layout"], tiles=summary["runtime"].get("tiles"),
                weight_grad_parts=summary["runtime"].get("weight_grad_parts"),
                mode={k: env.get(k, "0") for k in MODES},
                trace_calls_per_update=summary.get("candidate_calls_per_update", {}),
                reported_micro=env.get("T64_MICRO_ROWS"), seconds_per_update=seconds / len(clean),
                useful_targets_per_s=sum(s["valid_targets"] for s in clean) / seconds,
                trainer_median_s=center, trainer_mad_s=median(abs(t - center) for t in times),
                peak_allocated_bytes=summary["peak_allocated_bytes"],
                peak_reserved_bytes=summary["peak_reserved_bytes"],
                clean_peak_bytes=max(s["peak_bytes"] for s in clean),
                phase_ms=summary["time_split_ms"], telemetry=summary.get("nvidia_smi_clean"))


def compare(control, candidate):
    a, ia, sa = read_profile(control)
    b, ib, sb = read_profile(candidate)
    matching(a, b, ("gpu", "gpu_uuid", "capability", "global_rows", "micro_rows", "torch",
                    "updates", "start_step", "start_cursor", "checkpoint", "initial_state"))
    matching(ia["identity"], ib["identity"], ("data_digest", "seed", "engine", "graph_sha"))
    matching(ia, ib, ("param_groups", "param_split"))
    combined = a["env"].get("T64_RAGGED_COMPACT_TILES") != b["env"].get("T64_RAGGED_COMPACT_TILES")
    if combined:
        if (a["runtime"]["layout"] != "compact" or b["runtime"]["layout"] != "compact"
                or a["capability"] != [8, 6] or a["runtime"].get("hidden") != 256
                or not a["runtime"]["head_gate"] or a["runtime"]["tiles"][0] != [4, 32]
                or a["runtime"]["tiles"][2] != [64, 4]
                or b["runtime"]["tiles"][0] != [8, 32]
                or b["runtime"]["tiles"][2] != [128, 4]
                or a["runtime"]["tiles"][1::2] != b["runtime"]["tiles"][1::2]):
            raise ValueError("Combined tile profile differs from the specified compact control")
    runtime = {k: v for k, v in a["runtime"].items() if k not in ("layout", "syrk_loaded", "fused_silu", "fused_silu_requested", "weight_grad_parts") and not (combined and k == "tiles")}
    matching(runtime, b["runtime"], runtime)
    if b["env"].get("T64_RAGGED_WG_SPLIT") == "1":
        if (a["runtime"].get("weight_grad_parts") != 1 or a["runtime"]["layout"] != "compact"
                or a["capability"] != [8, 9] or a["micro_rows"] != 32
                or a["env"].get("T64_M1") != "1" or a["runtime"]["passes"] != 3
                or any(a["env"].get(k, "0") != b["env"].get(k, "0") for k in MODES[:-1])):
            raise ValueError("Split weight-gradient study requires the matching M1-3P compact control")
    if a["mlflow_run_id"] == b["mlflow_run_id"]:
        raise ValueError("Same MLflow run supplied twice")
    for k in a["env"].keys() | b["env"].keys():
        # The loader uses the resolved data geometry, even on old screen recipes.
        if k.startswith("T64_") and k not in (*MODES, "T64_MICRO_ROWS", "T64_MLFLOW_OFFLINE"):
            if a["env"].get(k) != b["env"].get(k):
                raise ValueError(f"Unpaired profiles: different {k}")
    for x, y in zip(sa, sb, strict=True):
        matching(x, y, ("step", "batch_sha256", "live_inputs", "valid_targets", "lr", "engram_lr"))
        if not all(math.isfinite(row[k]) for row in (x, y) for k in ("loss", "grad_norm", "seconds")):
            raise ValueError(f"Nonfinite measurement on update {x['step']}")
    left, right = describe(a, ia, sa), describe(b, ib, sb)
    delta = [y["loss"] - x["loss"] for x, y in zip(sa, sb)]
    return dict(gpu=a["gpu"], capability=a["capability"], runtime=runtime,
                shared_flags={k: a["env"].get(k, "0") for k in (
                    "T64_RAGGED_TUNE", "T64_FLEX_ATTN", "T64_COMPILE_ATTN", "T64_COMPILE_VISIT",
                    "T64_COMPILE_TAIL", "T64_COMPILE_ROUTE", "T64_EXPERT_BF16_CACHE", "T64_ROUTE_ALL",
                    "T64_DATA_PREFETCH", "T64_MUON_FAST", "T64_MUON_NS_BF16", "T64_ROWADAM_COMPACT")},
                micro_rows=a["micro_rows"], global_rows=a["global_rows"],
                o3_bits=a["env"].get("T64_ENGRAM_O3_BITS"), windows=a["updates"],
                start_step=a["start_step"], checkpoint=a["checkpoint"], seed=ia["identity"]["seed"],
                data_digest=ia["identity"]["data_digest"], matched_batches=len(sa),
                final_state_equal={k: a["final_state"][k] == b["final_state"][k]
                                   for k in ("model", "dense", "sparse")},
                loss_max_abs=max(map(abs, delta)), loss_mean_delta=mean(delta),
                grad_norm_max_abs=max(abs(x["grad_norm"] - y["grad_norm"]) for x, y in zip(sa, sb)),
                throughput_gain_pct=100 * (right["useful_targets_per_s"] / left["useful_targets_per_s"] - 1),
                time_change_pct=100 * (right["seconds_per_update"] / left["seconds_per_update"] - 1),
                control=left, candidate=right)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.control, args.candidate), indent=2, allow_nan=False))
