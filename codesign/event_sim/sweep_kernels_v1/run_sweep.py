"""Run deterministic G3-A outer-kernel/layout candidates on Tick resource DAG.

All timings are known-work simulation subtotals. Unknown G3-A stages stay
unknown; this script never turns them into zero-cost whole-token predictions.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from generate import (
    HERE,
    INPUT_FILES,
    PI_RATES,
    RSP_CYCLES_PER_TILE,
    RSP_HZ,
    TICK_HZ,
    TILE_MACS,
    ROOT,
    input_hashes,
    load_references,
    rate_bytes_per_second,
    variants,
)

RESOURCE_DAG_PATH = ROOT / "codesign/event_sim/resource_dag.py"
RESOURCE_DAG_SPEC = importlib.util.spec_from_file_location("t20_resource_dag", RESOURCE_DAG_PATH)
if RESOURCE_DAG_SPEC is None or RESOURCE_DAG_SPEC.loader is None:
    raise ImportError("cannot load the stdlib-only Tick resource DAG")
RESOURCE_DAG = importlib.util.module_from_spec(RESOURCE_DAG_SPEC)
sys.modules[RESOURCE_DAG_SPEC.name] = RESOURCE_DAG
RESOURCE_DAG_SPEC.loader.exec_module(RESOURCE_DAG)
Task = RESOURCE_DAG.Task
schedule_tasks = RESOURCE_DAG.schedule_tasks


TICKS_PER_MS = TICK_HZ // 1000
STRETCH_BYTES = 8_357_228
STRICT_BYTES = 7_597_480
PHYSICAL_BYTES = 8_388_608
SCRATCH_ROOT = Path("/Volumes/NVM/AI_Agent_Runtime/tmp")
CSV_FIELDS = (
    "variant_id", "candidate", "hidden", "vocab", "head", "head_rank",
    "groups", "layers_per_group", "loops", "experts_per_layer", "top_k",
    "engram", "context_tokens", "rsp_schedule", "rsp_schedule_file_sha256",
    "rsp_schedule_words_sha256", "rsp_cycles_per_tile", "rsp_tile_rows",
    "rsp_tile_cols", "rsp_tiles_per_task", "pi_chunk_bytes", "pi_rate_profile",
    "pi_rate_bytes_per_s", "prefetch_depth", "overlap_policy", "region_order",
    "alignment_bytes", "bank_policy", "bank_conflicts_modelled",
    "output_buffer_mode", "tick_sim_schema", "tick_sim_evidence",
    "known_work_ms", "predicted_ms_per_token", "accuracy_error_band_ms",
    "minimum_resolvable_delta_ms", "tie_status", "rankability_reason",
    "rdram_hwm_estimate_bytes", "ledger_total_bytes", "ledger_margin_strict_bytes",
    "ledger_margin_stretch_bytes", "ledger_stretch_pass", "ledger_failure_reason",
    "ledger_allocations_json", "t64calc_receipt_json", "generator_input_sha256s",
)

REGION_ORDERS = {
    "source_order": (
        "runtime_baseline", "kv_and_scale_cache", "factorized_head_q4",
        "logits_and_q6_state", "active_layer_double_buffer_q4",
        "rsp_scratch_anchor", "engram_sector_scratch",
    ),
    "staging_before_kv": (
        "runtime_baseline", "active_layer_double_buffer_q4", "kv_and_scale_cache",
        "factorized_head_q4", "logits_and_q6_state", "rsp_scratch_anchor",
        "engram_sector_scratch",
    ),
    "head_before_kv": (
        "runtime_baseline", "factorized_head_q4", "logits_and_q6_state",
        "kv_and_scale_cache", "active_layer_double_buffer_q4",
        "rsp_scratch_anchor", "engram_sector_scratch",
    ),
    "kv_last": (
        "runtime_baseline", "factorized_head_q4", "logits_and_q6_state",
        "active_layer_double_buffer_q4", "rsp_scratch_anchor",
        "engram_sector_scratch", "kv_and_scale_cache",
    ),
}

COMMON_PARAMS = 655_360 + (3 * 512 * 704)
EXPERT_PARAMS = 3 * 512 * 640
COMMON_MACS = COMMON_PARAMS
EXPERT_MACS = EXPERT_PARAMS
HEAD_A_MACS = 512 * 128
HEAD_B_MACS = 16_384 * 128
LOGITS_OR_Q6_BYTES = 16_384 * 4


def ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


def int4_bytes(params: int) -> int:
    if params % 256:
        raise ValueError("G3-A packed INT4 geometry must be divisible by 256")
    return params // 2 + params // 256


def pi_ticks(byte_count: int, chunk_bytes: int, rate: int) -> int:
    full, remainder = divmod(byte_count, chunk_bytes)
    per_full = ceil_div(chunk_bytes * TICK_HZ, rate)
    tail = ceil_div(remainder * TICK_HZ, rate) if remainder else 0
    return full * per_full + tail


def rsp_ticks(tile_count: int, tiles_per_task: int) -> int:
    full, remainder = divmod(tile_count, tiles_per_task)
    full_ticks = ceil_div(tiles_per_task * RSP_CYCLES_PER_TILE * TICK_HZ, RSP_HZ)
    tail_ticks = ceil_div(remainder * RSP_CYCLES_PER_TILE * TICK_HZ, RSP_HZ) if remainder else 0
    return full * full_ticks + tail_ticks


def output_buffer_extra(mode: str) -> int:
    return {
        "single": 0,
        "double_logits": LOGITS_OR_Q6_BYTES,
        "double_q6": LOGITS_OR_Q6_BYTES,
        "double_logits_and_q6": 2 * LOGITS_OR_Q6_BYTES,
    }[mode]


def memory_rows(base_rows: list[dict], variant: dict) -> tuple[list[dict], int]:
    rows = {row["name"]: {"name": row["name"], "bytes": int(row["bytes"]), "class": row["class"]}
            for row in base_rows}
    if variant["context_tokens"] == 256:
        rows["kv_and_scale_cache"]["bytes"] *= 2
    one_staging_slot = rows["active_layer_double_buffer_q4"]["bytes"] // 2
    rows["active_layer_double_buffer_q4"]["bytes"] = one_staging_slot * variant["prefetch_depth"]
    rows["logits_and_q6_state"]["bytes"] += output_buffer_extra(variant["output_buffer_mode"])

    order = REGION_ORDERS[variant["region_order"]]
    if set(order) != set(rows):
        raise ValueError("layout order does not cover the G3-A ledger allocations")
    cursor = 0
    alignment = variant["alignment_bytes"]
    for name in order:
        cursor = ceil_div(cursor, alignment) * alignment
        cursor += rows[name]["bytes"]
    raw_total = sum(row["bytes"] for row in rows.values())
    padding = cursor - raw_total
    ledger_rows = list(rows.values())
    if padding:
        ledger_rows.append({"name": "layout_alignment_padding", "bytes": padding, "class": "ANALYTIC"})
    ledger_rows.sort(key=lambda row: row["name"])
    if sum(row["bytes"] for row in ledger_rows) != cursor:
        raise ValueError("computed layout high-water does not equal ledger bytes")
    return ledger_rows, cursor


def add_task(tasks: list[Task], name: str, ticks: int, resources: tuple[str, ...], deps: list[str]) -> None:
    tasks.append(Task(name=name, ticks=ticks, resources=resources, depends_on=tuple(dict.fromkeys(deps))))


def schedule_variant(v: dict) -> dict:
    tasks: list[Task] = []
    previous_pi: str | None = None
    previous_rsp: str | None = None
    completed_layers: list[str] = []
    common_bytes = int4_bytes(COMMON_PARAMS)
    expert_bytes = int4_bytes(EXPERT_PARAMS)
    common_tiles = ceil_div(COMMON_MACS, TILE_MACS)
    expert_tiles = ceil_div(EXPERT_MACS, TILE_MACS)
    rate = rate_bytes_per_second(v["pi_rate_profile"])
    for pass_index in range(20):
        prefix = f"{v['variant_id']}.p{pass_index:02d}"
        common_pi = f"{prefix}.common_pi"
        common_rsp = f"{prefix}.common_rsp"
        expert_pi = f"{prefix}.expert_pi"
        expert_rsp = f"{prefix}.expert_rsp"

        common_deps = [previous_pi] if previous_pi else []
        if v["overlap_policy"] == "serial" and completed_layers:
            common_deps.append(completed_layers[-1])
        elif v["overlap_policy"] == "overlap" and pass_index >= v["prefetch_depth"]:
            common_deps.append(completed_layers[pass_index - v["prefetch_depth"]])
        add_task(tasks, common_pi, pi_ticks(common_bytes, v["pi_chunk_bytes"], rate),
                 ("PI", "cart"), common_deps)

        common_rsp_deps = [common_pi]
        if previous_rsp:
            common_rsp_deps.append(previous_rsp)
        add_task(tasks, common_rsp, rsp_ticks(common_tiles, v["rsp_tiles_per_task"]),
                 ("RSP",), common_rsp_deps)

        add_task(tasks, expert_pi, pi_ticks(expert_bytes, v["pi_chunk_bytes"], rate),
                 ("PI", "cart"), [common_rsp, previous_pi] if previous_pi else [common_rsp])
        add_task(tasks, expert_rsp, rsp_ticks(expert_tiles, v["rsp_tiles_per_task"]),
                 ("RSP",), [expert_pi, common_rsp, previous_rsp] if previous_rsp else [expert_pi, common_rsp])
        previous_pi = expert_pi
        previous_rsp = expert_rsp
        completed_layers.append(expert_rsp)

    head_a = f"{v['variant_id']}.head_a_rsp"
    head_b = f"{v['variant_id']}.head_b_rsp"
    add_task(tasks, head_a, rsp_ticks(ceil_div(HEAD_A_MACS, TILE_MACS), v["rsp_tiles_per_task"]),
             ("RSP",), [previous_rsp] if previous_rsp else [])
    add_task(tasks, head_b, rsp_ticks(ceil_div(HEAD_B_MACS, TILE_MACS), v["rsp_tiles_per_task"]),
             ("RSP",), [head_a])
    result = schedule_tasks(tasks, {"PI": 1, "cart": 1, "RSP": 1})
    return {
        "makespan_ticks": result.makespan_ticks,
        "known_work_ms": result.makespan_ticks / TICKS_PER_MS,
        "task_count": len(tasks),
        "resource_busy_ticks": dict(sorted(result.resource_busy_ticks.items())),
        "evidence": result.evidence,
    }


def t64calc_ledger(binary: Path, scratch: Path, variant: dict, base_rows: list[dict]) -> tuple[list[dict], dict, int]:
    ledger_rows, estimate = memory_rows(base_rows, variant)
    ledger_path = scratch / "ledger.json"
    ledger_path.write_text(json.dumps(ledger_rows, separators=(",", ":"), sort_keys=True) + "\n",
                           encoding="utf-8")
    proc = subprocess.run([str(binary), "ledger", str(ledger_path)], check=True,
                          capture_output=True, text=True, encoding="utf-8")
    receipt = json.loads(proc.stdout)
    required = {"total", "margin_to_tier", "rows_without_class"}
    if not isinstance(receipt, dict) or not required.issubset(receipt):
        raise ValueError("t64calc ledger returned an unexpected JSON shape")
    if receipt["total"] != estimate:
        raise ValueError("t64calc total differs from the independently aligned layout estimate")
    if receipt["rows_without_class"] not in (None, []):
        raise ValueError("t64calc found an allocation without an evidence class")
    return ledger_rows, receipt, estimate


def row_for_variant(v: dict, refs: dict, input_shas: dict[str, str], binary: Path,
                    scratch: Path, base_rows: list[dict]) -> dict:
    timing = schedule_variant(v)
    ledger_rows, receipt, estimate = t64calc_ledger(binary, scratch, v, base_rows)
    margins = receipt["margin_to_tier"]
    stretch_pass = margins["rdram_stretch"] >= 0
    failure = "" if stretch_pass else f"exceeds stretch tier by {-margins['rdram_stretch']} B"
    winner = refs["winner"]
    shape = refs["shape"]["shape"]
    return {
        **{key: v[key] for key in v},
        "candidate": refs["shape"]["candidate"],
        "hidden": shape["hidden"],
        "vocab": shape["vocab"],
        "head": shape["head"],
        "head_rank": 128,
        "groups": shape["groups"],
        "layers_per_group": shape["layers_per_group"],
        "loops": shape["loops"],
        "experts_per_layer": shape["experts_per_layer"],
        "top_k": shape["top_k"],
        "engram": shape["engram"],
        "rsp_schedule": winner["winner"],
        "rsp_schedule_file_sha256": input_shas["codesign/rsp_superopt/search/winners/w1.json"],
        "rsp_schedule_words_sha256": winner["sha256"],
        "rsp_cycles_per_tile": winner["ares"]["cycles"],
        "rsp_tile_rows": 32,
        "rsp_tile_cols": 64,
        "pi_rate_bytes_per_s": PI_RATES[v["pi_rate_profile"]],
        "bank_conflicts_modelled": False,
        "tick_sim_schema": "tick.resource-dag.v1",
        "tick_sim_evidence": timing["evidence"],
        "known_work_ms": f"{timing['known_work_ms']:.9f}",
        "predicted_ms_per_token": "",
        "accuracy_error_band_ms": "",
        "minimum_resolvable_delta_ms": "",
        "tie_status": "unrankable_uncalibrated",
        "rankability_reason": "G3-A whole-token band unavailable: rsp_gemv_i4 and engram_read are uncalibrated; rankable card rows do not match this workload.",
        "rdram_hwm_estimate_bytes": estimate,
        "ledger_total_bytes": receipt["total"],
        "ledger_margin_strict_bytes": margins["rdram_strict"],
        "ledger_margin_stretch_bytes": margins["rdram_stretch"],
        "ledger_stretch_pass": str(stretch_pass).lower(),
        "ledger_failure_reason": failure,
        "ledger_allocations_json": json.dumps(ledger_rows, sort_keys=True, separators=(",", ":")),
        "t64calc_receipt_json": json.dumps(receipt, sort_keys=True, separators=(",", ":")),
        "generator_input_sha256s": json.dumps(input_shas, sort_keys=True, separators=(",", ":")),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n", extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def render_frontier(rows: list[dict], refs: dict, input_shas: dict[str, str]) -> str:
    timings = [float(row["known_work_ms"]) for row in rows]
    min_row = min(rows, key=lambda row: (float(row["known_work_ms"]), int(row["rdram_hwm_estimate_bytes"]), row["variant_id"]))
    max_row = max(rows, key=lambda row: (float(row["known_work_ms"]), row["variant_id"]))
    passed = sum(row["ledger_stretch_pass"] == "true" for row in rows)
    files = ", ".join(f"`{name}` `{digest[:12]}`" for name, digest in input_shas.items())
    fams = refs["families"]
    return (
        "# T-20 G3-A kernel/layout frontier\n\n"
        f"Executed variants: **{len(rows)}**. Stretch-tier ledger passes: **{passed}/{len(rows)}**; failures remain in `variants.csv`.\n\n"
        "## Calibrated Pareto frontier\n\n"
        "**Empty.** No candidate has a whole-token G3-A `ms/token` prediction with an applicable accuracy-card band, so there is no calibrated latency axis to rank against the analytical RDRAM ledger high-water. All uncalibrated families are excluded. `next_physical.json` therefore contains no A/B/A comparisons.\n\n"
        f"The accuracy card marks `rsp_gemv_i4` as `{fams['rsp_gemv_i4']['evidence_class']}` and `engram_read` as `{fams['engram_read']['evidence_class']}`. Its rankable e2e delta threshold is {fams['e2e_token']['minimum_resolvable_delta']} ms/token for the named held-out A/B/C comparisons only; it does not define a G3-A absolute band. PI deltas are also workload-scoped. No minimum resolvable delta is assigned to these variants, so they are **unrankable**, not ties.\n\n"
        "## Known-work schedule diagnostic\n\n"
        "These values are `tick.resource-dag.v1` service subtotals using the fixed T-23 w1 schedule and long-transfer PI rate assumptions. They omit unknown Engram-v2 read/arbitration, MoE router/dispatch, context attention score/softmax, head/input CPU work, and runtime synchronization. They are not whole-token predictions or a Pareto front.\n\n"
        f"- Subtotal range: {min(timings):.9f}–{max(timings):.9f} ms.\n"
        f"- Lowest subtotal diagnostic: `{min_row['variant_id']}` at {float(min_row['known_work_ms']):.9f} ms; ledger high-water estimate {min_row['rdram_hwm_estimate_bytes']} B.\n"
        f"- Highest subtotal diagnostic: `{max_row['variant_id']}` at {float(max_row['known_work_ms']):.9f} ms.\n"
        "- `rdram_hwm_estimate_bytes` is an ANALYTIC layout sum with explicit alignment padding; bank conflict effects are not modeled.\n\n"
        "## Inputs\n\n"
        f"{files}\n"
    )


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--t64calc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    binary = args.t64calc.resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error("--t64calc must be an executable t64calc binary")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    refs = load_references()
    before = input_hashes()
    base_rows = refs["anchor"]["allocations"]
    variants_in = variants()
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="T-20-ledger-", dir=SCRATCH_ROOT) as scratch_name:
        scratch = Path(scratch_name)
        rows = [row_for_variant(v, refs, before, binary, scratch, base_rows) for v in variants_in]
    after = input_hashes()
    if before != after:
        raise RuntimeError("a generator input changed during the sweep; outputs were not written")

    write_csv(out / "variants.csv", rows)
    (out / "frontier.md").write_text(render_frontier(rows, refs, before), encoding="utf-8")
    pass_count = sum(row["ledger_stretch_pass"] == "true" for row in rows)
    reasons = [
        "The accuracy card has no calibrated rsp_gemv_i4 family threshold.",
        "The accuracy card has no calibrated engram_read family threshold.",
        "The available e2e_token thresholds are paired deltas for other workloads, not an absolute G3-A band.",
        "No two non-tie G3-A variants can be selected for A/B/A without an applicable error band.",
    ]
    write_json(out / "next_physical.json", {
        "schema": "hil_manifest_v1",
        "status": "NOT_READY_NO_RANKABLE_NON_TIES",
        "source_issue": "T-20",
        "consumer_issue": "T-16",
        "workload": refs["shape"],
        "fixed_rsp_schedule": {
            "winner": refs["winner"]["winner"],
            "schedule_file": "codesign/rsp_superopt/search/winners/w1.json",
            "schedule_file_sha256": before["codesign/rsp_superopt/search/winners/w1.json"],
            "schedule_words_sha256": refs["winner"]["sha256"],
            "ares_cycles_per_tile": refs["winner"]["ares"]["cycles"],
            "tile_macs": TILE_MACS,
            "scope": "inner body only; dispatch and DMA excluded",
        },
        "comparisons": [],
        "blocked_reason": reasons,
        "resume_condition": "Obtain workload-matched G3-A Tick/PHYS calibration for RSP GEMV, Engram-v2, and whole-token deltas; then rerun the deterministic sweep.",
    })
    write_json(out / "run_manifest.json", {
        "schema": "tensor64.kernel-layout-sweep-run.v1",
        "candidate": refs["shape"]["candidate"],
        "variant_count": len(rows),
        "tick_simulations_executed": len(rows),
        "t64calc_ledger_invocations": len(rows),
        "stretch_pass_count": pass_count,
        "stretch_failure_count": len(rows) - pass_count,
        "rankable_variant_count": 0,
        "calibrated_frontier_count": 0,
        "t64calc_binary_sha256": next(iter(__import__("generate").zhash([binary]).values())),
        "generator_input_sha256s": before,
        "source_anchor_receipt": refs["anchor"]["t64calc_ledger_receipt"],
        "accuracy_card_thresholds": {
            name: {
                "evidence_class": refs["families"][name]["evidence_class"],
                "minimum_resolvable_delta": refs["families"][name]["minimum_resolvable_delta"],
                "unit": refs["families"][name]["unit"],
                "applied_to_g3a": False,
            }
            for name in ("rsp_gemv_i4", "pi_stream", "engram_read", "e2e_token")
        },
        "ledger_tiers_bytes": {"strict": STRICT_BYTES, "stretch": STRETCH_BYTES, "physical": PHYSICAL_BYTES},
        "simulation_note": "Known-work resource-DAG subtotal only; full G3-A token latency remains UNKNOWN.",
    })
    print(json.dumps({
        "variant_count": len(rows),
        "tick_simulations_executed": len(rows),
        "t64calc_ledger_invocations": len(rows),
        "stretch_pass_count": pass_count,
        "stretch_failure_count": len(rows) - pass_count,
        "rankable_variant_count": 0,
        "known_work_ms_min": min(float(row["known_work_ms"]) for row in rows),
        "known_work_ms_max": max(float(row["known_work_ms"]) for row in rows),
        "outputs": ["variants.csv", "frontier.md", "next_physical.json", "run_manifest.json"],
    }, indent=2))


if __name__ == "__main__":
    main()
