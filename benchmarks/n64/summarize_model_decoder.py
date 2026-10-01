#!/usr/bin/env python3
"""Summarize an Ares model-decode capture against its host pack reference."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


STEP_RE = re.compile(
    r"T64BENCH,MODEL_DECODE_STEP,position=(\d+),phase=(prefill|decode),"
    r"input_id=(\d+),next_id=(\d+),top0_id=(\d+),top0_micro=(-?\d+),"
    r"top1_id=(\d+),top1_micro=(-?\d+),ticks=(\d+)"
)
TOKEN_RE = re.compile(
    r"T64BENCH,MODEL_DECODE_TOKEN,ordinal=(\d+),position=(\d+),"
    r"token_id=(\d+),ticks=(\d+)"
)
START_RE = re.compile(r"T64BENCH,START,[^\n]*ticks_per_sec=(\d+),rdram_bytes=(\d+)")
RESIDENCY_RE = re.compile(
    r"T64BENCH,MODEL_RESIDENCY_START,version=(\d+),pack_bytes=(\d+),"
    r"tensor_count=(\d+),rdram_bytes=(\d+),load_ticks=(\d+),validate_ticks=(\d+)"
)
RESIDENCY_STATE_RE = re.compile(
    r"T64BENCH,MODEL_RESIDENCY_STATE,kv_fp32_bytes=(\d+),"
    r"conv_history_fp32_bytes=(\d+),planned_auxiliary_bytes=(\d+),"
    r"rsp_int16_tile_bytes=(\d+),requested_live_bytes=(\d+)"
)
DECODE_START_RE = re.compile(
    r"T64BENCH,MODEL_DECODE_START,variant=([^,]+),prompt=(.*),"
    r"prompt_tokens=(\d+),new_tokens=(\d+),context=(\d+),mode=([^,\n]+)"
)
RESIDENCY_HEAP_RE = re.compile(
    r"T64BENCH,MODEL_RESIDENCY_SYSTEM_HEAP,baseline_total=(\d+),"
    r"baseline_used=(\d+),live_total=(\d+),live_used=(\d+),live_free=(\d+)"
)
DECODE_HEAP_RE = re.compile(
    r"T64BENCH,MODEL_DECODE_HEAP,before_uordblks=(\d+),after_uordblks=(\d+),"
    r"sampled_peak_uordblks=(\d+),sample_points=(\d+),system_before_total=(\d+),"
    r"system_before_used=(\d+),system_after_total=(\d+),system_after_used=(\d+),"
    r"system_free=(\d+)"
)
OUTPUT_RE = re.compile(
    r"T64BENCH,MODEL_DECODE_OUTPUT,generated_tokens=(\d+),first_id=(\d+),"
    r"last_id=(\d+),id_fnv1a=([0-9a-fA-F]+),top0_micro=(-?\d+),"
    r"top1_id=(\d+),top1_micro=(-?\d+)"
)
FULL_LOGIT_RE = re.compile(
    r"T64BENCH,MODEL_DECODE_FULL,ordinal=(\d+),position=(\d+),"
    r"base=(\d+),values=([^\n]*)"
)
LINEAR_PROFILE_RE = re.compile(
    r"^T64BENCH,MODEL_LINEAR_PROFILE,trial=([^,]+),backend=([^,]+),"
    r"phase=(prefill|decode),role=(mixer|ffn|readout),calls=(\d+),"
    r"total_ticks=(\d+),quantize_ticks=(\d+),cpu_dot_epilogue_ticks=(\d+),"
    r"activation_widen_ticks=(\d+),weight_stage_ticks=(\d+),"
    r"rsp_command_wait_ticks=(\d+),fp32_epilogue_ticks=(\d+)$",
    re.MULTILINE,
)
RSP_SETUP_RE = re.compile(
    r"T64BENCH,MODEL_RSP_BLOCK_SETUP,ticks=(\d+),blocks=(\d+),"
    r"weight_tile_bytes=(\d+),k128_tile_rows=(\d+),k256_tile_rows=(\d+)"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fnv1a_u16(values: list[int]) -> int:
    value = 2166136261
    for token in values:
        value = ((value ^ (token & 0xFF)) * 16777619) & 0xFFFFFFFF
        value = ((value ^ ((token >> 8) & 0xFF)) * 16777619) & 0xFFFFFFFF
    return value


def display_path(path: Path, repo_root: Path) -> str:
    try:
        return path.relative_to(repo_root).as_posix()
    except ValueError:
        return path.as_posix()


def profile_section(log: str, decode_forward_calls: int) -> str:
    fields = (
        "calls", "total_ticks", "quantize_ticks", "cpu_dot_epilogue_ticks",
        "activation_widen_ticks", "weight_stage_ticks", "rsp_command_wait_ticks",
        "fp32_epilogue_ticks",
    )
    records = []
    for match in LINEAR_PROFILE_RE.finditer(log):
        values = match.groups()
        record = {
            "trial": values[0], "backend": values[1], "phase": values[2],
            "role": values[3],
        }
        record.update({field: int(value) for field, value in zip(fields, values[4:])})
        records.append(record)
    if not records:
        return ""

    backends = {record["backend"] for record in records}
    if len(backends) != 1:
        raise ValueError(f"linear profile mixes backends: {sorted(backends)}")

    lines = [
        "## Linear projection profile",
        "",
        "The profile counters cover named intervals inside `linear()`. `total_ticks` also includes tensor lookup and small bookkeeping intervals, so the component columns do not sum exactly to it. `rsp_command_wait_ticks` includes block dispatch, DMA, RSP work, and `rspq_wait()`; it is not an isolated RSP compute time.",
        "",
        "| Phase | Role | Calls | Total ticks | Quantize | CPU dot + FP32 epilogue | Activation widen | Weight staging | RSP command + wait | FP32 epilogue | Unclassified |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for phase in ("prefill", "decode"):
        for role in ("mixer", "ffn", "readout"):
            record = next(
                (item for item in records
                 if item["phase"] == phase and item["role"] == role),
                None,
            )
            if record is None:
                continue
            components = sum(record[field] for field in fields[2:])
            residual = record["total_ticks"] - components
            if residual < 0:
                raise ValueError(
                    f"profile components exceed total for {phase}/{role}"
                )
            lines.append(
                f"| {phase} | {role} | {record['calls']:,} | "
                f"{record['total_ticks']:,} | {record['quantize_ticks']:,} | "
                f"{record['cpu_dot_epilogue_ticks']:,} | "
                f"{record['activation_widen_ticks']:,} | "
                f"{record['weight_stage_ticks']:,} | "
                f"{record['rsp_command_wait_ticks']:,} | "
                f"{record['fp32_epilogue_ticks']:,} | {residual:,} |"
            )

    decode_records = [record for record in records if record["phase"] == "decode"]
    decode_total = sum(record["total_ticks"] for record in decode_records)
    lines.extend([
        "",
        f"Across the {decode_forward_calls} incremental `decoder_step` calls, "
        f"the profiled linear operators account for {decode_total:,} ticks "
        f"({decode_total / decode_forward_calls:,.0f} ticks per forward call). "
        "Nonlinearities, embedding/readout-adjacent work, attention, and the rest "
        "of each decoder step remain outside these linear totals.",
    ])
    setup = RSP_SETUP_RE.search(log)
    if setup:
        ticks, blocks, tile_bytes, k128_rows, k256_rows = map(int, setup.groups())
        lines.extend([
            "",
            f"RSP block setup was {ticks:,} ticks for {blocks} reusable blocks "
            f"(weight tile {tile_bytes:,} B; K=128 rows/tile {k128_rows}; "
            f"K=256 rows/tile {k256_rows}); this marker is outside decoder-step timing.",
        ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    log_path = args.log.expanduser().resolve()
    reference_path = args.reference.expanduser().resolve()
    rom_path = args.rom.expanduser().resolve()
    report_path = args.report.expanduser().resolve()
    repo_root = Path(__file__).resolve().parents[2]
    reference_repo_path = display_path(reference_path, repo_root)
    rom_repo_path = display_path(rom_path, repo_root)

    log = log_path.read_text(encoding="utf-8", errors="replace")
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    generated_text = "\n".join(
        line.rstrip() for line in reference["text"].splitlines()
    )
    steps = [match.groups() for match in STEP_RE.finditer(log)]
    prefill_steps = [step for step in steps if step[1] == "prefill"]
    decode_steps = [step for step in steps if step[1] == "decode"]
    tokens = [match.groups() for match in TOKEN_RE.finditer(log)]
    prompt_ids = [int(value) for value in reference["prompt_token_ids"]]
    expected_ids = [int(item["predicted_token_id"]) for item in reference["per_token"]]
    actual_output_ids = [int(item[2]) for item in tokens]
    output_match = OUTPUT_RE.search(log)
    decoder_heap_match = DECODE_HEAP_RE.search(log)
    residency_heap_match = RESIDENCY_HEAP_RE.search(log)
    residency_match = RESIDENCY_RE.search(log)
    residency_state_match = RESIDENCY_STATE_RE.search(log)
    start_match = START_RE.search(log)
    decode_start_match = DECODE_START_RE.search(log)

    expected_count = int(reference["generated_tokens"])
    prompt_count = int(reference["prompt_token_count"])
    if len(prompt_ids) != prompt_count:
        raise ValueError("host reference prompt token count does not match its token IDs")
    if prompt_count + expected_count > int(reference["pack"]["context"]):
        raise ValueError("prompt plus output exceeds the model context")
    required_markers = (
        "T64BENCH,MODEL_RESIDENCY_DONE",
        "T64BENCH,MODEL_DECODE_DONE",
        "T64BENCH,DONE",
    )
    if any(marker not in log for marker in required_markers):
        raise ValueError("Ares capture is incomplete")
    if (not output_match or not decoder_heap_match or not residency_heap_match or
            not residency_match or not residency_state_match or not start_match or
            not decode_start_match):
        raise ValueError("Ares capture is missing decode metadata, output, or heap evidence")
    variant_name = decode_start_match.group(1)
    if variant_name != reference["pack"]["variant"]:
        raise ValueError("Ares model variant differs from the host reference pack")
    if (decode_start_match.group(2) != reference["prompt"] or
            int(decode_start_match.group(3)) != prompt_count or
            int(decode_start_match.group(4)) != expected_count or
            int(decode_start_match.group(5)) != int(reference["pack"]["context"])):
        raise ValueError("Ares prompt or decode dimensions differ from the host reference")
    residency_fields = tuple(map(int, residency_match.groups()))
    if (residency_fields[0] != 2 or
            residency_fields[1] != int(reference["pack"]["pack_bytes"]) or
            residency_fields[2] != (56 if variant_name == "dense_gqa" else 52)):
        raise ValueError("Ares resident pack metadata differs from the host reference")
    mode = decode_start_match.group(6)
    if mode == "scalar_cpu_int8_greedy":
        backend_name = "scalar CPU INT8"
        backend_description = "scalar CPU INT8 linear projections"
        backend_boundary = "This capture does not measure full-decoder RSP projections."
    elif mode == "rsp_i16_tile_staged_int8_greedy":
        backend_name = "staged INT8→INT16 RSP GEMV"
        backend_description = "RSP INT16 GEMV with per-tile INT8 weight staging"
        backend_boundary = (
            "This measures the current synchronous staged projection route under "
            "Ares. It does not establish that this route, another RSP kernel, or "
            "any backend is faster on N64 hardware."
        )
    elif mode == "cpu_int8_plus_direct_i8_readout_greedy":
        backend_name = "CPU INT8 plus direct INT8 RSP readout"
        backend_description = "scalar CPU INT8 non-readout projections plus direct compact-INT8 RSP vocabulary readout"
        backend_boundary = "This is native Ares guest-counter evidence, not a calibrated N64 backend-speed result."
    elif mode == "rsp_i16_staged_plus_direct_i8_readout_greedy":
        backend_name = "staged INT8→INT16 RSP plus direct INT8 RSP readout"
        backend_description = "staged RSP INT16 non-readout projections plus direct compact-INT8 RSP vocabulary readout"
        backend_boundary = "This is native Ares guest-counter evidence, not a calibrated N64 backend-speed result."
    else:
        backend_name = mode
        backend_description = f"decoder linear backend `{mode}`"
        backend_boundary = "No broader backend-performance conclusion is implied."
    if ([int(step[0]) for step in prefill_steps] != list(range(prompt_count)) or
            [int(step[2]) for step in prefill_steps] != prompt_ids):
        raise ValueError("Ares prompt prefill positions or input IDs differ from the host reference")
    if ([int(step[0]) for step in decode_steps] !=
            list(range(prompt_count, prompt_count + expected_count - 1)) or
            [int(step[2]) for step in decode_steps] != expected_ids[:-1]):
        raise ValueError("Ares incremental decode positions or inputs are not contiguous")
    generated_steps = [prefill_steps[-1], *decode_steps]
    actual_ids = [int(step[3]) for step in generated_steps]
    if len(actual_ids) != expected_count or len(actual_output_ids) != expected_count:
        raise ValueError("Ares token or model-step record count differs from the host reference")
    first_divergence = next(
        (i for i, (actual, expected) in enumerate(zip(actual_ids, expected_ids))
         if actual != expected), None
    )
    identical_prefix_count = len(actual_ids) if first_divergence is None else first_divergence
    if actual_output_ids != actual_ids:
        raise ValueError("token records differ from greedy predictions in the step log")
    if ([int(item[0]) for item in tokens] != list(range(expected_count)) or
            [int(item[1]) for item in tokens] !=
            list(range(prompt_count, prompt_count + expected_count))):
        raise ValueError("Ares token ordinals or output positions are not contiguous")
    expected_token_ticks = [int(prefill_steps[-1][8])] + [int(step[8]) for step in decode_steps]
    if [int(item[3]) for item in tokens] != expected_token_ticks:
        raise ValueError("Ares output timing records do not match their forward-step records")
    output_fields = output_match.groups()
    if (int(output_fields[0]) != expected_count or
            int(output_fields[1]) != actual_output_ids[0] or
            int(output_fields[2]) != actual_output_ids[-1] or
            int(output_fields[3], 16) != fnv1a_u16(actual_output_ids)):
        raise ValueError("Ares output summary does not match its token records")
    final_step = generated_steps[-1]
    if (int(output_fields[4]) != int(final_step[5]) or
            int(output_fields[5]) != int(final_step[6]) or
            int(output_fields[6]) != int(final_step[7])):
        raise ValueError("Ares final top-two summary does not match the final forward step")

    logit_errors = []
    margin_errors = []
    reference_margins = []
    for step, expected in zip(generated_steps, reference["per_token"]):
        actual_top_ids = (int(step[4]), int(step[6]))
        expected_top_ids = tuple(int(value) for value in expected["top_two_token_ids"])
        if actual_top_ids == expected_top_ids:
            actual_margin = (int(step[5]) - int(step[7])) / 1_000_000.0
            expected_margin = (
                float(expected["top_two_logits"][0]) - float(expected["top_two_logits"][1])
            )
            margin_errors.append(abs(actual_margin - expected_margin))
            reference_margins.append(expected_margin)
        for rank in range(2):
            actual_id = int(step[4] if rank == 0 else step[6])
            expected_id = int(expected["top_two_token_ids"][rank])
            if actual_id == expected_id:
                actual_logit = int(step[5] if rank == 0 else step[7]) / 1_000_000.0
                expected_logit = float(expected["top_two_logits"][rank])
                logit_errors.append(abs(actual_logit - expected_logit))
    if len(logit_errors) != expected_count * 2 or len(margin_errors) != expected_count:
        raise ValueError("top-two comparison does not have full matching-ID coverage")

    full_logit_ordinals = [int(value) for value in reference.get("full_logit_ordinals", [])]
    if full_logit_ordinals != sorted(set(full_logit_ordinals)) or any(
            ordinal < 0 or ordinal >= expected_count for ordinal in full_logit_ordinals):
        raise ValueError("host reference full-logit ordinals are invalid")
    full_logit_records: dict[int, list[float]] = {}
    full_logit_errors: list[float] = []
    full_logit_value_count = 0
    for match in FULL_LOGIT_RE.finditer(log):
        ordinal, position, base = map(int, match.groups()[:3])
        values = [float(value) for value in match.group(4).split(",")]
        if ordinal not in full_logit_ordinals:
            raise ValueError(f"unexpected full-logit record for output ordinal {ordinal}")
        if position != int(reference["per_token"][ordinal]["position"]):
            raise ValueError(f"full-logit position differs at output ordinal {ordinal}")
        captured = full_logit_records.setdefault(ordinal, [])
        if base != len(captured) or not values or any(not math.isfinite(value) for value in values):
            raise ValueError(f"full-logit chunks are invalid or non-contiguous at ordinal {ordinal}")
        captured.extend(values)
    if full_logit_ordinals:
        if sorted(full_logit_records) != full_logit_ordinals:
            raise ValueError("Ares full-logit output does not cover every requested ordinal")
        for ordinal in full_logit_ordinals:
            expected_full = reference["per_token"][ordinal].get("full_logits")
            actual_full = full_logit_records[ordinal]
            if expected_full is None or len(expected_full) != int(reference["pack"]["vocab_size"]):
                raise ValueError(f"host reference lacks a full vocabulary vector at ordinal {ordinal}")
            if len(actual_full) != len(expected_full):
                raise ValueError(f"Ares full-logit vector has the wrong size at ordinal {ordinal}")
            full_logit_errors.extend(
                abs(actual - float(expected))
                for actual, expected in zip(actual_full, expected_full)
            )
            actual_top_ids = sorted(
                range(len(actual_full)), key=lambda token_id: (-actual_full[token_id], token_id)
            )[:2]
            expected_top_ids = [int(value) for value in
                reference["per_token"][ordinal]["top_two_token_ids"]]
            if actual_top_ids != expected_top_ids:
                raise ValueError(f"full-logit top-two IDs differ at output ordinal {ordinal}")
        full_logit_value_count = len(full_logit_errors)
    elif full_logit_records:
        raise ValueError("Ares full-logit records are present without host reference vectors")

    per_token_ticks = [int(item[3]) for item in tokens]
    prefill_ticks = [int(step[8]) for step in prefill_steps]
    incremental_ticks = per_token_ticks[1:]
    ticks_per_second = int(start_match.group(1))
    rdram_bytes = int(start_match.group(2))
    memory_mib = rdram_bytes // (1024 * 1024)
    expansion_pak = "true" if rdram_bytes > 4 * 1024 * 1024 else "false"
    prompt_fixture = len(reference["prompt"].split())
    decode_heap = tuple(map(int, decoder_heap_match.groups()))
    residency_heap = tuple(map(int, residency_heap_match.groups()))
    warning_count = len(re.findall(r"\bwarning\b", log, flags=re.IGNORECASE))
    error_count = len(re.findall(r"T64BENCH,[^\n]*_ERROR,", log))
    if error_count:
        raise ValueError(f"Ares log has {error_count} benchmark errors")
    reproduction_log = f"/tmp/tensor64-model-decoder-reproduction-{prompt_fixture}word-{memory_mib}m.log"
    reproduction_report = (
        f"benchmarks/n64/build/model-decoder-reproduction-"
        f"{prompt_fixture}word-{memory_mib}m.md"
    )
    profile_text = profile_section(log, len(decode_steps))
    component_profiled = bool(LINEAR_PROFILE_RE.search(log))
    profile_mode = (
        "Component-level profiling is enabled in this capture."
        if component_profiled else
        "Component-level profiling is disabled in this capture."
    )
    heap_capture_note = (
        "Selected full-logit diagnostic records can add logging-path allocations."
        if full_logit_ordinals else
        "This capture contains no selected full-logit records."
    )
    full_logit_boundary = (
        "The selected full-logit vectors compare all vocabulary outputs at a small set of decode positions; they do not establish model quality or replace lifecycle and physical-hardware checks."
        if full_logit_ordinals else
        "This capture compares the selected top-two values at each generated step, not full-vocabulary logits. Separate full-logit reports cover selected decode states."
    )
    lifecycle_boundary = (
        "This single-prompt capture does not include A→B→A reset/replay or context-boundary checks."
    )
    layer_mixer_description = (
        "RoPE grouped-query attention in all six layers; no convolution state."
        if variant_name == "dense_gqa" else
        "RoPE grouped-query attention in two layers and gated depthwise convolution in four layers."
    )
    state_fields = tuple(map(int, residency_state_match.groups()))

    report = f"""# Tensor64 {variant_name} decoder capture — {backend_name}, Ares v148, {memory_mib} MiB

**Date:** 2026-10-01

**Scope:** complete {expected_count}-token greedy decode from the frozen {variant_name} seed-42 INT8 v2 pack, using {backend_description}. Timed regions cover `decoder_step` forward passes; they exclude greedy selection, logging, heap sampling, and loop overhead. This is one Ares ROM capture; the median is across incremental token steps, not repeated independent runs. {profile_mode} This is native macOS/arm64 Ares guest-counter evidence; no physical N64 or SummerCart64 performance is inferred.

## Result

- Prompt: `{reference['prompt']}` ({len(reference['prompt'].split())} words, {reference['prompt_token_count']} tokenizer tokens).
- Host and N64 {backend_name} paths generated {len(actual_ids)} tokens with **{identical_prefix_count} identical leading tokens**{'' if first_divergence is None else f' before the first divergence at output {first_divergence}'}.
- First generated token: `{actual_output_ids[0]}`; last: `{actual_output_ids[-1]}`. Generated-ID FNV-1a checksum: `{int(output_fields[3], 16):08x}`.
- Compared {len(logit_errors)} top-two logit values with matching token IDs across {len(margin_errors)} generated positions. Maximum absolute difference after rounding Ares values to 1e-6 is {max(logit_errors):.8g}; maximum top-two margin difference is {max(margin_errors):.8g}. Host top-two margins range from {min(reference_margins):.8g} to {max(reference_margins):.8g}.
{f'- Compared {full_logit_value_count:,} values across {len(full_logit_ordinals)} complete 8,192-logit vectors at output ordinals {full_logit_ordinals}. Maximum absolute logit difference is {max(full_logit_errors):.8g}; mean absolute difference is {statistics.mean(full_logit_errors):.8g}. The full-vector top-two IDs match the host at every selected step.' if full_logit_ordinals else '- This capture does not include selected-step full-logit vectors.'}
- Prompt-prefill forward steps: {len(prefill_ticks)} calls to `decoder_step`, totaling {sum(prefill_ticks):,} guest ticks ({sum(prefill_ticks) / ticks_per_second:.3f} Ares seconds). The first generated token uses logits from the final prefill step. This implementation computes the full vocabulary logits at every prefill position.
- Incremental forward steps for outputs 1–{expected_count - 1}: min {min(incremental_ticks):,}, median {statistics.median(incremental_ticks):,.1f}, mean {statistics.mean(incremental_ticks):,.1f}, max {max(incremental_ticks):,} guest ticks per `decoder_step`. At {ticks_per_second:,} guest ticks/s, the mean is {statistics.mean(incremental_ticks) / ticks_per_second:.3f} Ares seconds per forward step. Greedy selection, heap sampling, output/log overhead, and main-loop work are outside the timed region; these counters do not represent full application output throughput or physical timing.
- RDRAM map: {rdram_bytes:,} bytes. Before decoder execution the residency profile used {residency_heap[3]:,} B system heap and left {residency_heap[4]:,} B free. Decoder heap snapshots: `uordblks` {decode_heap[0]:,} B before, {decode_heap[1]:,} B after, {decode_heap[2]:,} B maximum sampled at {decode_heap[3]} token-step boundaries; system heap free after decode {decode_heap[8]:,} B. These snapshots do not include linked image sections or stack and are not a whole-process peak. {heap_capture_note}
- Emulator warnings in the complete log: {warning_count}.
- Resident model: {state_fields[4]:,} B requested live allocation, including {state_fields[0]:,} B FP32 KV state, {state_fields[1]:,} B convolution history, and {state_fields[2]:,} B planned auxiliary workspace; {residency_fields[2]} validated tensor records.

## Generated example

```text
{generated_text}
```

The model continues to produce repetitive, weak WikiText-style text. This run establishes a working numerical/runtime path, not useful assistant behavior or an architecture-quality result.

{profile_text}

## Comparison and implementation boundary

The host reference reads the exact packed checkpoint and uses per-row INT8 weights, dynamic symmetric INT8 activation quantization at each packed linear operator, FP32 row-scale epilogues, FP32 RMSNorm/nonlinear/state, incremental RoPE/GQA KV, and this mixer schedule: {layer_mixer_description} The N64 path uses {backend_description}. {backend_boundary} The ROM embeds a fixed pretokenized prompt ID sequence; it does not yet tokenize arbitrary user text or implement a prompt-entry UI. {full_logit_boundary}

This fixed pretokenized prompt is one input fixture. {lifecycle_boundary} Arbitrary tokenizer/UI support and physical N64 calibration remain open before runtime or architecture conclusions. The other miniature mixer variant remains the matched control.

## Artifact identity

- Model pack SHA-256: `{reference['pack']['pack_sha256']}`
- Host reference SHA-256: `{sha256(reference_path)}`
- Ares log SHA-256: `{sha256(log_path)}`
- ROM SHA-256: `{sha256(rom_path)}`
- N64 RDRAM map: {rdram_bytes:,} bytes; Ares v148; decoder enabled through the `MODEL_WEIGHTS_FILE` DragonFS asset.

## Reproduction

From the repository root:

```sh
/Applications/Ares.app/Contents/MacOS/ares \\
  --setting Input/Defocus=Block --setting Nintendo64/ExpansionPak={expansion_pak} \\
  {rom_repo_path} \\
  > {reproduction_log} 2>&1
.venv/bin/python benchmarks/n64/summarize_model_decoder.py \\
  --log {reproduction_log} \\
  --reference {reference_repo_path} \\
  --rom {rom_repo_path} \\
  --report {reproduction_report}
```
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps({
        "report": str(report_path),
        "generated_tokens": len(actual_ids),
        "exact_token_match": actual_ids == expected_ids,
        "first_divergence": first_divergence,
        "max_top_two_logit_error": max(logit_errors) if logit_errors else None,
        "max_top_two_margin_error": max(margin_errors) if margin_errors else None,
        "full_logit_value_count": full_logit_value_count,
        "max_full_logit_error": max(full_logit_errors) if full_logit_errors else None,
        "prefill_total_ticks": sum(prefill_ticks),
        "median_incremental_decoder_step_ticks_per_call": statistics.median(incremental_ticks),
    }, indent=2))


if __name__ == "__main__":
    main()
