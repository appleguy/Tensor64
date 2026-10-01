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
            not start_match or not decode_start_match):
        raise ValueError("Ares capture is missing decode metadata, output, or heap evidence")
    if (decode_start_match.group(2) != reference["prompt"] or
            int(decode_start_match.group(3)) != prompt_count or
            int(decode_start_match.group(4)) != expected_count or
            int(decode_start_match.group(5)) != int(reference["pack"]["context"])):
        raise ValueError("Ares prompt or decode dimensions differ from the host reference")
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

    report = f"""# Tensor64 hybrid decoder capture — Ares v148, {memory_mib} MiB

**Date:** 2026-10-01

**Scope:** complete 100-token greedy decode from the frozen hybrid seed-42 INT8 v2 pack. Timed regions cover `decoder_step` forward passes; they exclude greedy selection, logging, heap sampling, and loop overhead. This is native macOS/arm64 Ares guest-counter evidence; no physical N64 or SummerCart64 performance is inferred.

## Result

- Prompt: `{reference['prompt']}` ({len(reference['prompt'].split())} words, {reference['prompt_token_count']} tokenizer tokens).
- Host and N64 scalar C paths generated {len(actual_ids)} tokens with **{identical_prefix_count} identical leading tokens**{'' if first_divergence is None else f' before the first divergence at output {first_divergence}'}.
- First generated token: `{actual_output_ids[0]}`; last: `{actual_output_ids[-1]}`. Generated-ID FNV-1a checksum: `{int(output_fields[3], 16):08x}`.
- Compared top-two logits with matching IDs at {len(logit_errors)} positions. Maximum absolute difference after rounding Ares values to 1e-6 is {max(logit_errors):.8g}; maximum top-two margin difference is {max(margin_errors):.8g} across {len(margin_errors)} positions. Host top-two margins range from {min(reference_margins):.8g} to {max(reference_margins):.8g}.
{f'- Compared {full_logit_value_count:,} values across {len(full_logit_ordinals)} complete 8,192-logit vectors at output ordinals {full_logit_ordinals}. Maximum absolute logit difference is {max(full_logit_errors):.8g}; mean absolute difference is {statistics.mean(full_logit_errors):.8g}. The full-vector top-two IDs match the host at every selected step.' if full_logit_ordinals else '- This capture does not include selected-step full-logit vectors.'}
- Prompt-prefill forward steps: {len(prefill_ticks)} calls to `decoder_step`, totaling {sum(prefill_ticks):,} guest ticks ({sum(prefill_ticks) / ticks_per_second:.3f} Ares seconds). The first generated token uses logits from the final prefill step. This implementation computes the full vocabulary logits at every prefill position.
- Incremental forward steps for outputs 1–99: min {min(incremental_ticks):,}, median {statistics.median(incremental_ticks):,.1f}, mean {statistics.mean(incremental_ticks):,.1f}, max {max(incremental_ticks):,} guest ticks per `decoder_step`. At {ticks_per_second:,} guest ticks/s, the mean is {statistics.mean(incremental_ticks) / ticks_per_second:.3f} Ares seconds per forward step. Greedy selection, heap sampling, output/log overhead, and main-loop work are outside the timed region; these counters do not represent full application output throughput or physical timing.
- RDRAM map: {rdram_bytes:,} bytes. Before decoder execution the residency profile used {residency_heap[3]:,} B system heap and left {residency_heap[4]:,} B free. Decoder heap snapshots: `uordblks` {decode_heap[0]:,} B before, {decode_heap[1]:,} B after, {decode_heap[2]:,} B maximum sampled at {decode_heap[3]} token-step boundaries; system heap free after decode {decode_heap[8]:,} B. These snapshots do not include linked image sections or stack and are not a whole-process peak. Full-vector capture emits diagnostic log records between steps, so its final heap counters include any logging-path allocations.
- Emulator warnings in the complete log: {warning_count}.

## Generated example

```text
{generated_text}
```

The model continues to produce repetitive, weak WikiText-style text. This run establishes a working numerical/runtime path, not useful assistant behavior or an architecture-quality result.

## Comparison and implementation boundary

The host reference reads the exact packed checkpoint and uses per-row INT8 weights, dynamic symmetric INT8 activation quantization at each packed linear operator, FP32 row-scale epilogues, FP32 RMSNorm/nonlinear/recurrent state, incremental RoPE/GQA KV, and gated depthwise convolution. The N64 path currently performs scalar CPU INT8 dots; it does not yet use the RSP for full decoder projections. The ROM embeds a fixed pretokenized prompt ID sequence; it does not yet tokenize arbitrary user text or implement a prompt-entry UI. The selected full-logit vectors compare all vocabulary outputs at a small set of decode positions; they do not establish model quality or replace lifecycle and physical-hardware checks.

This fixed pretokenized prompt is one input fixture. Arbitrary tokenizer/UI support, reset/replay, context overflow, a dense-GQA control decoder, and measured RSP projection remain open before runtime or architecture conclusions. Physical hardware remains uncalibrated.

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
