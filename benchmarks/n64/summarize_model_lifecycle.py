#!/usr/bin/env python3
"""Check same-runtime decoder replay, full-logit, and context-boundary captures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


TRIAL_START_RE = re.compile(
    r"T64BENCH,MODEL_LIFECYCLE_TRIAL_START,trial=([^,]+),prompt=(.*),"
    r"prompt_tokens=(\d+),new_tokens=(\d+),context=(\d+)"
)
TRIAL_DONE_RE = re.compile(
    r"T64BENCH,MODEL_LIFECYCLE_TRIAL_DONE,trial=([^,]+),generated_tokens=(\d+),"
    r"id_fnv1a=([0-9a-fA-F]+),replay_ids_exact=(\d+),"
    r"replay_selected_vectors_exact=(\d+)"
)
STEP_RE = re.compile(
    r"T64BENCH,MODEL_DECODE_STEP,position=(\d+),phase=(prefill|decode),"
    r"input_id=(\d+),next_id=(\d+),top0_id=(\d+),top0_micro=(-?\d+),"
    r"top1_id=(\d+),top1_micro=(-?\d+),ticks=(\d+)"
)
TOKEN_RE = re.compile(
    r"T64BENCH,MODEL_DECODE_TOKEN,ordinal=(\d+),position=(\d+),"
    r"token_id=(\d+),ticks=(\d+)"
)
FULL_RE = re.compile(
    r"T64BENCH,MODEL_DECODE_FULL,ordinal=(\d+),position=(\d+),"
    r"base=(\d+),values=([^\n]*)"
)
OUTPUT_RE = re.compile(
    r"T64BENCH,MODEL_DECODE_OUTPUT,generated_tokens=(\d+),first_id=(\d+),"
    r"last_id=(\d+),id_fnv1a=([0-9a-fA-F]+),top0_micro=(-?\d+),"
    r"top1_id=(\d+),top1_micro=(-?\d+)"
)
CONTEXT_RE = re.compile(
    r"T64BENCH,MODEL_CONTEXT_CHECK,last_position=(\d+),last_position_accepted=(\d+),"
    r"last_position_finite=(\d+),over_limit_rejected=(\d+),"
    r"request_buffers_unchanged=(\d+),position_128_rejected=(\d+),"
    r"step_buffers_unchanged=(\d+)"
)
RESULT_RE = re.compile(
    r"T64BENCH,MODEL_LIFECYCLE_RESULT,replay_ids_exact=(\d+),"
    r"replay_selected_vectors_exact=(\d+),context_checks_pass=(\d+)"
)
START_RE = re.compile(r"T64BENCH,START,[^\n]*ticks_per_sec=(\d+),rdram_bytes=(\d+)")
MAX_ABS_LOGIT_ERROR = 1e-5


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


def parse_full_vectors(section: str, reference: dict, label: str) -> dict[int, list[float]]:
    requested = [int(value) for value in reference.get("full_logit_ordinals", [])]
    if requested != [0, 49, 99]:
        raise ValueError(f"{label}: expected full-logit ordinals [0, 49, 99]")
    per_token = reference["per_token"]
    vectors: dict[int, list[float]] = {}
    for match in FULL_RE.finditer(section):
        ordinal, position, base = map(int, match.groups()[:3])
        if ordinal not in requested:
            raise ValueError(f"{label}: unexpected full-logit ordinal {ordinal}")
        expected_position = int(per_token[ordinal]["position"])
        independently_expected_position = int(reference["prompt_token_count"]) + ordinal - 1
        if position != expected_position or position != independently_expected_position:
            raise ValueError(f"{label}: full-logit position is wrong at ordinal {ordinal}")
        values = [float(value) for value in match.group(4).split(",")]
        vector = vectors.setdefault(ordinal, [])
        if base != len(vector) or len(values) != 16 or any(not math.isfinite(v) for v in values):
            raise ValueError(f"{label}: invalid or non-contiguous vector chunk at ordinal {ordinal}")
        vector.extend(values)

    if sorted(vectors) != requested:
        raise ValueError(f"{label}: selected full-logit coverage is incomplete")

    vocab_size = int(reference["pack"]["vocab_size"])
    errors: list[float] = []
    per_vector: list[tuple[int, float, int]] = []
    for ordinal in requested:
        actual = vectors[ordinal]
        expected = per_token[ordinal].get("full_logits")
        if expected is None or len(expected) != vocab_size or len(actual) != vocab_size:
            raise ValueError(f"{label}: full vector has wrong size at ordinal {ordinal}")
        expected = [float(value) for value in expected]
        if any(not math.isfinite(value) for value in expected):
            raise ValueError(f"{label}: host reference contains non-finite logits at ordinal {ordinal}")
        vector_errors = [abs(a - b) for a, b in zip(actual, expected)]
        vector_max = max(vector_errors)
        worst_token_id = vector_errors.index(vector_max)
        if vector_max > MAX_ABS_LOGIT_ERROR:
            raise ValueError(
                f"{label}: ordinal {ordinal} max logit error {vector_max:.8g} "
                f"exceeds {MAX_ABS_LOGIT_ERROR:.8g} at token {worst_token_id}"
            )
        errors.extend(vector_errors)
        per_vector.append((ordinal, vector_max, worst_token_id))
        actual_top = sorted(range(vocab_size), key=lambda i: (-actual[i], i))[:2]
        host_top = [int(value) for value in per_token[ordinal]["top_two_token_ids"]]
        if actual_top != host_top:
            raise ValueError(f"{label}: selected top-two IDs differ at ordinal {ordinal}")
    return {
        "vectors": vectors,
        "value_count": len(errors),
        "max_error": max(errors),
        "mean_error": statistics.mean(errors),
        "per_vector": per_vector,
    }


def check_trial(section: str, label: str, prompt: str, prompt_count: int,
    output_count: int, reference: dict) -> dict:
    expected_prompt_ids = [int(value) for value in reference["prompt_token_ids"]]
    expected_ids = [int(value) for value in reference["generated_token_ids"]]
    per_token = reference["per_token"]
    if reference["prompt"] != prompt or len(expected_prompt_ids) != prompt_count:
        raise ValueError(f"{label}: host prompt differs from the Ares trial")
    if int(reference["prompt_token_count"]) != prompt_count:
        raise ValueError(f"{label}: host prompt-count metadata is inconsistent")
    if len(expected_ids) != output_count or len(per_token) != output_count:
        raise ValueError(f"{label}: host output count differs from the Ares trial")
    if int(reference["generated_tokens"]) != output_count:
        raise ValueError(f"{label}: host generated-token metadata is inconsistent")
    if prompt_count + output_count != int(reference["pack"]["context"]):
        raise ValueError(f"{label}: fixture does not exercise the exact context-count boundary")
    if expected_ids != [int(item["predicted_token_id"]) for item in per_token]:
        raise ValueError(f"{label}: host generated IDs disagree with per-token predictions")
    vocab_size = int(reference["pack"]["vocab_size"])
    if any(token_id < 0 or token_id >= vocab_size
            for token_id in expected_prompt_ids + expected_ids):
        raise ValueError(f"{label}: host token ID is outside the vocabulary")
    for ordinal, item in enumerate(per_token):
        if int(item["position"]) != prompt_count + ordinal - 1:
            raise ValueError(f"{label}: host reference position is wrong at output {ordinal}")
        top_ids = [int(value) for value in item["top_two_token_ids"]]
        top_values = [float(value) for value in item["top_two_logits"]]
        if len(top_ids) != 2 or len(set(top_ids)) != 2 or len(top_values) != 2 or \
                any(not math.isfinite(value) for value in top_values):
            raise ValueError(f"{label}: host top-two record is malformed at output {ordinal}")
        if expected_ids[ordinal] != top_ids[0]:
            raise ValueError(f"{label}: host greedy ID is not its top-two winner at output {ordinal}")
        if any(token_id < 0 or token_id >= vocab_size for token_id in top_ids):
            raise ValueError(f"{label}: host top-two ID is outside the vocabulary")

    token_records = [tuple(map(int, match.groups())) for match in TOKEN_RE.finditer(section)]
    if [item[0] for item in token_records] != list(range(output_count)):
        raise ValueError(f"{label}: Ares token ordinals are not contiguous")
    if [item[1] for item in token_records] != list(range(prompt_count, prompt_count + output_count)):
        raise ValueError(f"{label}: Ares generated positions are not contiguous")
    actual_ids = [item[2] for item in token_records]
    if actual_ids != expected_ids:
        raise ValueError(f"{label}: Ares generated IDs differ from fresh host reference")

    steps = [tuple(match.groups()) for match in STEP_RE.finditer(section)]
    prefill = [step for step in steps if step[1] == "prefill"]
    decode = [step for step in steps if step[1] == "decode"]
    if [int(step[0]) for step in prefill] != list(range(prompt_count)) or \
            [int(step[2]) for step in prefill] != expected_prompt_ids:
        raise ValueError(f"{label}: prompt prefill positions or IDs differ")
    if [int(step[0]) for step in decode] != list(range(prompt_count, prompt_count + output_count - 1)) or \
            [int(step[2]) for step in decode] != expected_ids[:-1]:
        raise ValueError(f"{label}: incremental decode positions or input IDs differ")
    producing_steps = [prefill[-1], *decode]
    for ordinal, (step, expected) in enumerate(zip(producing_steps, per_token)):
        if int(step[3]) != expected_ids[ordinal]:
            raise ValueError(f"{label}: forward-step prediction differs at output {ordinal}")
        if [int(step[4]), int(step[6])] != [int(value) for value in expected["top_two_token_ids"]]:
            raise ValueError(f"{label}: top-two IDs differ at output {ordinal}")

    full = parse_full_vectors(section, reference, label)
    done_matches = list(TRIAL_DONE_RE.finditer(section))
    if len(done_matches) != 1:
        raise ValueError(f"{label}: missing or duplicate lifecycle completion record")
    done = done_matches[0].groups()
    if done[0] != label or int(done[1]) != output_count or int(done[2], 16) != fnv1a_u16(actual_ids):
        raise ValueError(f"{label}: lifecycle completion summary does not match token records")
    expected_replay_flag = "1"
    if done[3:] != (expected_replay_flag, expected_replay_flag):
        raise ValueError(f"{label}: ROM reported an unsuccessful lifecycle comparison")
    output_matches = list(OUTPUT_RE.finditer(section))
    if len(output_matches) != 1:
        raise ValueError(f"{label}: missing or duplicate decoder output summary")
    output = output_matches[0].groups()
    if (int(output[0]) != output_count or int(output[1]) != actual_ids[0] or
            int(output[2]) != actual_ids[-1] or int(output[3], 16) != fnv1a_u16(actual_ids)):
        raise ValueError(f"{label}: decoder output summary differs from token records")
    for marker in ("MODEL_DECODE_START", "MODEL_DECODE_DONE", "MODEL_DECODE_HEAP"):
        if section.count(f"T64BENCH,{marker}") != 1:
            raise ValueError(f"{label}: expected exactly one {marker} record")
    return {
        "label": label,
        "prompt": prompt,
        "prompt_count": prompt_count,
        "output_count": output_count,
        "ids": actual_ids,
        "vectors": full["vectors"],
        "vector_count": full["value_count"],
        "max_error": full["max_error"],
        "mean_error": full["mean_error"],
        "per_vector": full["per_vector"],
        "top_two_match": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--reference-a", type=Path, required=True)
    parser.add_argument("--reference-b", type=Path, required=True)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    log_path, ref_a_path, ref_b_path, rom_path, report_path = (
        path.expanduser().resolve() for path in
        (args.log, args.reference_a, args.reference_b, args.rom, args.report)
    )
    log = log_path.read_text(encoding="utf-8", errors="replace")
    ref_a = json.loads(ref_a_path.read_text(encoding="utf-8"))
    ref_b = json.loads(ref_b_path.read_text(encoding="utf-8"))
    if "T64BENCH,DONE" not in log or "T64BENCH,MODEL_RESIDENCY_DONE" not in log:
        raise ValueError("Ares run is incomplete")
    if ref_a["pack"] != ref_b["pack"] or ref_a["tokenizer_sha256"] != ref_b["tokenizer_sha256"]:
        raise ValueError("prompt references do not share the same pack and tokenizer")
    error_records = re.findall(r"T64BENCH,[^\n]*ERROR[^\n]*", log)
    expected_error = "T64BENCH,MODEL_DECODE_ERROR,context_overflow,prompt_tokens=4,new_tokens=125,context=128"
    if error_records != [expected_error]:
        raise ValueError(f"unexpected decoder error records: {error_records}")

    starts = list(TRIAL_START_RE.finditer(log))
    done_records = list(TRIAL_DONE_RE.finditer(log))
    if len(starts) != 3 or [match.group(1) for match in done_records] != ["A1", "B", "A2"]:
        raise ValueError("Ares log must contain exactly three lifecycle trials")
    if (log.count("T64BENCH,MODEL_RESIDENCY_DONE") != 1 or
            log.count("T64BENCH,MODEL_LIFECYCLE_RESULT,") != 1 or
            log.count("T64BENCH,MODEL_CONTEXT_CHECK,") != 1 or
            log.count("T64BENCH,DONE") != 1 or
            log.count("T64BENCH,MODEL_DECODE_START,") != 3 or
            log.count("T64BENCH,MODEL_DECODE_DONE,") != 3):
        raise ValueError("Ares lifecycle, context, residency, or completion records are duplicated")
    trials = []
    for index, match in enumerate(starts):
        label, prompt, prompt_count, output_count, context = match.groups()
        if label != ["A1", "B", "A2"][index] or int(context) != 128:
            raise ValueError("lifecycle trial order or context is invalid")
        done_match = re.search(
            rf"T64BENCH,MODEL_LIFECYCLE_TRIAL_DONE,trial={re.escape(label)},[^\n]*",
            log[match.end():],
        )
        if not done_match:
            raise ValueError(f"lifecycle trial {label} did not finish")
        section = log[match.end():match.end() + done_match.end()]
        if TRIAL_START_RE.search(section):
            raise ValueError(f"lifecycle trial {label} overlaps or duplicates another trial")
        reference = ref_b if label == "B" else ref_a
        trials.append(check_trial(section, label, prompt, int(prompt_count),
            int(output_count), reference))

    if trials[0]["ids"] != trials[2]["ids"] or trials[0]["vectors"] != trials[2]["vectors"]:
        raise ValueError("A replay after the intervening prompt differs from the first run")
    lifecycle_result = RESULT_RE.search(log)
    if not lifecycle_result or lifecycle_result.groups() != ("1", "1", "1"):
        raise ValueError("ROM did not report exact replay and context-check success")
    context_check = CONTEXT_RE.search(log)
    if not context_check or context_check.groups() != ("127", "1", "1", "1", "1", "1", "1"):
        raise ValueError("ROM context-boundary checks did not all pass")
    start = START_RE.search(log)
    if not start:
        raise ValueError("Ares log lacks clock and RDRAM metadata")
    warning_lines = [line for line in log.splitlines() if "warning" in line.lower()]
    if warning_lines:
        raise ValueError("Ares reported warnings: " + " | ".join(warning_lines[:4]))

    report = f"""# Tensor64 decoder lifecycle and context-boundary capture

**Date:** 2026-10-01

**Environment:** Ares v148 under native macOS/arm64, {int(start.group(2)):,} bytes RDRAM

**Scope:** One resident runtime loads the hybrid INT8 pack once, then resets and decodes prompt A, prompt B, and prompt A again. Each accepted request exactly fills its 128-token prompt-plus-output budget.

## Result

| Trial | Prompt tokens | Output tokens | Host IDs exact | Max full-logit absolute error | Mean error |
|---|---:|---:|---|---:|---:|
""" + "\n".join(
        f"| {trial['label']} — {trial['prompt']} | {trial['prompt_count']} | "
        f"{trial['output_count']} | yes | {trial['max_error']:.8g} | "
        f"{trial['mean_error']:.8g} |"
        for trial in trials
    ) + f"""

Each trial compares {trials[0]['vector_count']:,} vocabulary values across full vectors at output ordinals 0, 49, and 99. All selected top-two IDs and all generated IDs match their fresh host references. A1 and A2 also match each other exactly across all generated IDs and each selected FP32 vector after an intervening different prompt. The ROM's direct replay check and independent log parser both report exact equality.

The absolute full-logit limit is `{MAX_ABS_LOGIT_ERROR:.0e}`. It was chosen after observing these captures, so it is **post-hoc here**; predeclare it before the next expanded numerical suite. Per-vector maxima and worst token IDs are: {"; ".join(f"{trial['label']} ordinal {ordinal}: {maximum:.8g} at token {token_id}" for trial in trials for ordinal, maximum, token_id in trial['per_vector'])}.

Each accepted request uses the full prompt-plus-output count of 128. The final generated token is placed at sequence position 127, but the decoder does not run a forward step there because that token has no successor to predict. A separate isolated probe accepted a finite-result `decoder_step` at position 127 and rejected position 128; it does not establish host parity for a contiguous 128th forward step. An over-limit request was rejected before changing KV state, convolution state, prompt IDs, or logits, and the direct position-128 rejection left those buffers byte-identical. Exact context-check fields: `{context_check.group(0)}`.

The captures use deterministic greedy decoding, not a quality evaluation. The diagnostic lifecycle ROM has additional static replay storage; its memory footprint is not the ordinary runtime profile. Ares counters do not calibrate physical N64 performance.

## Artifact identity

- ROM SHA-256: `{sha256(rom_path)}`
- Ares log SHA-256: `{sha256(log_path)}`
- Prompt A host reference SHA-256: `{sha256(ref_a_path)}`
- Prompt B host reference SHA-256: `{sha256(ref_b_path)}`
- Ares warnings: 0

## Reproduction

From the repository root:

```sh
set -e
(
  cd benchmarks/n64
  N64_INST=/Users/tech/.local/share/n64-toolchain make -B \\
    MODEL_WEIGHTS_FILE=results/tensor64-model-hybrid-seed0042-int8-pack-v2-2026-10-01.bin \\
    MODEL_PROMPT_FIXTURE=3 MODEL_LIFECYCLE=1 MODEL_FULL_LOGITS=0
  cp tensor64_bench.z64 /tmp/tensor64-model-lifecycle-reproduction.z64
)
T64_TOKENIZER_PATH="$HOME/Library/Caches/Tensor64/miniature/data/wikitext103-byte-bpe-8192.json"
T64_PACK_PATH=benchmarks/n64/results/tensor64-model-hybrid-seed0042-int8-pack-v2-2026-10-01.bin
.venv/bin/python experiments/miniature/n64_decode_reference.py \\
  --pack "$T64_PACK_PATH" --tokenizer "$T64_TOKENIZER_PATH" \\
  --prompt "In 1945 Japan" --max-new-tokens 124 \\
  --full-logit-ordinals 0 49 99 --output /tmp/tensor64-lifecycle-a.json
.venv/bin/python experiments/miniature/n64_decode_reference.py \\
  --pack "$T64_PACK_PATH" --tokenizer "$T64_TOKENIZER_PATH" \\
  --prompt "During the early years of the twentieth century," --max-new-tokens 115 \\
  --full-logit-ordinals 0 49 99 --output /tmp/tensor64-lifecycle-b.json
/Applications/Ares.app/Contents/MacOS/ares \\
  --setting Input/Defocus=Block --setting Nintendo64/ExpansionPak=false \\
  /tmp/tensor64-model-lifecycle-reproduction.z64 \\
  > /tmp/tensor64-model-lifecycle-reproduction.log 2>&1
.venv/bin/python benchmarks/n64/summarize_model_lifecycle.py \\
  --log /tmp/tensor64-model-lifecycle-reproduction.log \\
  --reference-a /tmp/tensor64-lifecycle-a.json \\
  --reference-b /tmp/tensor64-lifecycle-b.json \\
  --rom /tmp/tensor64-model-lifecycle-reproduction.z64 \\
  --report /tmp/tensor64-model-lifecycle-reproduction.md
```
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(report_path)


if __name__ == "__main__":
    main()
