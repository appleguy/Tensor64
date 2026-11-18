#!/usr/bin/env python3
"""Offline comparison of pinned Falcon full-prompt raw-SD transcripts; never uploads."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_falcon_w8_testfs import compare, INIT_PREFIX, PROMPT_PREFIX, STACK_FLOOR
    from .falcon_sd_bank_capture import verify_bank_capture
else:
    from audit_falcon_w8_testfs import compare, INIT_PREFIX, PROMPT_PREFIX, STACK_FLOOR
    from falcon_sd_bank_capture import verify_bank_capture

BANK = "ecfc7e7a194890e285d998e91f613cf255030f928fbdf213db115cba9c8cb0a1"
RUNTIME_ROM = "9fb1f1a00e3c940af9c6b9f208a536bd60844e0cf5aed6c4e049b50972e5c2e1"
RUNTIME_ORACLE = "45fc7a17c2e3deb8a8e2bebe10eab4184027ff9ac2c79d8c4c3b91e3eb476672"
CADENCE_ROM = "599c288d8a94733814c944f61fa6af6f80a301536bc3d3c96c808d6a3aedd8c9"
CADENCE_PREFIX = "T64BENCH,W8_CADENCE"
CADENCE_START = re.compile(CADENCE_PREFIX + r"_START,hz=46875000,ticks=([0-9]{1,20})")
CADENCE_ROW = re.compile(CADENCE_PREFIX + r",n=([0-9]{1,2}),ticks=([0-9]{1,20})")
CADENCE_HZ = 46_875_000
CART_PREFIX = "T64BENCH,W8_PROMPT_CART,"
CART = re.compile(CART_PREFIX + r"index=1,ids=14,base=1006a3b0,extent=1506868,"
                  r"init_reads=2,init_bytes=40,encode_reads=116,encode_bytes=42116,"
                  r"sp=([0-9a-f]{8}),stack_free=([0-9]+)")
ARTIFACTS = ("rom", "verifier_rom", "bank_log", "sram", "oracle")
BYTE_INPUTS = frozenset(("bank_log", "sram", "oracle"))


def payload(sram):
    size = int.from_bytes(sram[8:12], "big")
    return sram[16:16 + size]


def runtime_cart(sram, *, cadence=False):
    # Called only after compare() established a complete, well-formed capture.
    lines = payload(sram).decode("utf-8").split("\n")[:-1]
    init, = (i for i, row in enumerate(lines) if row.startswith(INIT_PREFIX))
    prompt, = (i for i, row in enumerate(lines) if row.startswith(PROMPT_PREFIX))
    markers = [(i, row) for i, row in enumerate(lines) if row.startswith(CART_PREFIX)]
    if len(markers) != 1 or not init < markers[0][0] < prompt:
        raise ValueError("expected one raw runtime cart marker between init and prompt")
    pattern = CART
    base, reads = "0x1006a3b0", 116
    if cadence:  # Distinct ROM layout and independently replayed DMA boundaries.
        pattern = re.compile(CART.pattern.replace("1006a3b0", "1006a5b0").replace("reads=116", "reads=118"))
        base, reads = "0x1006a5b0", 118
    match = pattern.fullmatch(markers[0][1])
    if not match:
        raise ValueError("raw runtime cart marker differs from linked PI replay")
    sp, space = int(match[1], 16), int(match[2])
    if sp % 8 or space != sp - STACK_FLOOR or not 32768 <= space <= 65536:
        raise ValueError("unsafe raw runtime cart stack reserve")
    return dict(base=base, bytes=1506868, fresh_ids_matched=14,
                init_reads=2, init_bytes=40, encode_reads=reads, encode_bytes=42116,
                sp=f"0x{sp:08x}", stack_free=space)


def runtime_profile(sram):
    # This profile is candidate-specific. Historical TestFS uses the same
    # marker spellings, but its inner bracket is DFS, not cart_card_rd_dram.
    from codesign.event_sim.audit_falcon_w8_testfs_traffic import PROFILE, STEP_INDICES, rows
    from scripts.audit_falcon_w8_testfs import EMIT_PREFIX, TOKEN_PREFIX

    lines = payload(sram).decode("utf-8").split("\n")[:-1]
    parsed = rows(lines)
    start, = (i for i, line in enumerate(lines) if line.startswith(PROMPT_PREFIX))
    emitted = [i for i, line in enumerate(lines) if line.startswith(EMIT_PREFIX)]
    crc_lines = [i for i, line in enumerate(lines) if line.startswith(TOKEN_PREFIX)]
    profile_lines = [i for i, line in enumerate(lines) if PROFILE.fullmatch(line)]
    windows = [(start, emitted[0])] + [(crc_lines[n - 1], emitted[n]) for n in STEP_INDICES]
    for (left, right), i in zip(windows, profile_lines, strict=True):
        if not left < i < i + 2 < right:
            raise ValueError("raw profile does not lie in its emitted-token window")
    counts = [(110739456, 110873600)] + [(103071744, 103199232)] * len(STEP_INDICES)
    report = []
    for r, expected in zip(parsed, counts, strict=True):
        if (r["payload_bytes"], r["testfs_sector_read_bytes"]) != expected:
            raise ValueError("raw profile bytes disagree with the pinned C read plan")
        report.append(dict(window=r["scope"], index=r["n"], payload_bytes=expected[0],
                           sector_request_bytes=expected[1], compute_ticks=r["guest_total_ticks"],
                           forward_ticks=r["guest_forward_ticks"], head_ticks=r["guest_head_ticks"],
                           bank_wrapper_ticks=r["guest_bank_wrapper_ticks"],
                           raw_read_bracket_ticks=r["guest_dfs_read_bracket_ticks"]))
    return dict(rows=report, scope="six sparse compute windows; not full-token or wall time",
                accounting="forward + head = compute; raw read bracket within wrapper within compute",
                excludes="startup, tokenizer, token-piece lookup, rendering, unsampled compute windows",
                speed_gate_verified=False)


def runtime_cadence(sram):
    from scripts.audit_falcon_w8_testfs import ROWS, TEXT_DONE, TOKEN_PREFIX

    lines = payload(sram).decode("utf-8").split("\n")[:-1]
    final_crc = max(i for i, line in enumerate(lines) if line.startswith(TOKEN_PREFIX))
    text_done, = (i for i, line in enumerate(lines) if line.startswith(TEXT_DONE))
    burst = [(i, line) for i, line in enumerate(lines) if line.startswith(CADENCE_PREFIX)]
    if len(burst) != ROWS + 1 or not final_crc < burst[0][0] or not burst[-1][0] < text_done:
        raise ValueError("expected complete deferred cadence burst after parity rows")
    if [i for i, _ in burst] != list(range(burst[0][0], burst[0][0] + ROWS + 1)):
        raise ValueError("expected contiguous cadence burst")
    start = CADENCE_START.fullmatch(burst[0][1])
    samples = [CADENCE_ROW.fullmatch(line) for _, line in burst[1:]]
    if not start or any(not m or int(m[1]) != j for j, m in enumerate(samples)):
        raise ValueError("invalid cadence reference clock or ordered indices")
    ticks = [int(start[1]), *(int(m[2]) for m in samples)]
    if ticks[-1] >= 1 << 64 or any(not a < b for a, b in zip(ticks, ticks[1:])):
        raise ValueError("cadence counter is out of range or not strictly increasing")
    intervals = [b - a for a, b in zip(ticks, ticks[1:])]
    steady = intervals[1:]
    return dict(scope="prompt accepted to first status update; then status to status, not external wall time",
                nominal_counter_hz=CADENCE_HZ, accepted_to_first_status_ticks=intervals[0],
                accepted_to_first_status_ms_nominal=intervals[0]*1000/CADENCE_HZ,
                steady_intervals_ticks=steady,
                steady_mean_ms_nominal=sum(steady)*1000/(len(steady)*CADENCE_HZ),
                steady_max_ms_nominal=max(steady)*1000/CADENCE_HZ,
                steady_intervals_over_nominal_750ms=sum(d*1000 > 750*CADENCE_HZ for d in steady),
                speed_gate_verified=False)


def reconcile_cadence_profile(cadence, profile):
    """Partition the six measured intervals on the source's single counter."""
    intervals = [cadence["accepted_to_first_status_ticks"], *cadence["steady_intervals_ticks"]]
    result = []
    for row in profile["rows"]:
        # SMOL_STEP n is the compute *after* status n-1, producing
        # emitted ID / status n. The prefill index is the input length,
        # not an output token index.
        token = 0 if row["window"] == "prefill" else row["index"]
        outer = intervals[token]
        compute = row["compute_ticks"]
        wrapper = row["bank_wrapper_ticks"]
        read = row["raw_read_bracket_ticks"]
        if not 0 < read <= wrapper <= compute <= outer:
            raise ValueError(f"raw compute brackets exceed status cadence for emitted token {token}")
        result.append(dict(emitted_index=token, status_interval_ticks=outer,
                           raw_read_bracket_ticks=read,
                           other_bank_wrapper_ticks=wrapper-read,
                           compute_outside_bank_wrapper_ticks=compute-wrapper,
                           outside_profiled_compute_ticks=outer-compute))
    return dict(scope="same-counter disjoint elapsed intervals, not engine utilization",
                sampled_intervals=result,
                unsampled_steady_intervals=len(intervals)-len(result),
                physical_elapsed_verified=False)


def audit(paths, pins, *, runtime_prompt=False, profile=False, cadence=False):
    if (profile or cadence) and not runtime_prompt:
        raise ValueError("raw timing profile requires the runtime-prompt pin")
    contents, hashes = {}, {}
    for name in ARTIFACTS:
        if name in BYTE_INPUTS:
            contents[name] = paths[name].read_bytes()
            hashes[name] = hashlib.sha256(contents[name]).hexdigest()
        else:
            with paths[name].open("rb") as artifact:
                hashes[name] = hashlib.file_digest(artifact, "sha256").hexdigest()
        if hashes[name] != pins[name]:
            raise ValueError(f"{name} does not match its independently supplied pin")
    if hashes["rom"] == hashes["verifier_rom"]:
        raise ValueError("decoder and verifier ROM must be different artifacts")
    if runtime_prompt and (hashes["rom"], hashes["oracle"]) != (CADENCE_ROM if cadence else RUNTIME_ROM, RUNTIME_ORACLE):
        raise ValueError("runtime-prompt ROM and C oracle do not match the fixture pins")
    if not contents["bank_log"].endswith(b"\n"):
        raise ValueError("bank log does not end at a complete transport line")
    verify_bank_capture(contents["bank_log"], lba=10000000, sectors=201848, bank_sha=BANK)
    result = compare(contents["sram"], contents["oracle"], context=64, max_prompt=19,
                     prompt_index=1, prompt_tokens=14, raw_sd=True)
    if not cadence and (hashes["rom"] == CADENCE_ROM or any(
            row.startswith(CADENCE_PREFIX.encode()) for row in payload(contents["sram"]).split(b"\n"))):
        raise ValueError("cadence candidate requires the cadence profile")
    if runtime_prompt:
        result["runtime_cart"] = runtime_cart(contents["sram"], cadence=cadence)
        if cadence:
            if result["first_divergence"] is not None:
                raise ValueError("cannot attribute cadence to a divergent C sampler run")
            result["cadence"] = runtime_cadence(contents["sram"])
        if profile:
            if result["first_divergence"] is not None:
                raise ValueError("cannot attribute timing to a divergent C sampler run")
            result["profile"] = runtime_profile(contents["sram"])
            if cadence:
                result["cadence_profile_join"] = reconcile_cadence_profile(result["cadence"], result["profile"])
    elif hashes["rom"] == RUNTIME_ROM or any(
            line.startswith(CART_PREFIX.encode()) for line in payload(contents["sram"]).split(b"\n")):
        raise ValueError("cart tokenizer capture requires the runtime-prompt profile")
    result.update(sha256=hashes, bank_sha256=BANK, card_identity_verified=False,
                  exclusive_admission_verified=False, capture_origin_verified=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ARTIFACTS:
        flag = "--" + name.replace("_", "-")
        parser.add_argument(flag, type=Path, required=True)
        parser.add_argument(flag + "-sha256", required=True)
    parser.add_argument("--runtime-prompt", action="store_true")
    parser.add_argument("--profile", action="store_true", help="also audit sparse raw compute counters")
    parser.add_argument("--cadence", action="store_true", help="audit the distinct 32-row cadence ROM")
    args = vars(parser.parse_args())
    try:
        result = audit(args, {name: args[name + "_sha256"] for name in ARTIFACTS},
                       runtime_prompt=args["runtime_prompt"], profile=args["profile"], cadence=args["cadence"])
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"No raw tape receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, indent=2))
    return int(result["first_divergence"] is not None)


if __name__ == "__main__":
    raise SystemExit(main())
