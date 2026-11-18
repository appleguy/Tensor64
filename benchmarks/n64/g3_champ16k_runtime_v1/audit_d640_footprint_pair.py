#!/usr/bin/env python3
"""Audit retained D640 E10 physical footprint captures on the host, without a runner."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

STRICT = 7_597_480
MEMORY = 8 * 1024 * 1024
CLOCK = 46_875_000  # CP0 Count, not the VR4300 core clock.
STACK_RESERVE = 65_536
STACK_CANARY_BYTES = 64
# Roles are comparison labels, not authority to deploy these ROMs.
CAPTURES = {
    "v8k_random": ("d640-synth/v8k", "build2", "run1_out/raw-1", "expected-t75.txt", 8192),
    "v16k_random": ("d640-synth", "build_e10_runJ", "run6_out/raw-2", "e10_expected-t75.txt", 16384),
    "v8k_step17172": ("b-ecz4", "build_card", "run1_out/raw-1", "expected-t75.txt", 8192),
}


def need(condition, why):
    if not condition:
        raise ValueError(why)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records(data, prefix):
    return [line[len(prefix):] for line in data.splitlines() if line.startswith(prefix)]


def fields(record):
    pairs = [x.split("=", 1) for x in record.split(",")]
    out = dict(pairs)
    need(len(out) == len(pairs), "duplicated record fields")
    return out


def one(data, prefix):
    matches = records(data, prefix)
    need(len(matches) == 1, f"expected one {prefix} record")
    return matches[0]


def audit_tokens(telemetry, expected, runner_rows, vocab):
    rows = [fields(x) for x in records(telemetry, "T64BENCH,G3_SUSTAINED_TOKEN,")]
    oracle = [line.split() for line in expected.splitlines()]
    need(len(rows) == len(oracle) == 128 and rows == runner_rows, "incomplete/disagreeing token logs")
    total = 0
    for i, (guest, host) in enumerate(zip(rows, oracle)):
        row = [guest["index"], guest["input"], guest["id"], guest["crc"]]
        need(row == host[:4] and int(row[0]) == i, f"token {i}: oracle mismatch")
        need(all(0 <= int(t) < vocab for t in row[1:3])
             and re.fullmatch(r"[0-9a-f]{8}", row[3]), f"token {i}: invalid IDs/CRC")
        ticks = int(guest["total_ticks"])
        need(int(guest["ticks_per_sec"]) == CLOCK and 0 < ticks < 2**32, "invalid CP0 token interval")
        total += ticks
    return total


def audit_memory(telemetry, usb, result):
    done_tag = "T64BENCH,G3_SUSTAINED_DONE,"
    done = one(telemetry, done_tag)
    guard_tag = "T64BENCH,G3_MEMORY_GUARD,"
    guard = one(telemetry, guard_tag)
    need(result["done"] == done_tag + done and result["runtime_guard"] == guard_tag + guard,
         "runner/telemetry terminal disagreement")
    d, g = fields(done), fields(guard)
    need(g == {"checks": "255", "heap": "ok", "stack": "ok"}
         and [d[k] for k in ("tokens", "prompt", "kv_positions")] == ["128", "128", "255"],
         "guarded context coverage not established")
    end = fields(one(telemetry, "T64BENCH,X5_FINAL,"))
    hi, heap = (int(end[k]) for k in ("rdram_highwater_bytes", "heap_peak_used_bytes"))
    arena = int(end["heap_total_bytes"])
    need(end["guards"] == "1" and int(end["samples"]) >= 255
         and int(d["rdram_highwater_bytes"]) == hi and int(d["heap_peak_used_bytes"]) == heap,
         "terminal memory and guard mismatch")
    need(0 < heap <= arena < MEMORY and hi == MEMORY - arena + heap and hi <= STRICT,
         "sampled RDRAM accounting/strict limit failed")
    paint = {k: int(v) for k, v in fields(one(usb, "T64SAMPLE,STACK,")).items()}
    bottom = STACK_RESERVE - STACK_CANARY_BYTES
    # Paint ends 2 KiB below SP, rounded down to 64 bytes.
    gap = bottom - paint["painted_bytes"] - paint["initial_bytes"]
    need(paint["paint_hit"] == 1 and 2048 <= gap < 2112
         and paint["initial_bytes"] + gap <= paint["observed_bytes"] < bottom,
         "no usable stack-paint observation or potential bottom-edge hit")
    # Stack reservation is already charged in non-arena bytes. Paint is not additive.
    return dict(rdram_highwater_bytes=hi, strict_margin_bytes=STRICT-hi, heap_peak_bytes=heap,
                heap_arena_bytes=arena, outside_arena_bytes=MEMORY-arena,
                heap_samples=int(end["samples"]), guard_checks=int(g["checks"]), stack_paint=paint)


def audit_capture(build, capture, expected, vocab, nm):
    path = lambda file: capture / file
    inputs, result = [json.loads(path(f).read_text()) for f in ("inputs.json", "result.json")]
    manifest_path = build / "manifest.json"
    m = json.loads(manifest_path.read_text())
    need(result["passed"] is True and result["physical"] is True
         and result["mismatches"] == result["errors"] == [], "physical runner did not pass")
    elf = build / "x5v6_g5l2.elf"
    rom = build / "x5v6_g5l2.z64"
    obj = build / "build/obj"
    rom_bytes = rom.read_bytes()
    sha = {"rom": hashlib.sha256(rom_bytes).hexdigest(), "elf": digest(elf), "oracle": digest(expected)}
    need(all(sha[k] == inputs[k + "_sha256"] == m[k + "_sha256"] for k in ("rom", "elf"))
         and sha["oracle"] == inputs["expected_sha256"]
         and sha["elf"] == digest(obj / "e2e_decoder_v1.elf"), "unbound build/runner/oracle")
    runtime = m["g3_runtime"]
    flags = m["build_flags"]
    need("-DE_D_CFG=640" in flags and m["moe_e"] == 10 and runtime["expert_slots"] == 2
         and m["context_tokens"] == 256 and runtime["stack_paint"] and runtime["runtime_guard"]
         and m["rdram_strict_bytes"] == STRICT, "capture does not match D640 guarded geometry")
    vocab_flags = [f.split("=", 1)[1] for f in flags if f.startswith("-DX5V6_VOCAB=")]
    if not vocab_flags:
        header = (build / "source/benchmarks/n64/e2e_decoder_v1/e2e_core.h").read_text()
        vocab_flags = re.findall(r"^#define X5V6_VOCAB (\d+)\s*$", header, re.M)
    need(vocab_flags == [str(vocab)], "compiled vocabulary disagrees")
    export = runtime["trained_export"]
    sections = {s["section"]: s for s in export["sections"]}
    head = obj / "fsroot/z3_head.bin"
    host_head = obj / "z3_head_host.bin"
    packed_head = head.read_bytes()
    head_sha = hashlib.sha256(packed_head).hexdigest()
    need(len(packed_head) == host_head.stat().st_size == sections[head.name]["bytes"]
         and digest(host_head) == sections[head.name]["sha256"]
         and head_sha == m["source_hashes"]["g3_asset:z3_head.bin"]
         and rom_bytes.count(packed_head) == 1, "unbound staged head")
    bank = path("bank-verify.log").read_text()
    extent_rows = [fields(line) for line in records(bank, "T64BENCH,G3_SD_EXTENT,")]
    need([(int(x["index"]), int(x["lba"]), int(x["sectors"])) for x in extent_rows]
         == [(i, *ext) for i, ext in enumerate(inputs["extents"])]
         and one(bank, "T64BENCH,G3_SD_FILE_SHA256,") == inputs["bank_sha256"]
         == sections["sol11_bank.bin"]["sha256"]
         and inputs["bank_bytes"] == sections["sol11_bank.bin"]["bytes"]
         and fields(one(bank, "T64BENCH,G3_SD_FILE_CHAIN,"))["valid"] == "1",
         "in-session bank verification disagrees with inputs/build")
    symbols = subprocess.check_output([nm, "-n", str(elf)], text=True)
    ends = re.findall(r"^([0-9a-fA-F]+) \w __bss_end$", symbols, re.M)
    need(len(ends) == 1, "missing/ambiguous ELF BSS end")
    end = int(ends[0], 16)
    need(0x80000000 < end < 0x80800000 and re.search(
         rf"^\s*0x0*{end:x}\s+__bss_end\s*=", (obj / "e2e_decoder_v1.map").read_text(), re.M),
         "link map/ELF BSS ends disagree")
    t = path("telemetry.txt").read_text()
    u = path("guest_usb.log").read_text()
    ticks = audit_tokens(t, expected.read_text(), result["tokens"], vocab)
    return dict(vocab=vocab, context=256, model_sha256=inputs["model_sha256"],
                checkpoint_sha256=export["checkpoint_sha256"],
                sha256={**sha, "manifest": digest(manifest_path), "telemetry": digest(path("telemetry.txt")),
                        "guest_usb": digest(path("guest_usb.log")), "bank_verify": digest(path("bank-verify.log")),
                        "bank": inputs["bank_sha256"], "runner_inputs": digest(path("inputs.json")),
                        "runner_result": digest(path("result.json")), "packed_head": head_sha},
                elf_bss_end=f"0x{end:08x}", link_prefix_bytes=end-0x80000000, head_bytes=head.stat().st_size,
                token_ids_and_crc_matched=128, cp0_hz=CLOCK, decode_ticks=ticks,
                decode_ms_per_token=round(ticks * 1000 / CLOCK / 128, 6),
                **audit_memory(t, u, result))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private_working", type=Path)
    p.add_argument("--nm", default="mips64-elf-nm")
    args = p.parse_args()
    output = {}
    for name, (base, build, run, expected, vocab) in CAPTURES.items():
        base = args.private_working / base
        output[name] = audit_capture(base / build / "g5l2", base / run, base / expected, vocab, args.nm)
    print(json.dumps({"strict_limit_bytes": STRICT, "captures": output}, indent=2))


if __name__ == "__main__":
    main()
