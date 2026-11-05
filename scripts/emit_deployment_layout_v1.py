#!/usr/bin/env python3
"""Emit the deployment-layout-v1 contract, not a deployment-fit certificate.

Input is {model: {...geometry...}, deployment: {...explicit allocations...}}.
Use --example-config FILE for the SCO-303 synthetic placeholder inventory, then
--config FILE --context 128 --output layout.json. --synthetic-build DIR also
builds a libdragon ROM containing deterministic placeholder bytes (no weights,
tokenizer, inference, DMA execution, or hardware access on the host).

Offsets are byte offsets from physical RDRAM / the start of the .z64 image.
ROM segments may split an asset at the reserved USB window; asset_offset_bytes
preserves its logical order. Every DMA plan is serial: complete and invalidate
before CPU consumption or destination reuse. No buffer overlay is inferred.
JSON Schema checks structure; validate_layout checks arithmetic and references.
"""

import argparse
import copy
import hashlib
import json
import re
import subprocess
from pathlib import Path


VERSION = "deployment-layout-v1"
RDRAM_BYTES = 8_388_608
RDRAM_LIMIT = 7_597_480
ROM_LIMIT = 66_977_792
ROM_BASE = 0x10000000
USB_START, USB_END = 0x03800000, 0x03900000
ALIGNMENT = 64  # Conservative contract alignment, not a hardware minimum.
PHASES = ["fetch", "compute", "engram", "head", "commit", "abort"]
RESIDUALS = [
    "178 train / 4 validation legacy locked-evaluation hits unresolved",
    "297 train / 2 selection lexical candidates excluded without independent disposition",
    "semantic, near-duplicate, source-family and SFT all-turn scans incomplete",
    "never train on or score lockbox",
]
LIMITATIONS = [
    "Synthetic placeholders; actual decoder, trained assets and full state inventory absent",
    "Stack/heap/runtime high-water and journal metadata sufficiency unmeasured",
    "No physical run, DMA completion trace, inference, throughput or quality evidence",
    "Synthetic reservations do not reconcile or supersede the SCO-303 A2-anchored warning",
]


def align(value, alignment=ALIGNMENT):
    return (value + alignment - 1) // alignment * alignment


def integer(value, name, minimum=1, maximum=ROM_LIMIT):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", value):
        raise ValueError(f"invalid identifier: {value!r}")
    return value


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def example_config():
    """Explicit, conditional SCO-303 sizes; no implied exporter/ABI completeness."""
    sizes = {
        "resident_weights": (163840, 1), "stack": (131072, 1),
        "heap": (131072, 1), "framebuffer": (153600, 1),
        "tokenizer_work": (16384, 1), "activations": (125952, 1),
        "core_stream": (2625408, 2), "expert_bank": (495360, 1),
        "engram_work": (189440, 1), "pi_input": (512, 1),
        "head_stream": (65536, 1), "sd_stage": (65536, 1),
        "journal_metadata": (8192, 1), "other_state": (65536, 1),
    }
    return {
        "model": {
            "model_id": "sco303_synthetic", "d_model": 512, "vocab_size": 16384,
            "head_rank": 128, "n_groups": 5, "n_physical_layers": 2,
            "loops": 2, "kv_share_loops": True, "n_kv_heads": 2,
            "head_dim": 64, "max_seq_len": 512,
        },
        "deployment": {
            "context_length": 128, "max_staged_steps": 8,
            "kv_code_bytes": 1, "kv_scale_bytes": 4, "kv_scale_group_elements": 64,
            "runtime_reserved_bytes": 524288, "rom_prefix_bytes": 1048576,
            "save_reserved_bytes": 131072, "dma_chunk_bytes": 65536,
            "regions": [
                {"id": name, "size_bytes": size, "buffer_count": count,
                 "basis": "SCO-303 explicit placeholder; sufficiency unproven"}
                for name, (size, count) in sizes.items()
            ],
            "assets": [
                {"id": name, "size_bytes": size, "destination_region": dest}
                for name, size, dest in (
                    ("embedding", 4456448, "pi_input"),
                    ("head", 1089792, "head_stream"),
                    ("opaque_weights", 58700032, "core_stream"),
                    # Upper end of the recorded BE decode-table range. ROM only.
                    ("decode_table", 169634, "pi_input"),
                )
            ],
        },
    }


def kv_geometry(model, deployment, context):
    groups = integer(model["n_groups"], "n_groups", maximum=1024)
    physical = integer(model["n_physical_layers"], "n_physical_layers", maximum=1024)
    loops = integer(model["loops"], "loops", maximum=1024)
    if type(model["kv_share_loops"]) is not bool:
        raise ValueError("kv_share_loops must be a boolean")
    loop_counts = model.get("loops_per_group", [loops] * groups)
    if not isinstance(loop_counts, list) or len(loop_counts) != groups:
        raise ValueError("loops_per_group must have one positive count per group")
    for count in loop_counts:
        integer(count, "loops_per_group count", maximum=1024)
    layers = physical * (groups if model["kv_share_loops"] else sum(loop_counts))
    heads = integer(model["n_kv_heads"], "n_kv_heads", maximum=1024)
    dim = integer(model["head_dim"], "head_dim", maximum=65536)
    code = integer(deployment["kv_code_bytes"], "kv_code_bytes", maximum=4)
    scale = integer(deployment["kv_scale_bytes"], "kv_scale_bytes", minimum=0, maximum=8)
    group = integer(deployment["kv_scale_group_elements"], "kv_scale_group_elements", maximum=65536)
    steps = integer(deployment["max_staged_steps"], "max_staged_steps", minimum=0, maximum=context)
    row = heads * (dim * code + ((dim + group - 1) // group) * scale)
    return {
        "layers": layers, "rings": 2 * layers, "heads": heads,
        "head_dim": dim, "code_bytes": code, "scale_bytes": scale,
        "scale_group_elements": group, "bytes_per_ring_row": row,
        "bytes_per_position": 2 * layers * row, "context_length": context,
        "committed_bytes": 2 * layers * row * context,
        "max_staged_steps": steps, "staged_bytes": 2 * layers * row * steps,
        "undo_bytes": 2 * layers * row * steps, "undo_policy": "copied_payload",
    }


def emit_layout(config, context=None):
    config = copy.deepcopy(config)
    model, deployment = config["model"], config["deployment"]
    if not isinstance(model.get("model_id"), str) or not model["model_id"]:
        raise ValueError("model_id must be nonempty")
    maximum = integer(model["max_seq_len"], "max_seq_len", maximum=65536)
    context = integer(deployment["context_length"] if context is None else context,
                      "context_length", maximum=maximum)
    kv = kv_geometry(model, deployment, context)
    runtime = integer(deployment["runtime_reserved_bytes"], "runtime_reserved_bytes", maximum=RDRAM_LIMIT)
    prefix = integer(deployment["rom_prefix_bytes"], "rom_prefix_bytes", minimum=4096, maximum=USB_START)
    save = integer(deployment["save_reserved_bytes"], "save_reserved_bytes", minimum=0)
    chunk = integer(deployment["dma_chunk_bytes"], "dma_chunk_bytes", minimum=64)
    if runtime % ALIGNMENT or prefix % ALIGNMENT or chunk % ALIGNMENT:
        raise ValueError("runtime, ROM prefix and DMA chunk must be 64-byte aligned")

    regions = []
    cursor = 0

    def reserve(name, size, count, basis, role="placeholder"):
        nonlocal cursor
        identifier(name)
        integer(size, name + " size", maximum=RDRAM_LIMIT)
        integer(count, name + " buffer_count", maximum=16)
        if name in {r["id"] for r in regions}:
            raise ValueError("duplicate region: " + name)
        if not isinstance(basis, str) or not basis:
            raise ValueError("region basis must be nonempty")
        capacity = align(size, count * ALIGNMENT)
        regions.append({"id": name, "offset_bytes": align(cursor),
                        "size_bytes": size, "reserved_bytes": capacity,
                        "alignment_bytes": ALIGNMENT, "buffer_count": count,
                        "role": role, "basis": basis, "live_phases": list(PHASES)})
        cursor = regions[-1]["offset_bytes"] + capacity

    reserve("runtime", runtime, 1, "Synthetic ELF must link inside this reservation", "runtime")
    for region in deployment["regions"]:
        if region["id"] in {"runtime", "kv_committed", "journal_stage", "journal_undo"}:
            raise ValueError("reserved generated region id: " + region["id"])
        reserve(region["id"], region["size_bytes"], region["buffer_count"], region["basis"])
    reserve("kv_committed", kv["committed_bytes"], 1, "Derived KV codes and per-head group scales", "kv")
    if kv["staged_bytes"]:
        reserve("journal_stage", kv["staged_bytes"], 1, "Derived staged K/V payload only", "journal")
        reserve("journal_undo", kv["undo_bytes"], 1, "Derived copied undo K/V payload only", "journal")

    region_by_id = {r["id"]: r for r in regions}
    segments, plans, assets = [], [], []
    cursor_rom = prefix
    for asset in deployment["assets"]:
        name = identifier(asset["id"])
        size = integer(asset["size_bytes"], name + " asset size")
        if name in {a["id"] for a in assets}:
            raise ValueError("duplicate asset: " + name)
        dest = asset["destination_region"]
        if dest not in region_by_id or dest in {"runtime", "kv_committed", "journal_stage", "journal_undo"}:
            raise ValueError("invalid DMA destination: " + str(dest))
        region = region_by_id[dest]
        # Padding is part of the declared reservation and can safely receive DMA.
        stride = region["reserved_bytes"] // region["buffer_count"]
        transfer = min(chunk, stride)
        assets.append({"id": name, "size_bytes": size, "destination_region": dest})
        consumed = 0
        part = 0
        while consumed < size:
            cursor_rom = align(cursor_rom)
            if USB_START <= cursor_rom < USB_END:
                cursor_rom = USB_END
            limit = USB_START if cursor_rom < USB_START else ROM_LIMIT
            length = min(size - consumed, limit - cursor_rom)
            if length <= 0:
                raise ValueError("ROM capacity exceeded")
            stored = align(length, 8)
            segment_id = f"{name}_{part}"
            segments.append({"id": segment_id, "asset_id": name,
                             "asset_offset_bytes": consumed, "offset_bytes": cursor_rom,
                             "size_bytes": length, "stored_bytes": stored,
                             "alignment_bytes": ALIGNMENT})
            count = (stored + transfer - 1) // transfer
            plans.append({"segment_id": segment_id, "destination_region": dest,
                          "chunk_bytes": transfer, "chunk_count": count,
                          "last_chunk_bytes": stored - transfer * (count - 1),
                          "buffer_count": region["buffer_count"],
                          "buffer_stride_bytes": stride})
            cursor_rom += stored
            consumed += length
            part += 1
    if not assets:
        raise ValueError("at least one explicit ROM asset is required")
    image_bytes = align(cursor_rom)
    layout = {
        "schema_version": VERSION, "evidence_class": "HOST_SYNTHETIC",
        "data_status": "UNCLEAN", "deployment_fit": False,
        "limitations": list(LIMITATIONS), "unclean_residuals": list(RESIDUALS),
        "config_sha256": digest_json(config), "model": model,
        "context_length": context, "kv_cache": kv,
        "rdram": {"base_address": 0x80000000, "physical_bytes": RDRAM_BYTES,
                  "safety_limit_bytes": RDRAM_LIMIT, "extent_bytes": cursor,
                  "regions": regions},
        "rom": {"base_address": ROM_BASE, "prefix_bytes": prefix,
                "image_bytes": image_bytes, "save_reserved_bytes": save,
                "image_plus_save_limit_bytes": ROM_LIMIT,
                "excluded_windows": [{"id": "usb", "offset_bytes": USB_START,
                                      "size_bytes": USB_END - USB_START}],
                "assets": assets, "segments": segments},
        "dma": {"engine": "PI", "alignment_bytes": 8,
                "max_chunk_bytes": chunk, "execution": "serial_complete_before_reuse",
                "cache_protocol": "writeback_invalidate_destination_before_read; wait_complete; invalidate_before_cpu_read",
                "address_rule": "source=rom.base_address+segment.offset_bytes+i*chunk_bytes; destination=rdram.base_address+region.offset_bytes+(i%buffer_count)*buffer_stride_bytes",
                "tail_rule": "last chunk includes zero padding; consume only segment.size_bytes",
                "plans": plans},
    }
    validate_layout(layout)
    return layout


def validate_layout(layout):
    """Validate cross-field invariants in addition to the JSON Schema shape."""
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    require(layout["schema_version"] == VERSION, "unsupported layout version")
    require(layout["deployment_fit"] is False, "synthetic layout cannot certify deployment fit")
    context = integer(layout["context_length"], "context_length", maximum=layout["model"]["max_seq_len"])
    k = layout["kv_cache"]
    require(k == kv_geometry(layout["model"], {
        "kv_code_bytes": k["code_bytes"], "kv_scale_bytes": k["scale_bytes"],
        "kv_scale_group_elements": k["scale_group_elements"],
        "max_staged_steps": k["max_staged_steps"],
    }, context), "KV geometry mismatch")

    ram, rom, dma = layout["rdram"], layout["rom"], layout["dma"]
    require(ram["base_address"] == 0x80000000 and ram["physical_bytes"] == RDRAM_BYTES
            and ram["safety_limit_bytes"] == RDRAM_LIMIT, "RDRAM limits changed")
    regions = {}
    end = 0
    for r in ram["regions"]:
        identifier(r["id"])
        require(r["id"] not in regions, "duplicate region")
        integer(r["size_bytes"], "region size")
        integer(r["buffer_count"], "buffer_count", maximum=16)
        require(r["alignment_bytes"] == ALIGNMENT and r["offset_bytes"] % ALIGNMENT == 0,
                "misaligned RDRAM region")
        require(r["reserved_bytes"] == align(r["size_bytes"], ALIGNMENT * r["buffer_count"]),
                "incorrect RDRAM reservation")
        require(r["offset_bytes"] >= end, "overlapping RDRAM regions")
        require(r["live_phases"] == PHASES, "incomplete region lifetime")
        end = r["offset_bytes"] + r["reserved_bytes"]
        regions[r["id"]] = r
    require("runtime" in regions and regions["runtime"]["offset_bytes"] == 0, "missing runtime prefix")
    require(end == ram["extent_bytes"] and end <= RDRAM_LIMIT, "RDRAM safety limit exceeded or wrong extent")
    for name, size in (("kv_committed", k["committed_bytes"]),
                       ("journal_stage", k["staged_bytes"]), ("journal_undo", k["undo_bytes"])):
        require((name in regions and regions[name]["size_bytes"] == size) if size else name not in regions,
                "incorrect allocation: " + name)
    require(rom["base_address"] == ROM_BASE and rom["image_plus_save_limit_bytes"] == ROM_LIMIT,
            "ROM limits changed")
    require(rom["excluded_windows"] == [{"id": "usb", "offset_bytes": USB_START,
                                         "size_bytes": USB_END - USB_START}], "USB exclusion changed")
    require(4096 <= rom["prefix_bytes"] <= USB_START and rom["prefix_bytes"] % ALIGNMENT == 0,
            "invalid ROM prefix")
    require(rom["image_bytes"] + integer(rom["save_reserved_bytes"], "save reservation", minimum=0)
            <= ROM_LIMIT, "ROM image plus save exceeds capacity")
    require(dma["engine"] == "PI" and dma["alignment_bytes"] == 8
            and dma["execution"] == "serial_complete_before_reuse", "DMA protocol mismatch")
    integer(dma["max_chunk_bytes"], "max_chunk_bytes", minimum=64)
    require(dma["max_chunk_bytes"] % ALIGNMENT == 0, "misaligned DMA chunk size")
    assets = {}
    for a in rom["assets"]:
        identifier(a["id"])
        require(a["id"] not in assets, "duplicate ROM asset")
        integer(a["size_bytes"], "asset size")
        require(a["destination_region"] in regions and
                a["destination_region"] not in {"runtime", "kv_committed", "journal_stage", "journal_undo"},
                "invalid asset destination")
        assets[a["id"]] = a
    require(bool(assets), "missing assets")
    positions = {name: 0 for name in assets}
    require(len(dma["plans"]) == len(rom["segments"]), "missing DMA plan")
    end = rom["prefix_bytes"]
    segment_ids = set()
    for s, p in zip(rom["segments"], dma["plans"]):
        require(s["id"] not in segment_ids, "duplicate ROM segment")
        segment_ids.add(s["id"])
        require(s["asset_id"] in assets, "unknown segment asset")
        require(s["alignment_bytes"] == ALIGNMENT and s["offset_bytes"] % ALIGNMENT == 0,
                "misaligned ROM segment")
        integer(s["size_bytes"], "segment size")
        require(s["stored_bytes"] == align(s["size_bytes"], 8), "incorrect ROM padding")
        require(s["offset_bytes"] >= end, "overlapping ROM segments or prefix")
        end = s["offset_bytes"] + s["stored_bytes"]
        require(end <= USB_START or s["offset_bytes"] >= USB_END, "ROM segment overlaps USB window")
        require(s["asset_offset_bytes"] == positions[s["asset_id"]], "noncontiguous logical asset")
        positions[s["asset_id"]] += s["size_bytes"]
        a = assets[s["asset_id"]]
        r = regions[a["destination_region"]]
        stride = r["reserved_bytes"] // r["buffer_count"]
        chunk = min(dma["max_chunk_bytes"], stride)
        count = (s["stored_bytes"] + chunk - 1) // chunk
        require(p == {"segment_id": s["id"], "destination_region": r["id"],
                      "chunk_bytes": chunk, "chunk_count": count,
                      "last_chunk_bytes": s["stored_bytes"] - chunk * (count - 1),
                      "buffer_count": r["buffer_count"], "buffer_stride_bytes": stride},
                "DMA chunk plan mismatch")
    require(all(positions[n] == a["size_bytes"] for n, a in assets.items()), "incomplete asset backing")
    require(align(end) == rom["image_bytes"], "incorrect ROM image extent")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_command(argv, cwd, log):
    result = subprocess.run([str(a) for a in argv], cwd=cwd, capture_output=True, text=True,
                            timeout=120, check=False)
    with Path(log).open("a", encoding="utf-8") as out:
        out.write(json.dumps([str(a) for a in argv]) + "\nSTDOUT\n" + result.stdout
                  + "\nSTDERR\n" + result.stderr + f"\nEXIT {result.returncode}\n")
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}); see {log}")
    return result.stdout


def synthetic_block(asset_id, offset, length):
    """Repeating byte pattern independent of chunking and asset fragmentation."""
    seed = hashlib.sha256(asset_id.encode("ascii")).digest()
    pattern = (seed * ((length + len(seed) * 2 - 1) // len(seed)))
    start = offset % len(seed)
    return pattern[start:start + length]


def build_synthetic(layout, directory, toolchain, repo_root=None):
    """Build only. All generated sources, maps and ROM bytes stay in directory."""
    validate_layout(layout)
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    # Refuse accidental reuse of evidence; callers choose a fresh build directory.
    if (directory / "synthetic.z64").exists():
        raise ValueError("synthetic build already exists; select a fresh evidence directory")
    toolchain = Path(toolchain).expanduser().resolve()
    repo_root = Path(repo_root or Path(__file__).resolve().parents[1])
    for path in (toolchain, repo_root, directory):
        if not re.fullmatch(r"[A-Za-z0-9_./-]+", str(path)):
            raise ValueError("make build paths must contain only letters, digits, _, ., / and -")
    toolbin = toolchain / "bin"
    log = directory / "commands.log"
    write_json(directory / "layout.json", layout)
    (directory / "layout.h").write_text(
        "#include <stdint.h>\n" +
        f"#define T64_CONTEXT {layout['context_length']}\n" +
        f"#define T64_KV_BYTES {layout['kv_cache']['committed_bytes']}u\n" +
        "\n".join(f"#define T64_{r['id'].upper()}_OFFSET {r['offset_bytes']}u\n"
                    f"#define T64_{r['id'].upper()}_BYTES {r['reserved_bytes']}u"
                    for r in layout["rdram"]["regions"]) + "\n", encoding="utf-8")
    (directory / "main.c").write_text('''#include <libdragon.h>
#include "layout.h"
#include "crash_recovery.h"
int main(void) {
    t64_crash_recovery_install();
    /* Host-built placeholder ROM. No decoder or DMA test is implemented. */
    *(volatile uint32_t *)0xA4400000u = 0;
    for (;;) { __asm__ volatile ("nop"); }
}
''', encoding="utf-8")
    assembly = [".set noreorder"]
    linker_regions = []
    for r in layout["rdram"]["regions"][1:]:
        name = r["id"]
        assembly += [f'.section .t64_mem_{name},"aw",@nobits', ".balign 64",
                     f".space {r['reserved_bytes']}"]
        address = layout["rdram"]["base_address"] + r["offset_bytes"]
        linker_regions += [f".t64_{name} 0x{address:08x} (NOLOAD) : {{ KEEP(*(.t64_mem_{name})) }} :main"]
    # Runtime sections precede the fixed reservations; the linker proves disjointness.
    script = (toolchain / "mips64-elf/lib/n64.ld").read_text(encoding="utf-8")
    marker = "    /* Deprecated */"
    if script.count(marker) != 1:
        raise ValueError("unrecognized libdragon linker script")
    bound = layout["rdram"]["base_address"] + layout["rdram"]["regions"][0]["reserved_bytes"]
    insertion = (f'    ASSERT(. <= 0x{bound:08x}, "synthetic runtime exceeds reservation")\n'
                 + "\n".join(linker_regions) + "\n    __bss_end = .;\n")
    (directory / "layout.ld").write_text(script.replace(marker, insertion + marker), encoding="utf-8")
    (directory / "reservations.S").write_text("\n".join(assembly) + "\n", encoding="utf-8")
    stack = next((r for r in layout["rdram"]["regions"] if r["id"] == "stack"), None)
    if not stack or stack["size_bytes"] < 65536:
        raise ValueError("synthetic ROM requires an explicit stack reservation of at least 64 KiB")
    stack_top = layout["rdram"]["base_address"] + stack["offset_bytes"] + stack["reserved_bytes"] - 16
    (directory / "entry.S").write_text(f'''.set noreorder
.section .boot,"ax",@progbits
.globl t64_layout_entry
t64_layout_entry:
    lui $sp, %hi(0x{stack_top:08x})
    addiu $sp, $sp, %lo(0x{stack_top:08x})
    j _start
    nop
''', encoding="utf-8")
    makefile = f'''N64_INST := {toolchain}
export N64_INST
BUILD_DIR := obj
SOURCE_DIR := .
include $(N64_INST)/include/n64.mk
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 layout ctx{layout['context_length']}"
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math
CFLAGS += -I. -I{repo_root}/benchmarks/n64
N64_LDFLAGS := $(filter-out -Tn64.ld,$(N64_LDFLAGS)) -Tlayout.ld -e,t64_layout_entry --wrap=debug_assert_func_f
OBJS := obj/main.o obj/entry.o obj/reservations.o obj/crash_recovery.o obj/sc64aux.o
.PHONY: all
all: synthetic_base.z64
obj/synthetic_base.elf: $(OBJS)
obj/crash_recovery.o: {repo_root}/benchmarks/n64/crash_recovery.c
\t@mkdir -p obj
\t$(CC) $(CFLAGS) -c $< -o $@
obj/sc64aux.o: {repo_root}/benchmarks/n64/sc64aux.c
\t@mkdir -p obj
\t$(CC) $(CFLAGS) -c $< -o $@
-include $(wildcard obj/*.d)
'''
    (directory / "Makefile").write_text(makefile, encoding="utf-8")
    run_command(["make", "V=1", "-j2"], directory, log)
    base = directory / "synthetic_base.z64"
    if base.stat().st_size > layout["rom"]["prefix_bytes"]:
        raise ValueError("built runtime image exceeds ROM prefix")
    elf = directory / "obj/synthetic_base.elf"
    section_text = run_command([toolbin / "mips64-elf-readelf", "-SW", elf], directory, log)
    (directory / "sections.txt").write_text(section_text, encoding="utf-8")
    (directory / "elf_header.txt").write_text(
        run_command([toolbin / "mips64-elf-readelf", "-h", "-A", elf], directory, log), encoding="utf-8")
    (directory / "disassembly.txt").write_text(
        run_command([toolbin / "mips64-elf-objdump", "-d", elf], directory, log), encoding="utf-8")
    sections = {}
    for line in section_text.splitlines():
        match = re.match(r"\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+\S+\s+(\S+)", line)
        if match and "A" in match[6] and int(match[5], 16):
            sections[match[1]] = {"type": match[2], "address": int(match[3], 16),
                                  "elf_file_offset": int(match[4], 16), "size_bytes": int(match[5], 16)}
    for r in layout["rdram"]["regions"][1:]:
        s = sections.get(".t64_" + r["id"])
        if not s or s["address"] != 0x80000000 + r["offset_bytes"] or s["size_bytes"] != r["reserved_bytes"]:
            raise ValueError("linked reservation mismatch: " + r["id"])
    for name, s in sections.items():
        if not name.startswith(".t64_") and not (0x80000000 <= s["address"] and s["address"] + s["size_bytes"] <= bound):
            raise ValueError("runtime section outside reservation: " + name)
    rom = directory / "synthetic.z64"
    with rom.open("wb") as image:
        image.write(base.read_bytes())
        # Explicitly materialize every gap and the USB exclusion as zero bytes.
        for s in layout["rom"]["segments"]:
            while image.tell() < s["offset_bytes"]:
                image.write(bytes(min(1048576, s["offset_bytes"] - image.tell())))
            done = 0
            while done < s["size_bytes"]:
                length = min(1048576, s["size_bytes"] - done)
                image.write(synthetic_block(s["asset_id"], s["asset_offset_bytes"] + done, length))
                done += length
            image.write(bytes(s["stored_bytes"] - s["size_bytes"]))
        image.write(bytes(layout["rom"]["image_bytes"] - image.tell()))
    # Inspect actual stored bytes, including every DMA chunk and all zero gaps.
    end = base.stat().st_size
    with rom.open("rb") as image:
        if image.read(4) != bytes.fromhex("80371240"):
            raise ValueError("invalid .z64 byte order/header")
        for s, p in zip(layout["rom"]["segments"], layout["dma"]["plans"]):
            image.seek(end)
            remaining = s["offset_bytes"] - end
            while remaining:
                block = image.read(min(1048576, remaining))
                if not block or any(block):
                    raise ValueError("nonzero ROM gap / USB exclusion")
                remaining -= len(block)
            image.seek(s["offset_bytes"])
            for i in range(p["chunk_count"]):
                offset = i * p["chunk_bytes"]
                length = p["last_chunk_bytes"] if i == p["chunk_count"] - 1 else p["chunk_bytes"]
                valid = min(length, max(0, s["size_bytes"] - offset))
                expected = synthetic_block(s["asset_id"], s["asset_offset_bytes"] + offset, valid) + bytes(length - valid)
                if image.read(length) != expected:
                    raise ValueError("synthetic ROM byte verification failed: " + s["id"])
            end = s["offset_bytes"] + s["stored_bytes"]
        if any(image.read()) or rom.stat().st_size != layout["rom"]["image_bytes"]:
            raise ValueError("incorrect ROM tail/size")
    return {
        "context_length": layout["context_length"], "evidence_class": "MEASURED_HOST_BUILD",
        "rom_path": str(rom), "rom_bytes": rom.stat().st_size,
        "base_rom_bytes": base.stat().st_size, "rom_plus_save_bytes": rom.stat().st_size + layout["rom"]["save_reserved_bytes"],
        "rdram_extent_bytes": layout["rdram"]["extent_bytes"], "kv_committed_bytes": layout["kv_cache"]["committed_bytes"],
        "rdram_regions": layout["rdram"]["regions"], "rom_segments": layout["rom"]["segments"],
        "elf_sections": sections, "layout_path": str(directory / "layout.json"),
        "linker_map_path": str(directory / "obj/synthetic_base.map"),
        "commands_log_path": str(log), "payload_and_zero_gaps_verified": True,
        "target": "Nintendo 64 VR4300, big-endian MIPS, o64 ABI; no GPU target",
        "deployment_fit": False, "data_status": "UNCLEAN", "limitations": list(LIMITATIONS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--example-config", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--context", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--synthetic-build", type=Path)
    parser.add_argument("--toolchain", type=Path, default=Path.home() / ".local/share/n64-toolchain")
    args = parser.parse_args()
    if args.example_config:
        write_json(args.example_config, example_config())
        return
    if not args.config or not args.output:
        parser.error("--config and --output are required unless writing --example-config")
    try:
        layout = emit_layout(json.loads(args.config.read_text(encoding="utf-8")), args.context)
        write_json(args.output, layout)
        if args.synthetic_build:
            receipt = build_synthetic(layout, args.synthetic_build, args.toolchain)
            write_json(args.synthetic_build / "build_receipt.json", receipt)
        print(json.dumps({"output": str(args.output), "context": layout["context_length"],
                          "rdram_bytes": layout["rdram"]["extent_bytes"], "rom_bytes": layout["rom"]["image_bytes"]}))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"deployment-layout-v1: {error}\n")


if __name__ == "__main__":
    main()
