"""Lower the ordinary b18 resident control into the existing TBRF guest build."""

import argparse
from functools import partial
import json
from pathlib import Path
import re
import subprocess
import sys

import build
from generate_v8_lookup import band_key
from resident_frequency_build import check_lookup, configure, edit, frequency

HERE = Path(__file__).resolve().parent
NAME = "tinybrain_planned_resident"
SCHEMA = "tick-v8-tbrf-resident-control-v1"
POLICY = "prefill_fanout_descending_expert_id_ascending"
PACKED_HASH = "bd8fae0b29570d3965a3b109dc3b1d9486c29f6ce03eecea3555b8edb510b32b"
CART = 0x10000000
PACKED_LBA, PACKED_SECTORS = 16136448, 480042
WINDOWS = ((0x100000, 0x800000), (0x1b40000, 0x2000000),
           (0x2020000, 0x2200000), (0x2e00000, 0x3800000))
SCRATCH, CAPACITY = 0x2000200, 65536
ORDER = [(role, row) for row in range(0, 512, 64) for role in ("gate", "up")]
ORDER += [("down", row) for row in range(0, 768, 64)]
ROLES = {"gate": 5, "up": 6, "down": 7}
FORMATS = {1: "q4", 2: "q6_half"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def interval(value, where):
    require(isinstance(value, list) and len(value) == 2 and
            all(type(x) is int for x in value) and value[0] < value[1],
            f"{where}: expected increasing integer endpoints")
    return value


def read_plan(path):
    def unique(pairs):
        fields = {}
        for key, value in pairs:
            require(key not in fields, f"{path}: duplicate JSON key {key!r}")
            fields[key] = value
        return fields

    with open(path) as file:
        return json.load(file, object_pairs_hook=unique)


def manifest_entries(header):
    entries = {}
    for record in re.findall(r"^\{(\d+)u,(\d+)u,(\d+)u,(\d+)u,(\d+)u,(\d+)u,(\d+)u\},?$",
                             header.split("static const struct v8_entry v8_entries[] = {", 1)[1]
                             .split("};", 1)[0], re.M):
        key, *geometry = map(int, record)
        require(key not in entries, f"deployed lookup: duplicate band {key:#x}")
        entries[key] = tuple(geometry)
    require(len(entries) == 308 + 384 + 12 * 24 * len(ORDER),
            "deployed lookup: missing or extra bands")
    return entries


def check_band(band, layer, expert, role, row, entries, previous):
    key = band_key(layer, ROLES[role], expert, row)
    sector, valid, padded, cols, rows, fmt = entries[key]
    band_id = f"v8.l{layer}.e{expert}.{role}.r{row}"
    fill = f"{band_id}.fill"
    selected = f"prefill.l{layer}.pins_selected"
    expected = {
        "id": band_id, "role": role, "row": row, "rows": rows,
        "input_width": cols, "format": FORMATS[fmt], "file_sector": sector,
        "file_offset": sector * 512, "lba": PACKED_LBA + sector,
        "sd_sectors": padded // 512, "pi_bytes": padded, "valid_bytes": valid,
        "fill_event": fill, "fill_after": [selected, previous] if previous else [selected],
        "prefill_pi_after": [fill], "decode_pi_after": [f"v8.l{layer}.e{expert}.ready"],
    }
    require(padded % 512 == 0 and 0 < valid <= padded <= CAPACITY and
            0 <= sector <= PACKED_SECTORS - padded // 512,
            f"{band_id}: deployed extent exceeds grant")
    for field, value in expected.items():
        require(type(band[field]) is type(value) and band[field] == value,
                f"{band_id}: inconsistent {field}; expected {value!r}, got {band[field]!r}")
    return fill, padded


def lower(plan, lookup, assignments=None):
    """Check the witnessed control and emit rank slots for live prompt binding.

    Optional assignments are the physical packer's ID-to-absolute-payload map.
    Move each complete guarded slot and its per-band destinations together.
    """
    require(plan["schema"] == SCHEMA and plan["case"] == "b18" and plan["policy"] == POLICY,
            f"expected {SCHEMA}, b18, policy {POLICY}")
    require(plan["packed_zhash"] == PACKED_HASH, "plan names the wrong packed image")
    require(plan["cart_offsets_are_relative"] is True and
            [interval(w, "cartridge window") for w in plan["cart_windows"]] == list(map(list, WINDOWS)),
            "plan cartridge windows disagree with the ordinary Image C grant")
    require(plan["source_guest_grant_applies_to_sibling"] is False,
            "the historical guest's linked grant cannot transfer to the sibling")
    ram = plan["packed_rdram"]
    require(ram["capacity"] == CAPACITY and ram["reuse_after"] == "prior_projection_last_use",
            "expected a single 64 KiB landing released after prior_projection_last_use")
    observed = ram["observed_base"]
    require(type(observed) is int and observed % 64 == 0 and
            0x80000000 <= observed <= 0x80800000 - CAPACITY,
            "historical RDRAM observation is outside aligned KSEG0 RDRAM")
    require(plan["miss_scratch"] == {"cart_offset": SCRATCH, "capacity": CAPACITY},
            "plan miss scratch disagrees with the ordinary Image C grant")

    entries = manifest_entries(lookup)
    slots = plan["placement"]
    require(isinstance(slots, list) and len(slots) == 30, "expected exactly 30 control slots")
    keys = []
    for slot in slots:
        layer, expert = slot["layer"], slot["expert"]
        require(type(layer) is int and 0 <= layer < 12 and
                type(expert) is int and 0 <= expert < 24, "invalid layer or expert in placement")
        keys.append(f"layer{layer}.expert{expert}")
    require(len(set(keys)) == len(keys), "duplicate expert in placement")
    if assignments is not None:
        require(isinstance(assignments, dict) and assignments.keys() == set(keys),
                "solver assignments must name every control slot exactly once")

    spans, moved_spans, rows, layer_ends = [], [], [], [0]
    for layer in range(12):
        local = [slot for slot in slots if slot["layer"] == layer]
        # The existing physical control keeps three HALF or two Q4 experts.
        down = entries[layer << 24 | ROLES["down"] << 20][5]
        require(len(local) == (3 if down == 2 else 2), f"layer {layer}: wrong control quota")
        for slot in local:
            require(type(slot["fanout"]) is int and 1 <= slot["fanout"] <= (1 if layer == 11 else 23),
                    f"layer {layer}: invalid prefill fanout")
        local.sort(key=lambda slot: (-slot["fanout"], slot["expert"]))
        for slot in local:
            expert = slot["expert"]
            where = f"layer{layer}.expert{expert}"
            start, stop = interval(slot["slot"], where)
            lo_guard, hi_guard = interval(slot["guards"], where)
            require(lo_guard >= start and hi_guard == stop and (lo_guard + 4) % 2048 == 0,
                    f"{where}: invalid slot guards or alignment")
            require(any(lo <= start <= lo_guard < hi_guard + 4 <= hi for lo, hi in WINDOWS),
                    f"{where}: slot outside cartridge grant")
            # The diagnostic slot begins before the low guard. The live lease
            # starts at that guard and ends after the high guard word.
            spans.append((lo_guard, hi_guard + 4, where))
            require(len(slot["bands"]) == len(ORDER), f"{where}: expected 28 ordered bands")
            ready_after, band_rows = [], []
            base = lo_guard + 4
            new_base = base
            if assignments is not None:
                address = assignments[where]
                require(type(address) is int and address % 2048 == 0,
                        f"{where}: solver payload address must be 2 KiB aligned")
                new_base = address - CART
            shift = new_base - base
            moved_lo, moved_hi = lo_guard + shift, hi_guard + shift
            require(any(lo <= moved_lo < moved_hi + 4 <= hi for lo, hi in WINDOWS),
                    f"{where}: solver slot outside cartridge grant")
            moved_spans.append((moved_lo, moved_hi + 4, where))
            used = []
            for band, (role, row) in zip(slot["bands"], ORDER, strict=True):
                fill, size = check_band(band, layer, expert, role, row, entries,
                                        ready_after[-1] if ready_after else None)
                addr = band["cart_offset"]
                require(type(addr) is int and addr % 512 == 0 and base <= addr <= hi_guard - size,
                        f"{band['id']}: band outside cart slot")
                used.append((addr, addr + size, band["id"]))
                band_rows.append(f"{{{CART + addr + shift:#010x}u,{size // 512}u}}")
                ready_after.append(fill)
            check_disjoint(used)
            require(slot["ready_event"] == f"v8.l{layer}.e{expert}.ready" and
                    slot["ready_after"] == ready_after and slot["release_event"] == "session.quiesced",
                    f"{where}: inconsistent ready or release dependency")
            rows.append(f"    {{{CART + moved_lo:#010x}u,{CART + moved_hi:#010x}u,\n"
                        "     {" + ",".join(band_rows) + "}},")
        layer_ends.append(len(rows))

    check_disjoint(spans)
    check_disjoint(moved_spans)
    order = ",".join(f"{{{ROLES[role]}u,{row}u}}" for role, row in ORDER)
    return (
        "/* Generated from the checked ordinary b18 placement. */\n"
        f"enum {{ RX_SLOTS={len(rows)}, RX_BANDS={len(ORDER)}, "
        f"PR_RAM_BYTES={ram['capacity']}u, PR_SCRATCH={CART + plan['miss_scratch']['cart_offset']:#010x}u }};\n"
        "static const struct { unsigned role, row; } pr_order[RX_BANDS] = {" + order + "};\n"
        "static const unsigned pr_layer_end[13] = {" + ",".join(map(str, layer_ends)) + "};\n"
        "static const struct { unsigned lo, hi; struct { unsigned cart, sectors; } band[RX_BANDS]; }\n"
        "pr_slots[RX_SLOTS] = {\n" + "\n".join(rows) + "\n};\n"
    )


def check_disjoint(spans):
    ordered = sorted(spans)
    for previous, current in zip(ordered, ordered[1:]):
        require(previous[1] <= current[0], f"overlapping placements: {previous[2]} and {current[2]}")


def variant(unit, data, *, generated):
    data = frequency(unit, data)
    if unit.name == "tinybrain.c":
        return data + """
/* Resolve the exact deployed extent only after the live batch identifies it. */
bool planned_resident_band(unsigned layer, unsigned role, unsigned expert, unsigned row,
                           uint32_t sector, unsigned sectors)
{
    struct v8_band b;
    return !v8_lookup(layer, (enum v8_role)role, expert, row, &b) &&
        !b.payload_in_sector && b.rows == 64 && b.valid_bytes &&
        b.valid_bytes <= b.padded_bytes && b.padded_bytes == sectors * 512u &&
        b.sector == sector;
}
"""
    if unit.name != "native.c":
        return data

    start = data.index("/* A slot is private from begin through handback.")
    end = data.index("static inline int v8_image_c_begin(", start)
    data = data[:start] + generated + (HERE / "planned_resident_runtime.inc").read_text() + data[end:]
    data = edit(data, "/* Each layer has exactly four candidates at its final live position.\n"
                " * Allocate two slots, three when the deployed down uses Q6. Rank within\n"
                " * the final four by observed fanout, breaking ties by smaller ID. */",
                "/* Bind the layer's generated rank slots from this prompt's live fanout. */")
    data = edit(data, "unsigned quota=rx_map[layer].down==53 ? 3 : 2;",
                "if (rx_alloc!=pr_layer_end[layer]) return false;\n"
                "        unsigned quota=pr_layer_end[layer+1]-pr_layer_end[layer];")
    data = edit(data, "p->count<4 || p->count>24", "!p->batches || p->count<4 || p->count>24")
    data = edit(data, "b->count>p->positions || !b->down_id",
                "b->count>p->positions || !b->consumers || !b->down_id")
    data = edit(data, "rx_limit=p->count*28;", "rx_limit=p->count*RX_BANDS;")
    data = edit(data, "if (!rx_plan(p)) return V8X_READ;",
                "if (!rx_plan(p)) { v8c_fail(&controller,174); return V8X_READ; }")
    data = edit(data, "if (rc==V8X_OK) {",
                "if (rc!=V8X_OK) v8c_fail(&controller,175);\n    if (rc==V8X_OK) {")
    data = edit(data, ".bytes=65536, .direct_ready", ".bytes=PR_RAM_BYTES, .direct_ready")
    data = edit(data, "if (!allowed(n) ||", "if (n>PR_RAM_BYTES || !allowed(n) ||")
    return (data.replace("TBRF,", "TBPR,").replace('"TBRF"', '"TBPR"')
            .replace('"tbrf28"', '"tbpr28"')
            .replace('"tinybrain_staged_resident_frequency"', f'"{NAME}"'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("emit", "build"))
    parser.add_argument("--plan", required=True, help="TBRF-CONTROL-PLACEMENT.json")
    parser.add_argument("--assignments", help="optional window_pack payload-address JSON object")
    parser.add_argument("--output", help="new Mac SDK build directory (build only)")
    args = parser.parse_args()
    if (args.action == "build") != bool(args.output):
        parser.error("--output is required for build and only valid with build")
    try:
        plan = read_plan(args.plan)
        assignments = read_plan(args.assignments) if args.assignments else None
        if args.assignments:
            require(isinstance(assignments, dict), "solver assignments must be a JSON object")
        configure("all")
        check_lookup()
        generated = lower(plan, build.EXTRA["v8_lookup_generated.h"], assignments)
        adapt = partial(variant, generated=generated)
        # Preflight the compiled translation units before allocating SDK outputs.
        units = [build.HERE / "native.c", build.CORE / "tinybrain.c"]
        sources = {unit: adapt(unit, build.source(unit)) for unit in units}
        if args.action == "emit":
            sys.stdout.write(sources[units[0]])
            return

        output = Path(args.output)
        require(output.is_absolute() and output.parent == Path("/Volumes/NVM/T64-build"),
                "--output must be a build directory directly under /Volumes/NVM/T64-build")
        build.MAC, build.NAME = str(output), NAME

        def preflighted(unit, data):
            return sources[unit] if unit in sources else adapt(unit, data)

        build.build(mixed=True, adapt=preflighted)
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{NAME}: {exc}\n")


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
