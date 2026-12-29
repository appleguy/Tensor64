"""Test the real emission entry, the shared physical packer and live C binding."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from codesign.tick_e2e.window_pack import pack
from planned_resident_build import CART, WINDOWS


HERE = Path(__file__).resolve().parent


def emit(plan=None, assignments=None, *, input_json=None):
    command = [sys.executable, "-B", str(HERE / "planned_resident_build.py"), "emit"]
    if plan is not None:
        command.extend(("--plan", str(plan)))
    if assignments:
        command.extend(("--assignments", "/dev/stdin"))
        input_json = json.dumps(assignments)
    return subprocess.run(command, input=input_json, text=True, capture_output=True)


def require_failure(result, detail):
    assert result.returncode and not result.stdout and detail in result.stderr, result.stderr
    print(f"Rejected: {detail}")


def address_maps(plan):
    objects = []
    original = {}
    for slot in plan["placement"]:
        key = f'layer{slot["layer"]}.expert{slot["expert"]}'
        low, high = slot["guards"]
        original[key] = CART + low + 4
        objects.append(dict(id=key, size=high-low-4, alignment=2048,
                            guard_before=4, guard_after=4))
    windows = [dict(id=str(i), start=CART+lo, end=CART+hi)
               for i, (lo, hi) in enumerate(WINDOWS)]
    return original, pack(objects, windows, [])


def host_source(native, plan, route_path):
    prefill = defaultdict(list)
    for row in json.loads(route_path.read_text())["positions"]:
        if row["phase"] == 1:
            assert len(set(row["ids"])) == 4
            prefill[row["layer"]].append(row["ids"])

    cases = []
    for layer, tile in sorted(prefill.items()):
        by_expert = defaultdict(list)
        for pos, experts in enumerate(tile):
            for expert in experts:
                by_expert[expert].append(pos)
        bound = [slot["expert"] for slot in plan["placement"] if slot["layer"] == layer]
        predicted = sorted(by_expert, key=lambda expert: (-len(by_expert[expert]), expert))
        assert bound == predicted[:len(bound)]
        batches = []
        for expert, positions in sorted(by_expert.items(), reverse=True):
            consumers = ",".join(f"{{{p}}}" for p in positions)
            batches.append(f"{{{expert},{len(positions)},1,(const struct consumer[]){{{consumers}}}}}")
        cases.append(
            f"    check_layer({layer},{len(tile)},{len(batches)},"
            f"(const struct v8x_batch[]){{{','.join(batches)}}},"
            f"{sum(1 << e for e in bound)}u);\n"
        )
    assert len(cases) == 12

    runtime = native[native.index("/* Generated from the checked ordinary b18 placement. */"):
                     native.index("static inline int v8_image_c_begin(")]
    binding = native[native.index("static bool rx_plan("):
                     native.index("extern enum v8x_result __real_v8x_execute(")]
    return r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
enum { V8C_CART=0x12000200u, V8C_MAX=128, V8C_PACKED_FIRST=16136448u };
static unsigned owner;
static struct { unsigned phase; } rh;
struct v8_image_c { unsigned dummy; };
static unsigned v8c_peek(struct v8_image_c *c, unsigned a) { (void)c; return a; }
struct consumer { unsigned tile; };
struct v8x_batch { unsigned expert, count, down_id; const struct consumer *consumers; };
struct v8x_plan { unsigned layer, positions, count; const struct v8x_batch *batches; };
static unsigned tag(unsigned layer, unsigned role, unsigned expert, unsigned row)
{ return layer * 100000u + role * 10000u + expert * 100u + row / 64u; }
bool planned_resident_band(unsigned layer, unsigned role, unsigned expert,
                           unsigned row, uint32_t sector, unsigned sectors)
{ return sector == tag(layer, role, expert, row) && sectors > 0 && sectors <= V8C_MAX; }
""" + runtime + binding + r"""
static void check_layer(unsigned layer, unsigned positions, unsigned count,
                        const struct v8x_batch *batches, unsigned pins)
{
    const struct v8x_plan p = { layer, positions, count, batches };
    assert(rx_plan(&p) && rx_chosen[layer] == pins);
    /* Replay one full prefill layer. Invalid input does not publish progress. */
    for (unsigned i = 0; i < count; ++i) {
        unsigned expert = batches[i].expert;
        unsigned id = rx_slot[layer][expert];
        for (unsigned j = 0; j < RX_BANDS; ++j) {
            unsigned role = pr_order[j].role;
            owner = role == 7 ? 7 : 5;
            unsigned source, n = id ? pr_slots[id-1].band[j].sectors : 56;
            bool hit;
            unsigned lba = V8C_PACKED_FIRST + tag(layer, role, expert, pr_order[j].row);
            assert(rx_address(lba + 1, n, &source, &hit) < 0);
            if (id) assert(rx_address(lba, n + 1, &source, &hit) < 0);
            int mode = rx_address(lba, n, &source, &hit);
            assert(mode == (id ? 4 : 3) && !hit);
            assert(source == (id ? pr_slots[id-1].band[j].cart : PR_SCRATCH));
            if (id) assert(!(rx_ready & (1u << (id-1))));
            rx_publish(mode, hit, n * 512);
        }
        if (id) assert(rx_ready & (1u << (id-1)));
    }
}
int main(void)
{
    struct v8_image_c c = {0};
    assert(rx_guards(&c, false));
    rh.phase = 1;
""" + "".join(cases) + r"""
    assert(rx_ready == (1u << RX_SLOTS) - 1 && rx_count[1].fills == RX_SLOTS * RX_BANDS);
    assert(rx_next == rx_limit && rx_alloc == RX_SLOTS);
    rh.phase = 2;
    rx_layers = 0;
    /* Change the next live route. Two prefill pins are absent from this wave. */
    const struct consumer one[] = {{0}};
    const struct v8x_batch decode[] = {{0,1,1,one},{20,1,1,one},{21,1,1,one},{22,1,1,one}};
    const struct v8x_plan p = {0,1,4,decode};
    assert(rx_plan(&p) && rx_chosen[0] == ((1u << 0) | (1u << 3) | (1u << 7)));
    const unsigned lba = V8C_PACKED_FIRST + tag(0, 5, 0, 0);
    unsigned source;
    bool hit;
    owner = 5;
    assert(rx_address(lba, 56, &source, &hit) == 4 && hit);
    assert(source == pr_slots[0].band[0].cart);
    rx_ready &= ~1u;
    assert(rx_address(lba, 56, &source, &hit) < 0);
    assert(rx_guards(&c, true));
    ++rx_guard[0][1];
    assert(!rx_guards(&c, true));
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("routes", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    original, repacked = address_maps(plan)
    plain = emit(args.plan)
    packed = emit(args.plan, repacked)
    assert plain.returncode == packed.returncode == 0, (plain.stderr, packed.stderr)
    first = "layer0.expert0"
    assert original[first] != repacked[first]
    assert f"{{{original[first]:#010x}u,56u}}" in plain.stdout
    assert f"{{{repacked[first]:#010x}u,56u}}" in packed.stdout
    assert plain.stdout != packed.stdout
    assert "rx_base[" not in packed.stdout and "rx_map[" not in packed.stdout
    print(f"Compiled-input first gate band follows window_pack: {original[first]:#010x} -> {repacked[first]:#010x}")

    require_failure(emit(), "--plan")
    require_failure(emit(args.plan.with_name("absent-plan.json")), "No such file")
    require_failure(emit(args.plan, {first: original[first]}), "name every control slot")
    overlap = dict(original, **{"layer0.expert3": original[first]})
    require_failure(emit(args.plan, overlap), "overlapping placements")
    band = plan["placement"][0]["bands"][0]
    band["sd_sectors"] += 1
    require_failure(emit("/dev/stdin", input_json=json.dumps(plan)), "inconsistent sd_sectors")
    band["sd_sectors"] -= 1
    plan["packed_rdram"]["reuse_after"] = "pi_join"
    require_failure(emit("/dev/stdin", input_json=json.dumps(plan)), "prior_projection_last_use")
    plan["packed_rdram"]["reuse_after"] = "prior_projection_last_use"
    band["prefill_pi_after"] = []
    require_failure(emit("/dev/stdin", input_json=json.dumps(plan)), "inconsistent prefill_pi_after")

    with tempfile.TemporaryDirectory(prefix="planned-resident-", dir="/Volumes/sNVM/agent-work") as folder:
        binary = str(Path(folder) / "reader")
        command = [os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror",
                   "-x", "c", "-", "-o", binary]
        subprocess.run(command, input=host_source(plain.stdout, plan, args.routes),
                       text=True, check=True)
        subprocess.run([binary], check=True)
    print("Host C replay passed for all 12 b18 layers, 30 pins and 840 fills.")


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
