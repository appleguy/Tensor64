"""Compile guarded expert slots and verify a single admitted L10 replacement."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic

from codesign.event_sim.v8_layer_replay import admit, evaluate
from codesign.event_sim.v8_resident_wave import bind_expert_bands
from codesign.tick_e2e import horizon_residency as hz, joint_residency as jr, window_pack
from mixed_build import deployed_lookup
from planned_resident_build import (CART, PACKED_HASH, PACKED_LBA, PACKED_SECTORS,
                                    manifest_entries)

HERE = Path(__file__).resolve().parent
LAYER = 10
HALF, Q4 = 784384, 686080
QUOTA = (3, 3, 3, 3, 2, 2, 3, 2, 2, 3, 3, 3)
EXCLUSIONS = ((0x108007FC, 0x11B3BA04), (0x120001FC, 0x12010204),
              (0x122007FC, 0x12D94804))


def catalog():
    def sector_lba(first, count):
        if not 0 <= first < first + count <= PACKED_SECTORS:
            raise ValueError("packet lies outside the verified packed image")
        return PACKED_LBA + first
    bands = bind_expert_bands(manifest_entries(deployed_lookup()), image=PACKED_HASH,
                              sector_lba=sector_lba)
    sizes = {}
    for l in range(12):
        sizes[l], = {sum(r.band.sd_bytes for r in bands[l, e]) for e in range(24)}
    if set(sizes.values()) != {HALF, Q4}:
        raise ValueError("unexpected deployed expert shapes")
    return bands, sizes


def pack(control, sizes):
    windows = [{"id": f"w{i}", "start": CART + lo, "end": CART + hi}
               for i, (lo, hi) in enumerate(control["cart_windows"])]
    objects = [{"id": f"l{l}s{s}", "size": sizes[l], "alignment": 2048,
                "guard_before": 4, "guard_after": 4}
               for l, quota in enumerate(QUOTA) for s in range(quota)]
    assert Counter(o["size"] for o in objects) == {HALF: 18, Q4: 14}
    first = window_pack.pack(objects, windows, EXCLUSIONS)
    # A distinct legal assignment under a four-byte stress exclusion at the
    # lowest original lower guard. The additional exclusion is diagnostic.
    cut = min(first.values()) - 4
    alternate_exclusions = (*EXCLUSIONS, (cut, cut + 4))
    alternate = window_pack.pack(objects, windows, alternate_exclusions)
    window_pack.validate(objects, windows, EXCLUSIONS, first)
    window_pack.validate(objects, windows, alternate_exclusions, alternate)
    assert first != alternate
    return windows, objects, first, alternate, alternate_exclusions


def choose(fan, prior):
    output = [e if e < 24 and fan[e] else 24 for e in prior]
    for i, expert in enumerate(output):
        if expert == 24:
            best = next(iter(sorted((k for k, n in enumerate(fan) if n and k not in output),
                                    key=lambda k: (-fan[k], k))), prior[i])
            output[i] = best
    return output


def counts(rows):
    c = Counter(e for row in rows for e in row)
    return [c[i] for i in range(24)]


def slot_bands(bands, expert, address):
    cursor = address
    for record in bands[LAYER, expert]:
        b = record.band
        yield b, cursor
        cursor += b.sd_bytes


def plan_layer(physical, routes, control, bands, slot_map, seed, selected):
    base, prices, reqs, _, common, _, _, info = admit(physical, routes)
    lookup = {r.band.id: r.band for r in reqs}
    for e in {r.band.expert for r in reqs}:
        for r in bands[LAYER, e]:
            assert lookup[r.band.id] == r.band
    groups = tuple(tuple(r.band.id for r in bands[LAYER, e])
                   for e in sorted(set(seed) | set(selected)))
    carry = tuple(jr.Resident("cart", b, addr, f"prefill.s{s}.{b.id}",
                              f"prefill.s{s}.all28_ready", (addr, addr+b.sd_bytes))
                  for s, e in enumerate(seed) for b, addr in slot_bands(bands, e, slot_map[s]))
    pins = tuple(("cart", b.id, addr) for s, e in enumerate(selected)
                 for b, addr in slot_bands(bands, e, slot_map[s]))
    cfg = jr.Policy(mode="fixed", keep=tuple((sp, id) for sp, id, _ in pins),
                    fixed_addresses=pins, groups=groups)
    scratch = control["miss_scratch"]
    starts = (*((a, a+HALF) for a in slot_map),
              (CART+scratch["cart_offset"], CART+scratch["cart_offset"]+scratch["capacity"]))
    rd = control["packed_rdram"]
    # Band subleases are contiguous inside independently guarded slot owners.
    grants = {"cart": jr.Grant(tuple(starts), align=512, guard_before=0, guard_after=0),
              "rdram": jr.Grant(((rd["observed_base"], rd["observed_base"]+rd["capacity"]),),
                                align=64, guard_before=0, guard_after=0)}
    audit = []
    now = monotonic()
    plan = hz.plan_serial_decision(base, prices, reqs, grants, **{**common, "carry": carry},
                                   policy=cfg, budget=jr.Budget(max_candidates=1,
                                                                seconds_per_candidate=0.20),
                                   audit=audit)
    result = evaluate(plan, grants, carry, info)
    scratch_start, scratch_end = starts[-1]
    if any(not scratch_start <= r.address < r.address+r.size <= scratch_end
           for r in plan.reservations
           if r.space == "cart" and not (r.incoming or r.retained)):
        raise ValueError("transient cart fill escaped ordinary scratch")
    result.update(host_seconds=monotonic()-now, candidates=audit)
    return plan, result, grants, info


def slot_lifetimes(plan, bases, seed, selected):
    rows = []
    for i, (addr, before, after) in enumerate(zip(bases, seed, selected)):
        victim = [r for r in plan.reservations if r.incoming and
                  addr <= r.address < addr + HALF]
        retained = [r for r in plan.reservations if r.retained and
                    addr <= r.address < addr + HALF]
        assert len(victim) == len(retained) == 28
        bulk = next(g for g in plan.groups if set(g.reservations) == {r.id for r in retained})
        barrier = []
        if before != after:
            final = max(plan.witness[r.release].end for r in victim)
            first = min(plan.witness[r.acquire].start for r in retained)
            assert final < first
            # Runtime waits for an acknowledged release of the entire victim;
            # the full serial witness also exposes narrow alias edges.
            barrier = {"victim_released_by": final, "first_replacement_write": first,
                       "release_ids": [r.release for r in victim]}
        rows.append({"slot": i, "old": before, "new": after, "payload": addr,
                     "guard_words": [addr-4, addr+HALF], "guarded_range": [addr-4, addr+HALF+4],
                     "prior_ready": victim[0].prior_ready, "replacement": barrier,
                     "group_ready": bulk.ready, "group_ready_tick": plan.witness[bulk.ready].end,
                     "carried_leases": list(bulk.reservations)})
    return rows


def traffic_only(physical, seed, fixed):
    carry = seed
    out = []
    for phase in physical["phases"][2:]:
        rows = [b for b in phase["expert_demand_unordered"] if b["id"].startswith("v8.l10.")]
        if len(rows) != 112:
            raise ValueError("expected all 112 L10 bands")
        demanded = {int(r["id"].split(".")[2][1:]) for r in rows}
        def sd(c):
            return sum(r["padded"] for r in rows if int(r["id"].split(".")[2][1:]) not in c)
        # The observed expert set suffices for fanout at a single position,
        # and conveys no later rank or issue order.
        next_carry = choose(counts([demanded]), carry)
        static = sd(fixed)
        assert static == sum(r["padded"] for r in rows if not r["resident"])
        out.append({"phase": phase["phase"], "demanded": sorted(demanded),
                    "live_in": carry, "live_out": next_carry, "live_sd": sd(carry),
                    "static_sd": static, "pi": sum(r["padded"] for r in rows)})
        carry = next_carry
    return out


def render(assignments, sizes):
    lines = ["#include <stdint.h>",
             "/* Conditional byte addresses. The runtime must revalidate its grant. */",
             "static const uint8_t mr_quota[12] = {" + ",".join(map(str, QUOTA)) + "};",
             "static const uint32_t mr_slot_bytes[12] = {" +
             ",".join(str(sizes[l])+"u" for l in range(12)) + "};",
             "static const uint32_t mr_slot_payload[12][4] = {"]
    for l, n in enumerate(QUOTA):
        lines.append("    {" + ", ".join(f"0x{assignments[f'l{l}s{s}']:08x}u"
                                         for s in range(n)) + "},")
    lines.append("};")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("demand", type=Path)
    parser.add_argument("routes", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    ctl, phy, routes = (json.loads(p.read_text()) for p in (a.control, a.demand, a.routes))
    if ctl["packed_zhash"] != PACKED_HASH or not ctl["cart_offsets_are_relative"]:
        raise ValueError("wrong packed image or cart coordinate system")
    bands, sizes = catalog()
    windows, objects, first, alternate, alternate_exclusions = pack(ctl, sizes)
    prefill = [r["ids"] for r in routes["positions"] if r["phase"] == 1 and r["layer"] == LAYER]
    current, = [r["ids"] for r in routes["positions"] if r["phase"] == 2 and r["layer"] == LAYER]
    seed = choose(counts(prefill), [24] * QUOTA[LAYER])
    selected = choose(counts([current]), seed)
    ctl_slots = [r for r in ctl["placement"] if r["layer"] == LAYER]
    fixed = [s["expert"] for s in ctl_slots]
    assert seed == fixed == [6, 8, 13] and selected == [6, 7, 19]
    fixed_bases = [CART+s["bands"][0]["cart_offset"] for s in ctl_slots]
    fixed_objects = [o for o in objects if o["id"].startswith(f"l{LAYER}s")]
    window_pack.validate(fixed_objects, windows, EXCLUSIONS,
                         {o["id"]: addr for o, addr in zip(fixed_objects, fixed_bases)})
    bases = [first[f"l{LAYER}s{s}"] for s in range(QUOTA[LAYER])]
    alt_bases = [alternate[f"l{LAYER}s{s}"] for s in range(QUOTA[LAYER])]
    plans = {}
    for name, addrs, selected_ids in (("static", fixed_bases, fixed),
                                       ("multi", bases, selected),
                                       ("alternative", alt_bases, selected)):
        plan, stats, grants, info = plan_layer(phy, routes, ctl, bands, addrs, seed, selected_ids)
        plans[name] = {"stats": stats, "slots": slot_lifetimes(plan, addrs, seed, selected_ids),
                       "grants": {space: asdict(grant) for space, grant in grants.items()},
                       "source_bindings": info, **plan.to_dict()}
    assert all(p["traffic"] == plans["static"]["traffic"] for p in plans.values())
    table = {str(e): [{**asdict(b), "file_sector": b.file_offset//512, "slot_offset": off}
                      for b, off in slot_bands(bands, e, 0)] for e in range(24)}
    report = {"schema": "t64.tick.multi-slot.v1", "requires_live_grant": True,
              "packed_image": PACKED_HASH, "layer": LAYER, "quotas": list(QUOTA),
              "windows": windows, "exclusions": EXCLUSIONS, "objects": objects,
              "layout": first, "alternative": alternate,
              "alternative_exclusions": alternate_exclusions, "l10_manifest": table,
              "plans": plans, "l10_traffic_only": traffic_only(phy, seed, fixed),
              "prefill": {"observed_positions": len(prefill),
                          "l10_unique_experts": sum(n > 0 for n in counts(prefill)),
                          "retained_fill_bytes": len(seed)*HALF,
                          "observed_full_phase_sd_bytes": phy["phases"][1]["sd_bytes"],
                          "observed_full_phase_pi_bytes": phy["phases"][1]["pi_bytes"]}}
    a.out.mkdir(exist_ok=True)
    (a.out/"multi_layout.inc").write_text(render(first, sizes))
    (a.out/"multi_layout_alt.inc").write_text(render(alternate, sizes))
    (a.out/"multi_actions.json").write_text(json.dumps(report, separators=(",", ":"))+"\n")
    print(json.dumps({"seed": seed, "selected": selected, "l10_addresses": bases,
                      "alternate_l10": alt_bases,
                      "stats": {k: {f: v["stats"][f] for f in ("status", "makespan", "host_seconds")}
                                for k, v in plans.items()},
                      "traffic_only": report["l10_traffic_only"]}, indent=2))


if __name__ == "__main__":
    main()

# Author · packed-executor · Codex GPT-6.2 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
