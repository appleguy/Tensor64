"""Run the emitted C on shared fixtures and a bounded deployed V8 wave pair."""

from dataclasses import replace
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from codesign.tick_e2e import horizon_residency, joint_residency as jr
from codesign.tick_e2e.test_joint_residency import GRANTS, ticks
from codesign.event_sim.v8_resident_wave import bind_expert_bands, solve_wave
from mixed_build import deployed_lookup
from planned_resident_build import PACKED_HASH, PACKED_LBA, PACKED_SECTORS, manifest_entries
from wave_resident_build import band_c, lower, lower_observed, serial_pi_order

HERE = Path(__file__).resolve().parent

# Historical TBPR link evidence, used only for this offline transport test.
TBPR_CART = 0x10100800
TBPR_RAM = 0x802e96c0


def deployed(routes, lookup):
    observations = iter(routes["routes"])
    first = next(observations)
    assert first["layer"] == 1 and len(set(first["ids"])) == 4

    def sector_lba(sector, count):
        if not 0 <= sector < sector + count <= PACKED_SECTORS:
            raise ValueError("band outside deployed FAT extent")
        return PACKED_LBA + sector

    catalog = bind_expert_bands(manifest_entries(lookup), image=PACKED_HASH, sector_lba=sector_lba)
    # All four first-position fanouts tie. Use the control's low-ID tie break
    # before reading the next observation, even if it will miss this slot.
    old_record = catalog[(1, min(first["ids"]))][0]
    old = old_record.band
    size = old.pi_bytes
    # Historical linked capacity, tested offline. A single guarded cart slot
    # forces address reuse when the second observed route selects a new band.
    grants = {
        "cart": jr.Grant(((TBPR_CART-4, TBPR_CART+size+4),), align=512),
        "rdram": jr.Grant(((TBPR_RAM, TBPR_RAM+65536),), align=64, guard_before=0, guard_after=0),
    }

    def price(operation, record, consumer):
        return ticks({"sd": 80, "pi": 12, "join": 1, "project": 5}[operation])

    start, _ = solve_wave((old_record,), {first["position"]: first["ids"]},
                          decision="v8_seed", layer=1, grants=grants, price=price,
                          planner=horizon_residency.plan_decision,
                          policy=jr.Policy(observed=((old.id,1),), max_resident_units=1))
    seed = lower_observed(start, grants, (), (old,), "v8_start")
    second = next(observations)
    assert second["layer"] == 1 and len(set(second["ids"])) == 4
    assert old.expert in second["ids"], "fixture requires a hit on the committed seed"
    new_record = catalog[(1, next(e for e in second["ids"] if e not in first["ids"]))][0]
    new = new_record.band
    observed = (old, new)
    # This fixture favors the highest current rank to exercise replacement.
    # The weights are test inputs, not measured fanout counts.
    policy = jr.Policy(observed=tuple((b.id, len(second["ids"]) - second["ids"].index(b.expert))
                                      for b in observed), max_resident_units=1)
    follow, _ = solve_wave((old_record,new_record), {second["position"]: second["ids"]},
                           decision="v8_next", layer=1, grants=grants, price=price,
                           carry=start.next_carry, policy=policy,
                           planner=horizon_residency.plan_decision)
    assert follow.transfers[0].mode == "cart_hit" and follow.transfers[1].mode == "fill"
    assert follow.evictions and start.next_carry[0].address == follow.next_carry[0].address
    assert follow.next_carry[0].band == new
    print(f"Deployed V8 {old.id} -> {new.id}, cart {TBPR_CART:#x}, "
          f"SD LBA {old.lba} -> {new.lba}, linked RDRAM {TBPR_RAM:#x}", flush=True)
    return (
        seed,
        lower_observed(follow, grants, start.next_carry, observed, "v8_follow"),
        grants,
        (old, new),
    )


HARNESS = r"""
#include <assert.h>
#include <stdio.h>
struct window { unsigned space; uint32_t lo,hi; };
struct mock {
    const struct window *windows;
    unsigned nwindows, sd, pi, joined, used, evicted;
    uint32_t source, landed, pending, last_cart;
    bool fail_join, deny_release, stale_route;
};

static bool admit(void *ctx, const struct wr_wave *wave)
{
    struct mock *m=ctx;
    return wave->ntransfers && !m->stale_route;
}

static bool grant(void *ctx, const struct wr_lease *l)
{
    struct mock *m=ctx;
    for (unsigned i=0; i<m->nwindows; ++i) {
        const struct window *w=m->windows+i;
        if (l->space==w->space && l->lo>=w->lo && l->hi<=w->hi) return true;
    }
    return false;
}
static bool guard(void *ctx, unsigned space, uint32_t address, uint32_t *value)
{
    struct mock *m=ctx;
    assert(m->pi==m->joined);
    *value=address^space;
    return true;
}
static bool release(void *ctx, const struct wr_lease *lease)
{
    struct mock *m=ctx;
    assert(m->pi==m->joined);
    if (lease->space==WR_CART && lease->prior) {
        assert(m->joined==2);
        if (m->deny_release) return false;
        ++m->evicted;
    }
    return true;
}
static bool event(void *ctx, const struct wr_event *ev, const struct wr_band *band,
                  uint32_t cart, uint32_t ram)
{
    struct mock *m=ctx;
    if (ev->op==WR_BASE) return true;
    if (ev->op==WR_SD) {
        assert(m->pi==m->joined);
        if (cart==m->last_cart) assert(m->evicted==1);
        m->last_cart=cart;
        m->source=band->lba;
        ++m->sd;
    }
    if (ev->op==WR_PI) {
        assert(m->source==band->lba && cart==m->last_cart+band->pi_offset);
        assert(m->pi==m->joined && ram);
        m->pending=ram;
        ++m->pi;
    }
    if (ev->op==WR_JOIN) {
        if (m->fail_join) return false;
        assert(m->pending==ram && m->joined+1==m->pi);
        m->landed=ram;
        ++m->joined;
    }
    if (ev->op==WR_CONSUME) {
        assert(m->joined==m->pi && m->landed==ram);
        ++m->used;
    }
    return true;
}
static const struct wr_io io={admit,grant,guard,release,event};

static void pair(const struct wr_wave *first, const struct wr_wave *second,
                 const struct wr_band *d0, const struct wr_band *d1,
                 const struct window *windows, unsigned n, bool replay, unsigned uses)
{
    struct wr_state carry[12], active[12];
    struct wr_session s={carry,active,0,12,false};
    struct mock m={.windows=windows,.nwindows=n};
    assert(!wave_resident_run(&s,first,d1+1,1,replay,&io,&m));
    assert(!m.sd && !s.failed);
    if (replay) assert(!wave_resident_run(&s,first,d0,1,false,&io,&m));
    m.stale_route=true;
    assert(!wave_resident_run(&s,first,d0,1,replay,&io,&m) && !m.sd);
    m.stale_route=false;
    assert(wave_resident_run(&s,first,d0,1,replay,&io,&m));
    assert(m.sd==1 && m.joined==1 && m.used==uses && s.carried==1);
    uint32_t address=s.carry[0].lease->address;
    assert(wave_resident_run(&s,second,d1,2,replay,&io,&m));
    assert(m.sd==2 && m.joined==3 && m.used==3*uses && m.evicted==1 && s.carried==1);
    assert(s.carry[0].lease->address==address &&
           wr_same_band(&s.carry[0].lease->band,d1+1));

    s=(struct wr_session){carry,active,0,12,false};
    m=(struct mock){.windows=windows,.nwindows=n,.fail_join=true};
    assert(!wave_resident_run(&s,first,d0,1,replay,&io,&m));
    assert(s.failed && m.sd==1 && m.pi==1 && !m.joined && !m.used);
    assert(!wave_resident_run(&s,first,d0,1,replay,&io,&m) && m.sd==1);

    s=(struct wr_session){carry,active,0,12,false};
    m=(struct mock){.windows=windows,.nwindows=n,.deny_release=true};
    assert(wave_resident_run(&s,first,d0,1,replay,&io,&m));
    assert(!wave_resident_run(&s,second,d1,2,replay,&io,&m));
    assert(s.failed && m.sd==1 && m.joined==2 && !m.evicted);
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("routes", type=Path)
    parser.add_argument("--lookup", type=Path, help="override with the pinned header for an offline test")
    args = parser.parse_args()
    common = args.fixtures / "evict_reuse.json"
    # Run the real JSON emission entry on the published solver receipt.
    source = subprocess.check_output([sys.executable, "-B", str(HERE / "wave_resident_build.py"),
                                      str(common), "--arm", "evict_reuse"], text=True)
    pair = json.loads(common.read_text())["arms"]["evict_reuse"]
    import copy
    bad = copy.deepcopy(pair[1])
    issue = bad["transfers"][1]["events"]["sd_issue"]
    old_release = bad["transfers"][0]["events"]["cart_release"]
    bad["prerequisites"][issue].remove(old_release)
    try:
        lower(bad, "bad")
    except ValueError as error:
        assert "missing prerequisite" in str(error)
    else:
        raise AssertionError("accepted missing release before reuse")

    # Also exercise the online hit/miss descriptor through the JSON entry.
    emitted = subprocess.check_output([sys.executable, "-B", str(HERE / "wave_resident_build.py"),
                    str(args.fixtures / "two_decisions.json"), "--arm", "online"], text=True)
    ops = [line.split(",")[1:] for line in emitted.splitlines() if ",WR_" in line]
    assert sum(op == "WR_PI" for op, *_ in ops) == 4
    for i, (op, *rest) in enumerate(ops):
        if op == "WR_PI":
            assert ops[i + 1] == ["WR_JOIN", *rest]
    try:
        serial_pi_order(["issue", "other", "join"],
                        {"issue": (), "other": ("issue",), "join": ("issue", "other")},
                        [{"mode": "fill", "events": {"pi_issue": "issue", "pi_join": "join"}}])
    except ValueError as error:
        assert "cannot be serialized" in str(error)
    else:
        raise AssertionError("accepted a required callback between PI issue and join")
    v8_start, v8_follow, grants, observed = deployed(json.loads(args.routes.read_text()),
                                                    args.lookup.read_text() if args.lookup else deployed_lookup())

    def windows(name, grants):
        rows = [f"{{{space},{lo}u,{hi}u}}" for space, key in enumerate(("cart", "rdram"))
                for lo, hi in grants[key].windows]
        return f"static const struct window {name}[] = {{" + ",".join(rows) + "};\n"

    fixture_grants = dict(GRANTS, cart=replace(GRANTS["cart"], windows=GRANTS["cart"].windows[:1]))
    fixture_demand = ",".join(band_c(t["band"]) for t in pair[1]["transfers"])
    v8_demand = ",".join(band_c(vars(b)) for b in observed)
    source += v8_start + v8_follow + HARNESS
    source += windows("synthetic", fixture_grants) + windows("v8", grants)
    source += f"""
static const struct wr_band fixture_demand[] = {{{fixture_demand}}};
static const struct wr_band v8_demand[] = {{{v8_demand}}};
int main(void)
{{
    pair(&wave_0,&wave_1,fixture_demand,fixture_demand,synthetic,2,true,2);
    pair(&v8_start,&v8_follow,v8_demand,v8_demand,v8,2,false,1);
    puts("Checked shared fixture and deployed V8 C: same-address eviction, joins, route mismatch and retained failure");
}}
"""
    with tempfile.TemporaryDirectory(prefix="wave-resident-", dir="/Volumes/sNVM/agent-work") as folder:
        exe = str(Path(folder) / "wave")
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", str(HERE),
                        "-x", "c", "-", "-o", exe], input=source, text=True, check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
