"""Price Image C issue work in a matched pinned b18 buffer schedule.

Keep the shared planner and its ordinary-issue reference unchanged. Replace
only the foreground issue field. A resident hit has no card submit, but
still pays for lookup, tags, cache, PI, checks and handback. Carve lookup
out separately on *every* callback, even when several share a command.
"""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import mean

from .. import v8_native_search as planner
from ..v8_native_width_overlap import Terms, batches
from ..v8_sd_profile import HZ, ORDERS
from .firmware_list_fee import prices
from .ledger import check


def lookup_counts(source, manifest, pins):
    """Compare the guest's actual sorted sector/width key on each dispatch."""
    keys = [(r["file_sector"], r["sectors"]) for r in manifest]
    check(keys == sorted(set(keys)), "guest map must be sorted and unique")
    bins = {name: Counter() for name in ("hit", "fill", "scratch")}
    for call in source.ordered():
        key = call.sector, call.sectors
        lo, hi, n, found = 0, len(keys), 0, False
        while lo < hi:
            mid = (lo+hi)//2
            n += 1
            if keys[mid] == key:
                found = True
                break
            if keys[mid] < key:
                lo = mid+1
            else:
                hi = mid
        check(found == (call.index in pins), "map mismatch")
        name = ("hit" if pins[call.index].resident else "fill") if found else "scratch"
        bins[name][n] += 1
    return {k: dict(histogram=v, callbacks=v.total(), probes=sum(n*c for n, c in v.items()))
            for k, v in bins.items()}


def repriced(source, pins, merge, *, waive_hit=False, post=None, lookup=0):
    """Group membership depends only on geometry in both supported plans.

    A shared batch charges the first submit only. Put the full lookup cost
    of its members there too. Do not shift the planner's background or
    derive the PI bracket a second time from a modified total.
    """
    check(merge in ("unmerged", "tails128") and lookup >= 0 and (post is None or post >= 0),
          "different issue contract")
    parts = {}
    for phase, calls in source.parts.items():
        paid = {}
        for chunk in planner.chains(calls, "chain"):
            for batch in batches(chunk, pins, merge):
                paid[chunk[batch.indexes[0]].index] = len(batch.indexes)
        rows = []
        for c in calls:
            hit = c.index in pins and pins[c.index].resident
            costs = []
            for order, (issue, *tail) in enumerate(c.costs):
                fields = source.clocks[c.sectors][order]["charges"]["fast"]
                submit = fields["sector_set"]+fields["sd_issue"]
                tag = fields["tag_setup"]
                check(issue == tag+submit, "expected full original submit")
                if hit:
                    fee = 0 if waive_hit else submit
                    members = 1
                else:
                    fee = submit if post is None else post
                    members = paid.get(c.index, 0)
                costs.append((tag+fee+members*lookup, *tail))
            rows.append(replace(c, costs=tuple(costs)))
        parts[phase] = rows
    return replace(source, parts=parts)


FIELDS = ("sd_commands", "cmd18", "sd_bytes", "pi_bytes", "pi_commands", "resident_hits",
          "cold_fill", "merged", "sd_service", "wire", "work", "pi_nonwire", "sector_copy_count")
CLOCKS = ("io", "sd_submit", "resident_host", "sd_service", "sd_occupied", "sd_stretch",
          "sd_exposed", "pi_exposed", "checks", "foreground", "wire", "work", "partial")


def difference(old, new):
    """Positive values are savings. Preserve both donor orders independently."""
    pairs = list(zip(old, new, strict=True))
    for a, b in pairs:
        check(all(a[k] == b[k] for k in FIELDS), "changed useful work or service")
        delta = sum(a[k]-b[k] for k in ("sd_submit", "resident_host", "checks", "sd_exposed",
                                       "pi_exposed", "cpu_stretch"))
        check(delta == a["io"]-b["io"], "unaccounted elapsed change")
    return {k+"_s": mean(a[k]-b[k] for a, b in pairs)/HZ for k in CLOCKS}


def plans():
    # Frozen choices isolate pricing. Two scratch pages mirror the linked
    # reader's capacity. The five-page policy uses the conditional grant.
    yield "next2", planner.Plan(2, 2, 64, False, issue="next", pi="local")
    yield "early2", planner.Plan(2, 2, 64, False)
    yield "early5", planner.Plan(5, 2, 64, False)


def terms(merge):
    return Terms(start_credit=round(HZ*250e-6) if merge == "tails128" else 0, setup_shared=True)


def scenarios(donor):
    p = prices(donor)
    return dict(control={}, hits=dict(waive_hit=True), post=dict(post=p["stage_post"]),
                joint=dict(waive_hit=True, post=p["stage_post"]),
                lookup256=dict(waive_hit=True, post=p["stage_post"], lookup=256),
                lookup1024=dict(waive_hit=True, post=p["stage_post"], lookup=1024),
                group=dict(waive_hit=True, post=p["group"], lookup=1024),
                overrun=dict(waive_hit=True, post=p["double_group"], lookup=1024))


def evaluate(source, budget, manifest, donor):
    pins = planner.pinned(source.ordered(), manifest)
    calls = len(source.ordered())
    probes = lookup_counts(source, manifest, pins)
    nprobes = sum(row["probes"] for row in probes.values())
    out, ledger, metrics = {}, {}, dict(calls=calls, probes=nprobes)
    choices = scenarios(donor)
    for merge in ("unmerged", "tails128"):
        for label, args in choices.items():
            priced = source if label == "control" else repriced(source, pins, merge, **args)
            _, template = next(planner.profiles(priced, budget, manifest=manifest, merge=merge,
                                                scopes=("chain",), terms=terms(merge)))
            for speed in (1, 4):
                for grant, blocked in (("blocked", True), ("open", False)):
                    rule = planner.Policy(sd_blocked=blocked, cpu_speed=speed)
                    program = replace(template, variant=replace(template.variant, policy=rule))
                    for kind, plan in plans():
                        key = f"{merge}/{kind}/{speed}x/{grant}"
                        group = out.setdefault(key, {})
                        orders = planner.replay(program, plan)
                        for order in orders:
                            check(order["pi_commands"] == calls and
                                  order["resident_hits"] == probes["hit"]["callbacks"] and
                                  order["cold_fill"] == probes["fill"]["callbacks"], "changed residency")
                        if label == "lookup1024" and kind == "early5" and speed == 1:
                            proof = planner.certify(program, plan, orders)
                            ledger[key] = [dict(totals=p["totals"], peaks=p["peaks"]) for p in proof]
                        summary = {name+"_s": mean(o[name] for o in orders)/HZ for name in CLOCKS}
                        summary.update({name: orders[0][name] for name in FIELDS if name not in CLOCKS})
                        if label == "control":
                            baseline = orders
                        else:
                            baseline = [Counter(o) for o in group["control"]["orders"]]
                        savings = difference(baseline, orders)
                        if args.get("lookup"):
                            original = group["joint"]["orders"]
                            for old, new in zip(original, orders, strict=True):
                                fee = (args["post"]-choices["joint"]["post"])*new["sd_commands"]
                                gross = sum(new[k]-old.get(k, 0) for k in ("sd_submit", "resident_host"))
                                check(gross == fee+calls*args["lookup"], "lost dispatch work")
                        group[label] = dict(orders=orders, mean=summary, saved=savings)
    for key, group in out.items():
        budget_ticks = sum(group["joint"]["saved"][k] for k in ("sd_submit_s", "resident_host_s"))*HZ
        group["break_even"] = dict(lookup_per_callback_foreground=budget_ticks/calls,
                                   lookup_per_probe_foreground=budget_ticks/nprobes)
        if not key.endswith("/open"):
            continue
        other = out[key.removesuffix("/open")+"/blocked"]["control"]
        for label in ("control", "joint", "lookup1024", "group", "overrun"):
            row = group[label]
            combined = difference([Counter(o) for o in other["orders"]], row["orders"])
            row["vs_blocked"] = combined
            if "/early5/" in key or label == "lookup1024":
                tag = key.removesuffix("/open").replace("/", "_")+"_"+label
                metrics[tag+"_exposure_saved_s"] = combined["io_s"]
                metrics[tag+"_occupancy_saved_s"] = combined["sd_occupied_s"]
    return dict(evidence="SIM-UNVALIDATED", hz=HZ, orders=ORDERS, scenarios=choices,
                plans={k: asdict(p) for k, p in plans()}, probes=probes, cases=out,
                verified=ledger, metrics=metrics)


def assessment(inputs):
    census, physical, tape, routes, scalar, cart, ram, q4, donor = inputs
    source = planner.reader(census, physical, tape, routes, scalar, (q4, "whole"))
    budget = planner.memory(cart, ram)
    return evaluate(source, budget, cart["manifest"], donor)


def remote(values, entry=None):
    """Invoke the same assessment through the shared in-memory runner."""
    import base64
    import gzip
    import subprocess
    import sys
    from ..v6_resource_run import BOOT

    modules = {}
    for name, mod in list(sys.modules.items()):
        if name.split(".")[0] in ("codesign", "scripts"):
            filename = getattr(mod, "__file__", None)
            modules[name] = (hasattr(mod, "__path__"), Path(filename).read_text() if filename else None,
                             filename)
    name, filename = entry or (__spec__.name, __file__)
    modules[name] = (False, Path(filename).read_text(), filename)
    cal = Path(sys.modules["codesign.tick_e2e.sp_dma_count_spin"].__file__).with_name(
        "sp_dma_count_spin_calibration.json")
    payload = gzip.compress(json.dumps(dict(modules=modules, inputs=values,
                                            calibration={str(cal): cal.read_text()})).encode(), 2)
    boot = BOOT.replace("from codesign.event_sim.v6_resource_run import execute",
                        f"from {name} import assessment").replace(
                            'execute(packet["job"], packet["inputs"], sys.stdin.buffer)',
                            'assessment(packet["inputs"])')
    check('assessment(packet["inputs"])' in boot, "shared loader entry changed")
    code = base64.b64encode(boot.encode()).decode()
    cmd = f'python3 -B -c "import base64;exec(base64.b64decode(\'{code}\'))"'
    run = subprocess.run(["fleet-ssh", "mac.local", cmd], check=True, stdout=subprocess.PIPE,
                         input=len(payload).to_bytes(8, "little")+payload)
    return json.loads(gzip.decompress(run.stdout))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("census", "physical", "tape", "routes", "scalar", "cart", "ram", "q4", "donor"):
        parser.add_argument(name, type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--remote", action="store_true", help="Compute on mac.local in memory")
    args = vars(parser.parse_args())
    dispatch = remote if args.pop("remote") else assessment
    path = args.pop("output")
    values = [p.read_text() if k in ("tape", "routes") else json.loads(p.read_text())
              for k, p in args.items()]
    result = dispatch(values)
    with path.open("x") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
