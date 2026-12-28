"""Reprice the original b18 sector callbacks with opposite-order .311 triplets."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
from typing import NamedTuple

from scripts.tinybrain_staging_log import EXTENT, FAST_WIDTHS, FAST_INTERVALS, INTERVALS
from .v8_sd_answer import BYTES, SECTOR, Sectors, stages
from .v8_sd_transport import MODULUS

HZ = 46_875_000
PIN = "bf44790bc24e7dcfba93e5a2585e6191212658c139b1844d31a4ff7aa54c33dd"
ORDERS = ("dsf", "fsd")
ARMS = ("direct", "staged", "fast")
POLICIES = {
    "direct": ("direct", 0),
    "staged": ("staged", 0),
    "fast": ("fast", 0),
    "staged_gt16": ("staged", 16),
    "staged_gt25": ("staged", 25),
    "fast_gt16": ("fast", 16),
    "fast_ge2": ("fast", 1),
}


class Callback(NamedTuple):
    index: int
    file_call: int
    phase: str
    item: str
    kind: str
    file_sector: int
    sectors: int
    file_offset: int
    used: int


def observations(score):
    """Require genuine full intervals in both orders, including FAST restoration."""
    if (score["target"] != "tinybrain-stage-fast" or score["rom_zhash"] != PIN
            or score["hz"] != HZ or score["extent"] != EXTENT or score["evidence"] != "MEASURED-PHYS"):
        raise ValueError("wrong physical source")
    if set(score["shapes"]) != set(map(str, FAST_WIDTHS)):
        raise ValueError("incomplete physical widths")
    clocks = {}
    for i, n in enumerate(FAST_WIDTHS):
        shape = score["shapes"][str(n)]
        rows = shape["triplets"]
        if any(len(shape[k]) != 2 for k in ("triplets", "staged_intervals", "fast_intervals")):
            raise ValueError("expected two complete orders")
        clocks[n] = []
        for rep, r in enumerate(rows):
            ids = (r["direct_id"], r["staged_id"], r["fast_id"])
            if ((r["rep"], r["off"], r["n"]) != (rep, rep * MODULUS, n)
                    or ids != tuple(6*i + 3*rep + ORDERS[rep].index(k) for k in "dsf")
                    or min(r[k] for k in ARMS) <= 0
                    or r["saved"] != r["direct"]-r["staged"]
                    or r["saved_fast"] != r["direct"]-r["fast"]
                    or r["staged_minus_fast"] != r["staged"]-r["fast"]):
                raise ValueError(f"changed {n}-sector order, location or clock")
            charges = {"direct": {"stock_wall": r["direct"]}}
            for arm, keys in (("staged", INTERVALS), ("fast", FAST_INTERVALS)):
                part = shape[arm+"_intervals"][rep]
                if set(part) != set(keys) or min(part.values()) < 0 or sum(part.values()) != r[arm]:
                    raise ValueError(f"{arm} {n}-sector intervals do not close")
                charges[arm] = part
            clocks[n].append(dict(wall={k: r[k] for k in ARMS}, charges=charges, ids=ids))
    return clocks


def callbacks(requests):
    disk = Sectors()
    index = 0
    for file_call, (req, _) in enumerate(requests):
        offset = req.offset
        for kind, sector, n, used in disk.read(req):
            if n:
                yield Callback(index, file_call, req.stage, req.item, kind, sector, n, offset, used)
                index += 1
            offset += used
        if offset != req.offset + req.size:
            raise ValueError("sector walk skipped input bytes")


def histogram(rows):
    return Counter(r.sectors for r in rows)


def verify_census(census, rows):
    if census["prompt"] != "b18" or census["file_bytes"] != BYTES or census["context"] != 128:
        raise ValueError("native b18 census required")
    phases = defaultdict(list)
    for row in rows:
        phases[row.phase].append(row)
    if list(phases) != ["init", "prefill", "piece0", "decode1", "piece1", "decode2", "piece2", "decode3"]:
        raise ValueError("wrong b18 request order")
    for key, chunk in [*phases.items(), ("all", rows)]:
        c = census["original"][key]["all"]
        widths = {int(k.removeprefix("calls_size_")): v for k,v in c.items() if k.startswith("calls_size_")}
        if (histogram(chunk) != widths or len(chunk) != c["sector_calls"]
                or sum(r.sectors for r in chunk) != c["sectors"]
                or sum((r.sectors+15)//16 for r in chunk) != c["sc64_read_pi_pairs"]
                or len({r.file_call for r in chunk}) != c["file_calls"]
                or sum(r.used for r in chunk) != c["requested_bytes"]):
            raise ValueError(f"mismatched native callback census at {key}")
        if key != "all":
            host = census["host_agreement"][key.replace("decode", "token")]
            if host != dict(calls=len(chunk), sectors=c["sectors"]):
                raise ValueError("independent host counters disagree")
    if census["host_agreement"]["piece3"] != dict(calls=0, sectors=0):
        raise ValueError("EOS must not trigger a piece read")
    return phases


def selection(counts, arm, threshold):
    return {n: arm if n > threshold else "direct" for n in counts}


def totals(counts, clocks, choices):
    return [sum(q * clocks[n][rep]["wall"][choices[n]] for n, q in counts.items())
            for rep in range(2)]


def guest_arm(row):
    """The .316 route runs on the file request before any bounce copy."""
    return "fast" if row.kind == "direct" and 2 <= row.sectors <= 256 else "direct"


def weighted(counts, clocks, choices):
    return sum_paths({(n, choices[n]): q for n,q in counts.items()}, clocks)


def sum_paths(paths, clocks):
    orders = [sum(q*clocks[n][rep]["wall"][a] for (n,a),q in paths.items()) for rep in range(2)]
    direct = [sum(q*clocks[n][rep]["wall"]["direct"] for (n,_),q in paths.items()) for rep in range(2)]
    commands = 0
    path_calls = Counter()
    path_sectors = Counter()
    components = Counter()
    for (n, arm), q in paths.items():
        commands += q * ((n+15)//16 if arm == "direct" else 1)
        path_calls[arm] += q
        path_sectors[arm] += q*n
        for rep in clocks[n]:
            for key, ticks in rep["charges"][arm].items():
                components[key] += q*ticks/2
    if sum(components.values()) != mean(orders):
        raise ValueError("weighted callback charges do not close")
    return dict(wall_by_order=orders, saved_by_order=[d-x for d,x in zip(direct,orders)],
                mean_count=mean(orders), seconds=mean(orders)/HZ,
                saved_seconds=(mean(direct)-mean(orders))/HZ, path_calls=dict(path_calls),
                path_sectors=dict(path_sectors), planned_read_pi_pairs=commands,
                component_mean_count=dict(components))


def group(rows, clocks):
    counts = histogram(rows)
    deployed = sum_paths(Counter((r.sectors, guest_arm(r)) for r in rows), clocks)
    controls = {name: weighted(counts, clocks, selection(counts, *rule))
                for name, rule in POLICIES.items()}
    return dict(calls=len(rows), sectors=sum(n*q for n,q in counts.items()),
                transfer_bytes=SECTOR*sum(n*q for n,q in counts.items()),
                file_calls=len({r.file_call for r in rows}), requested_bytes=sum(r.used for r in rows),
                counts=dict(sorted(counts.items())), kind=dict(Counter(r.kind for r in rows)),
                policy={"guest_316": deployed, **controls})


def holdout(counts, clocks):
    """Select on one fixture order, score on the other. Offsets change with order."""
    cuts = sorted({0, 16, *counts.keys()})
    curves = {arm: {cut: totals(counts, clocks, selection(counts, arm, cut)) for cut in cuts}
              for arm in ("staged", "fast")}
    result = {}
    for train in range(2):
        test = 1-train
        picked = {n: min(ARMS, key=clocks[n][train]["wall"].get) for n in counts}
        direct = totals(counts, clocks, selection(counts, "direct", 0))[test]
        def evaluate(choices):
            ticks = totals(counts, clocks, choices)[test]
            return dict(test_count=ticks, saved_seconds=(direct-ticks)/HZ)
        row = dict(evaluated_on=ORDERS[test], by_size=dict(choices=picked, **evaluate(picked)))
        for arm, curve in curves.items():
            threshold = min(cuts, key=lambda k: (curve[k][train], -k))
            row[arm] = dict(selected_gt=threshold, **evaluate(selection(counts, arm, threshold)))
        result[ORDERS[train]] = row
    return dict(threshold_count_by_order=curves, trained_on=result)

def crossover(counts, clocks, rows):
    result = {}
    for n in sorted(counts):
        observations = clocks[n]
        direct = [r["wall"]["direct"] for r in observations]
        savings = {a: [d-r["wall"][a] for d,r in zip(direct, observations)]
                   for a in ("staged", "fast")}
        mean_count = {arm: mean(r["wall"][arm] for r in observations) for arm in ARMS}
        travel = {a: counts[n]*mean(values)/HZ for a,values in savings.items()}
        result[n] = dict(calls=counts[n], sectors=n*counts[n], kind=dict(Counter(
            r.kind for r in rows if r.sectors==n)), mean_count=mean_count,
            saved_count_by_order=savings, saved_seconds=travel, winner=min(mean_count,key=mean_count.get),
            case_ids_by_order=[r["ids"] for r in observations],
            wall_by_order=[r["wall"] for r in observations])
    return result


def placement(rows, widths):
    # Both triplets have the same start residue. An unknown contiguous model
    # base LBA fixes exactly one matching residue for every callback.
    phase = [[0, 0, 0, 0] for _ in range(MODULUS)]
    for row in rows:
        i = (EXTENT["lba"]-row.file_sector) % MODULUS
        part = phase[i]
        part[0] += 1
        part[1] += row.sectors
        if guest_arm(row) == "fast":
            part[2] += row.sectors
            p = widths[row.sectors]["mean_count"]
            part[3] += p["direct"]-p["fast"]
    return dict(fixture_mod256=EXTENT["lba"] % MODULUS,
                columns=["calls","sectors","guest_316_sectors","guest_316_saved_count"],
                by_hypothetical_base_mod256=phase,
                ranges={key: [min(a), max(a)] for key,a in zip(
                    ("calls","sectors","guest_316_sectors","guest_316_saved_count"),zip(*phase))})


def price(census, physical, tape, routes):
    clocks = observations(physical)
    rows = list(callbacks(stages(tape, routes, census["prompt"], census["vocabulary"])))
    phases = verify_census(census, rows)
    counts = histogram(rows)
    if set(counts) != set(clocks):
        raise ValueError("unexpected unpriced or unused callback sizes")
    widths = crossover(counts, clocks, rows)
    summary = {"all": group(rows, clocks)}
    for name, block in phases.items():
        summary[name] = dict(group(block, clocks), span=[block[0].index, block[-1].index+1])
    for label, members in (("pieces", ["piece0","piece1","piece2"]),
                           ("decode", ["decode1","decode2","decode3"]),
                           ("through_piece0", ["init","prefill","piece0"])):
        summary[label] = group([r for r in rows if r.phase in members], clocks)
    policy = summary["all"]["policy"]
    for arm, record in policy.items():
        if sum(summary[k]["policy"][arm]["mean_count"] for k in phases) != record["mean_count"]:
            raise ValueError("lost phase or duplicated prediction")
    by_item = {key: group([r for r in rows if r.item == key], clocks)
               for key in sorted({r.item for r in rows})}
    one = Counter(r.kind for r in rows if r.sectors == 1)
    hold = holdout(counts, clocks)
    phases_by_base = placement(rows, widths)
    metrics = dict(calls=len(rows), sectors=summary["all"]["sectors"],
                   bytes=summary["all"]["transfer_bytes"], widths=len(widths),
                   one_partial=one["partial"], one_bounce=one["bounce"], one_direct=one["direct"])
    for arm, obs in policy.items():
        metrics.update({arm+"_seconds": obs["seconds"], arm+"_saved_seconds": obs["saved_seconds"],
                        arm+"_planned_pairs": obs["planned_read_pi_pairs"]})
        for i, order in enumerate(ORDERS):
            metrics[arm+"_"+order+"_seconds"] = obs["wall_by_order"][i]/HZ
            metrics[arm+"_"+order+"_saved_seconds"] = obs["saved_by_order"][i]/HZ
    for k, stage in summary.items():
        for arm in ("direct","fast_ge2","guest_316"):
            metrics[k+"_"+arm+"_seconds"] = stage["policy"][arm]["seconds"]
    for train, test in hold["trained_on"].items():
        metrics[train+"_fast_cut"] = test["fast"]["selected_gt"]
        metrics[train+"_fast_test_saved_seconds"] = test["fast"]["saved_seconds"]
    recommended = policy["fast_ge2"]
    parts = recommended["component_mean_count"]
    metrics.update(fast_ge2_profile_seconds=(parts["fast_arm"]+parts["fast_restore"])/HZ,
                   fast_ge2_sd_wait_seconds=parts["sd_wait"]/HZ,
                   fast_ge2_pi_wait_seconds=parts["pi_wait"]/HZ,
                   fast_ge2_cache_seconds=parts["publish_cache"]/HZ,
                   fast_ge2_margin_vs_all_count_per_call=(
                       policy["fast"]["mean_count"]-recommended["mean_count"])/len(rows),
                   fast_ge2_margin_vs_gt16_count_per_call=(
                       policy["fast_gt16"]["mean_count"]-recommended["mean_count"])/len(rows),
                   fast_ge2_over_gt16_seconds=policy["fast_gt16"]["seconds"]-recommended["seconds"],
                   fast_ge2_over_all_ms=1000*(policy["fast"]["seconds"]-recommended["seconds"]),
                   fast_ge2_extra_break_even_count=recommended["saved_seconds"]*HZ/recommended["path_calls"]["fast"])
    guest = policy["guest_316"]
    components = guest["component_mean_count"]
    metrics.update(guest_316_fast_calls=guest["path_calls"]["fast"],
                   guest_316_native_calls=guest["path_calls"]["direct"],
                   guest_316_fast_sectors=guest["path_sectors"]["fast"],
                   guest_316_native_sectors=guest["path_sectors"]["direct"],
                   guest_316_profile_seconds=(components["fast_arm"]+components["fast_restore"])/HZ,
                   guest_316_sd_wait_seconds=components["sd_wait"]/HZ,
                   guest_316_pi_wait_seconds=components["pi_wait"]/HZ,
                   guest_316_cache_seconds=components["publish_cache"]/HZ,
                   guest_316_bounce_premium_ms=1000*(guest["seconds"]-recommended["seconds"]))
    return dict(work="trial-dlq.12.45.24.312", evidence="SIM-UNVALIDATED", hz=HZ,
                primary="guest_316", rule="FAST only on direct model reads of 2..256 sectors. "
                "Keep partial, bounce, singleton and unsupported calls native. Exclude mount.",
                calibration=dict(pin=PIN, extent=EXTENT, orders=ORDERS, offsets=[0,256],
                                 case_id_columns=ARMS, policy_arm_above_sector_count=POLICIES),
                prompt="b18", scope="Serialized model callbacks only. File-relative sectors. "
                "No inference, mount, bounce copy, output formatting or physical placement claim.",
                metrics=metrics, widths=widths, groups=summary, by_item=by_item,
                placement=phases_by_base, holdout=hold,
                ledger=dict(columns=(*Callback._fields, "guest_arm"), index_base=0,
                            rows=[(*row, guest_arm(row)) for row in rows]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("census", "physical", "tape", "routes"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    result = price(json.loads(args.census.read_text()), json.loads(args.physical.read_text()),
                   args.tape.read_text(), args.routes.read_text())
    print(json.dumps(result, separators=(",",":"), allow_nan=False))


if __name__ == "__main__":
    main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.312
