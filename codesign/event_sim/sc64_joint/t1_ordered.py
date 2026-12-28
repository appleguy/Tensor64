"""Apply ordered demand HEAD returns to the packed T1 service ledger.

All lease decisions, fees and pre-demand grants come from t1_packed. The
only changed term is each wave's max(media, wire) transport overlap.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys

from ..t1_packed import (NATIVE_ZHASH, PAGE, PI, SD, SECTOR, layout, model_geometry,
                         pad, placement, replay)
from .ledger import check


@lru_cache(None)
def fragments(blocks, tail_phase):
    """Partition at the *physical* PI source page, tile and prefix ownership.

    Sector-packed tails need not have phase zero. Don't split PI at a logical
    SD command boundary: the parent's PI count would silently change.
    """
    check(0 <= tail_phase < PAGE and tail_phase % SECTOR == 0, "bad tail phase")
    pieces = []
    pos = 0
    for block in blocks:
        check(block.media == block.payload, "media padding needs a separate mapping")
        for tile in range(block.tiles):
            end = pos + min(block.tile, block.rows-tile*block.tile)*block.row
            while pos < end:
                physical = pos if pos < PAGE else tail_phase+pos-PAGE
                stop = min(end, pos + PAGE - physical % PAGE)
                check(pos % 8 == stop % 8 == 0, "unaligned PI")
                pieces.append((block.name, tile, pos, stop))
                pos = stop
    return tuple(pieces)


def schedule(leases, blocks, trace=None):
    """Greedy fixed-order schedule with a locally numbered FIFO.

    Positive HEAD values count completed demand descriptors from this wave.
    Zero means resident or already granted by the forecast group. All head
    costs and PI cuts remain serial charges in the parent, exactly once.
    """
    size = sum(b.payload for b in blocks)
    check(0 < len(leases) <= 4 and size % SECTOR == 0, "bad wave")
    reads = []
    commits = [0]
    wire = blocks_waiting = pi_calls = crossing = 0
    idle = 0.0
    for rank, (key, prefix, tail, ready) in enumerate(leases):
        check(ready in (0, PAGE, size) and prefix % PAGE == 0, "bad grant")
        first = len(commits)-1
        for start in range(ready, size, PAGE):
            n = min(PAGE, size-start)
            commits.append(commits[-1]+n)
            if trace is not None:
                reads.append(dict(rank=rank, head=len(commits)-1, sectors=n//SECTOR,
                                  cart=prefix if start == 0 else tail+start-PAGE,
                                  commit_s=commits[-1]/SD))
        for name, tile, start, end in fragments(blocks, tail % PAGE):
            head = 0
            if end > ready:
                head = first + 1 + (end-1-ready)//PAGE
                crossing += int((start-ready)//PAGE != (end-1-ready)//PAGE)
            # Idle must cover the largest earlier HEAD minus preceding PI.
            needed = commits[head]/SD-wire/PI
            before = idle
            if needed > idle:
                blocks_waiting += 1
                idle = needed
            if trace is not None:
                address = prefix+start if start < PAGE else tail+start-PAGE
                trace.setdefault("pi", []).append(dict(
                    rank=rank, block=name, tile=tile, cart=address, logical=start, B=end-start,
                    required_head=head, begin_s=idle+wire/PI, stall_s=idle-before))
            wire += end-start
            pi_calls += 1
    check(wire == len(leases)*size and len(commits)-1 <= 24, "shape exceeds fixture")
    if trace is not None:
        trace.update(sd=reads, leases=[l._asdict() for l in leases])
    media = commits[-1]/SD
    floor = max(wire/PI, media)
    paid = idle + wire/PI - floor
    check(paid >= -1e-12, "elapsed below transport floor")
    return Counter(waves=1, reads=len(leases), covered_jobs=len(commits)-1,
                   covered_B=commits[-1], checked_pi=pi_calls, blocked=blocks_waiting,
                   straddles=crossing, pi_idle_s=idle, implied_idle_s=floor-wire/PI,
                   extra_s=max(0., paid))


class Arena:
    """Check ownership before permitting the *next* wave to use returned pages."""
    def __init__(self, geo):
        self.prefixes = set(geo["forecast"])
        self.tails = {}
        self.bypass = {t: p for p,t in geo["bypass"]}
        spans = [(0,geo["fixed_B"])]
        for size, pairs in geo["pools"].items():
            self.prefixes.update(p for p,t in pairs)
            self.tails[size] = {t for p,t in pairs}
            spans.extend((t,t+size-PAGE) for p,t in pairs)
        spans.extend((p,p+PAGE) for p in self.prefixes)
        spans.extend((p,p+PAGE) for p in self.bypass.values())
        spans.extend((t,t+max(self.tails)-PAGE) for t in self.bypass)
        spans.sort()
        check(all(a[1] <= b[0] for a,b in zip(spans, spans[1:]))
              and spans[-1][1] == geo["end"] and geo["slack_B"] >= 0,
              "overlapping or out-of-bounds cart allocation")

    def joined(self, leases, size, pools, free):
        pages = list(free)
        for width, pool in pools.items():
            pairs = pool.empty + list(pool.live.values())
            pages.extend(p for p,t in pairs)
            check(len(pairs) == len(self.tails[width]) and
                  {t for p,t in pairs} == self.tails[width], "tail ownership")
        check(len(pages) == len(self.prefixes) and set(pages) == self.prefixes,
              "page is aliased or lost")
        check(len(set(l.prefix for l in leases)) == len(set(l.tail for l in leases))
              == len(leases), "two readers have the same lease")
        held = 0
        for key,p,t,ready in leases:
            if t in self.bypass:
                check(ready != size, "bypass hit")
                if ready == PAGE:
                    check(p in free, "temporary prefix was not returned")
                    held += 1
                else:
                    check(p == self.bypass[t], "wrong bypass prefix")
            else:
                check(pools[size].live[key] == (p,t), "reader lost a live binding")
        return held

def score(tape, forecast, mib, kind, prior, expected):
    model = layout(kind)
    ref = model_geometry(model, mib, 3)
    fixed = pad(ref["fixed_media_B"]-ref["retained_head_B"], SECTOR)
    arena = Arena(placement(mib, fixed, ref["expert_media_B_by_layer"]))
    stats = defaultdict(Counter)
    rows, wave_data = [], []
    example = {}

    def wave(leases, blocks, cost, pools, free):
        size = sum(b.payload for b in blocks)
        extra = schedule(leases, blocks)
        check((extra["covered_jobs"], extra["covered_B"], extra["checked_pi"]) ==
              (cost["demand_jobs"], cost["demand_B"], cost["pi_fragments"]),
              "different command count, media volume or PI partition")
        check(sum(l.ready_B == PAGE for l in leases)*PAGE == cost["useful_B"]
              and sum(l.ready_B == size for l in leases) == cost["hits"], "grant mismatch")
        extra["held_to_join"] = arena.joined(leases, size, pools, free)
        wave_data.append((extra, leases, blocks))

    def observe(case, stop, label, charges):
        original = dict(case=case, stop=stop, position=label, **charges)
        check(original == expected[len(rows)], f"parent drift {case} {label}")
        phase = label.split(":")[0]
        row = Counter(charges)
        for delta, leases, blocks in wave_data:
            row.update(delta)
            if phase == "later" and stop == "lf" and delta["extra_s"] > example.get("extra_s",-1):
                example.clear()
                example.update(case=case, position=label, layer=leases[0].key[0], **delta)
                schedule(leases, blocks, example)
        wave_data.clear()
        row["ordered_s"] = row["floor_s"] + row["extra_s"]
        row["fees_s"] = row["grant_s"] + row["seam_s"]
        if phase == "later":
            row["miss_before"] = int(row["floor_s"] > 1.2)
            row["miss_after"] = int(row["ordered_s"] > 1.2)
            row["new_miss"] = row["miss_after"]-row["miss_before"]
        rows.append(dict(case=case, stop=stop, position=label, **row))
        for group in ("all", stop):
            stats[group,phase].update(row)

    base = replay(tape, forecast, mib, kind=kind, observe=observe, observe_wave=wave)
    check(len(rows) == len(expected) and not wave_data, "missing positions")
    for field in ("geometry", "rdram", "startup", "kind"):
        check(json.loads(json.dumps(base[field])) == prior[field], "different placement")
    cohorts = {}
    for (group,phase), totals in stats.items():
        ref_totals = prior["cohorts"][group][phase]
        check(all(totals[k] == v for k,v in ref_totals.items() if not k.endswith("_per_position")),
              "different parent aggregate")
        means = {k:v/totals["positions"] for k,v in totals.items() if k.endswith(("_B","_s"))}
        if phase == "later":
            means["margin_s"] = 1.2-means["ordered_s"]
        cohorts.setdefault(group,{})[phase] = dict(mean=means, totals=totals)
    return dict(geometry=base["geometry"], cohorts=cohorts, max_lf_wave=example), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent",type=Path,help="t1_packed --volume output directory")
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    tape, forecast = (json.loads(sys.stdin.readline()) for _ in range(2))
    check(forecast["native_zhash"] == NATIVE_ZHASH and len(tape["cases"]) == 64, "wrong tape")
    parent = json.loads((args.parent/"score.json").read_text())["scenarios"]
    with gzip.open(args.parent/"positions.json.gz", "rt") as f:
        expected = json.load(f)
    scenarios, ledger, metrics = {}, {}, {}
    for mib in (48,56):
        for kind in ("q4-head", "q4", "mixed"):
            name = f"{mib}-{kind}"
            result, ledger[name] = score(tape, forecast, mib, kind, parent[name], expected[name])
            scenarios[name] = result
            for group, phases in result["cohorts"].items():
                for phase, data in phases.items():
                    stem = f"{name}_{group}_{phase}_".replace("-", "_")
                    for field in ("floor_s", "ordered_s", "extra_s", "pi_idle_s", "fees_s", "margin_s"):
                        if field in data["mean"]:
                            metrics[stem+field] = data["mean"][field]
                    for field in ("miss_before","miss_after","held_to_join","straddles"):
                        if field in data["totals"]:
                            metrics[stem+field] = data["totals"][field]
            print(name, "ordered s", *(round(result["cohorts"][g]["later"]["mean"]["ordered_s"], 6)
                                      for g in ("all","lf","cap")), flush=True)
    with gzip.open(args.out/"positions.json.gz", "wt") as f:
        json.dump(ledger, f, separators=(",",":"))
    (args.out/"score.json").write_text(json.dumps(dict(
        scenarios=scenarios, metrics=metrics, PI_Bps=PI, SD_Bps=SD), indent=2)+"\n")


if __name__ == "__main__":
    main()
