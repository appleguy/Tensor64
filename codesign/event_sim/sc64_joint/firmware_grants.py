"""Match original Image C W8 pin probes to paid b18 PI launch ages.

Use a real witness for each distinct command width, PI width, bank, in-page
address and launch delay. A probe replays a prefix of all PI starts sharing
one pending command. Never apply isolated overlap samples as additive costs
on a multi-reader command. The guest still confirms only outside FAST.
"""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

from .firmware_pair import ticks
from .firmware_planner import HZ, difference, planner, plans, remote, repriced, scenarios, terms
from .ledger import check

BUS = 0x10000000
PAGE = 131072
SEC = 512


def witness(sd, pieces):
    """Fold bank-row repetitions only, using the first concrete occurrence."""
    def geometry(addr, n):
        check(0 <= addr < 0x03800000 and 2 <= n <= 256 and not addr % SEC and
              addr % PAGE + n*SEC <= PAGE, "invalid source span")
        return [addr >> 24, addr % PAGE, n]
    dst, _, sectors = sd
    key = [geometry(dst, sectors)]
    stop = dst+sectors*SEC
    for addr, _, n, delay in pieces:
        end = addr+n*SEC
        check((stop <= addr or end <= dst) and delay >= 798, "overlapping or premature PI")
        same_row = max(addr//2048, dst//2048) <= min((end-1)//2048, (stop-1)//2048)
        key.append([*geometry(addr, n), delay, same_row])
    return json.dumps(key, separators=(",", ":"))


class Grants(planner.PlannedChain):
    def __init__(self, chunk, program, plan, order, prices, samples, visits):
        self.program = program
        self.prices = prices
        self.samples = samples
        self.visits = visits
        source, v = program.reader, program.variant
        check(not v.policy.sd_blocked, "double grant debit")
        super().__init__(chunk, source.clocks, source.retained, order, v.policy, plan,
                         mode=v.merge, terms=v.terms, transfers=program.transfers,
                         steps=source.steps, trace=[])

    def issue_sd(self):
        before = self.next_sd
        super().issue_sd()
        if self.next_sd != before:
            self.origin = self.now
            self.new_delay = 0
            self.pieces = []

    def address(self, i):
        call = self.calls[i]
        if call.index in self.fixed:
            return self.program.reader.addresses[call.index]
        head = self.source[i][0].indexes[0]
        return self.program.budget.cart[self.live[head]]+(call.sector-self.calls[head].sector)*SEC

    def issue_pi(self):
        i = self.next_pi
        super().issue_pi()
        if self.next_pi == i or self.sd is None:
            return
        self.stats["pending"] += 1
        j, end, reserve = self.sd
        if end <= self.now:
            return
        sd = [self.address(j), self.calls[j].sector, self.partial[j].sectors]
        call = self.calls[i]
        piece = [self.address(i), call.sector, call.sectors, ticks(self.now-self.origin)]
        self.pieces.append(piece)
        key = witness(sd, self.pieces)
        self.visits[key] += 1
        self.stats["overlaps"] += 1
        self.stats["additional"] += int(len(self.pieces) > 1)
        self.stats["offset_pi"] += int(piece[0] % PAGE != 0)
        if key not in self.prices:
            self.samples.setdefault(key, dict(sd=sd, pieces=list(self.pieces)))
            return
        # The paired probe measures all PI drains since this command began.
        # Do not grant credit for negative phase noise or a shorter prefix.
        penalty = max(self.new_delay, self.prices[key])
        extra = penalty-self.new_delay
        self.new_delay = penalty
        self.sd = j, end+extra, reserve
        self.stats["sd_stretch"] += extra


def replay(program, plan, prices, samples, visits):
    result = []
    src = program.reader
    for order, background in enumerate(src.background):
        totals = Counter()
        for part in src.parts.values():
            for chunk in planner.chains(part, "chain"):
                machine = Grants(chunk, program, plan, order, prices, samples, visits)
                row = machine.run()
                check_row = planner.buffer_timeline.verify(machine.detail, chunk, plan,
                    program.budget, src.retained, src.addresses, program.transfers)["counts"]
                check(check_row["pi_bytes"] == row["pi_sectors"]*SEC and
                      check_row.get("sd_bytes", 0) == row["sd_sectors"]*SEC and
                      check_row["commands"] == row["sd_commands"], "grant lease mismatch")
                for k, v in row.items():
                    totals[k] = max(totals[k], v) if k in planner.PEAKS else totals[k]+v
        totals["io"] += background
        totals["work"] += src.other_work//program.variant.policy.cpu_speed
        totals["partial"] = totals["io"]+totals["work"]
        for bus in ("pi", "sd"):
            totals[bus+"_bytes"] = totals[bus+"_sectors"]*SEC + src.bytes_outside
        totals["foreground"] = totals["io"]-totals["pi_exposed"]-totals["sd_exposed"]
        result.append(totals)
    return result


def assessment(values):
    inputs, baseline, prices = values
    census, physical, tape, routes, scalar, cart, ram, q4, donor = inputs
    source = planner.reader(census, physical, tape, routes, scalar, (q4, "whole"))
    budget = planner.memory(cart, ram)
    pins = planner.pinned(source.ordered(), cart["manifest"])
    samples, visits, cases, metrics = {}, Counter(), {}, {}
    for merge in ("tails128", "unmerged"):
        paid = repriced(source, pins, merge, **scenarios(donor)["lookup1024"])
        _, template = next(planner.profiles(paid, budget, manifest=cart["manifest"], merge=merge,
                                            scopes=("chain",), terms=terms(merge)))
        for kind, plan in plans():
            if kind == "next2":
                continue
            for speed in (1, 4):
                key = f"{merge}/{kind}/{speed}x"
                rules = planner.Policy(cpu_speed=speed)
                program = replace(template, variant=replace(template.variant, policy=rules))
                orders = replay(program, plan, prices, samples, visits)
                def reference(label, mode="lookup1024"):
                    return [Counter(d) for d in baseline[key+"/"+label][mode]["orders"]]
                vs_open = difference(reference("open"), orders)
                if not prices:
                    for old, new in zip(reference("open"), orders, strict=True):
                        check(all(new[k] == v for k, v in old.items()), "unfolded reference drift")
                vs_blocked = difference(reference("blocked"), orders)
                total = difference(reference("blocked", "control"), orders)
                cases[key] = dict(orders=orders, vs_open=vs_open, vs_blocked=vs_blocked,
                                  vs_blocked_full_submit=total)
                tag = key.replace("/", "_")
                for metric in ("sd_occupied", "sd_stretch", "io", "checks"):
                    metrics[tag+"_"+metric+"_s"] = mean(x[metric] for x in orders)/HZ
                metrics[tag+"_io_saved_s"] = vs_blocked["io_s"]
                metrics[tag+"_combined_saved_s"] = total["io_s"]
                metrics[tag+"_occupancy_saved_s"] = vs_blocked["sd_occupied_s"]
    metrics.update(probe_types=len(visits), overlap_occurrences=visits.total(),
                   additional=sum(o["additional"] for c in cases.values() for o in c["orders"]),
                   offset_pi=sum(o["offset_pi"] for c in cases.values() for o in c["orders"]))
    if samples:
        # Missing probes are exploration only. Never publish a partly priced score.
        return dict(evidence="PLAN", samples=samples, visits=visits, metrics={
            k: metrics[k] for k in ("probe_types", "overlap_occurrences", "additional", "offset_pi")})
    return dict(evidence="SIM-UNVALIDATED", visits=visits, cases=cases, metrics=metrics)


def vectors(samples):
    """Restore the actual prior bytes, isolate the SD job, then repeat under PI."""
    rows, runs = [], {}
    for run, (key, sample) in enumerate(samples.items()):
        addr, lba, n = sample["sd"]
        pieces = sample["pieces"]
        check(key == witness(sample["sd"], pieces) and pieces, "probe shape changed")
        start = len(rows)
        old = []
        for req, (src, sector, width, delay) in enumerate(pieces, 1):
            for a, _, k, _ in pieces[:req-1]:
                check(src+width*SEC <= a or a+k*SEC <= src, "probe priming overwrites PI")
            prior = (run, req, sector, width, BUS+src)
            rows.extend([(0, *prior, 0), (1, *prior, 0)])
            old.append((2, *prior, delay))
        isolated = (run, len(old)+1, lba, n, BUS+addr)
        active = (run, len(old)+2, lba, n, BUS+addr)
        rows.extend([(0, *isolated, 0), (1, *isolated, 0), (0, *active, 0), *old, (1, *active, 0)])
        runs[key] = dict(first_seq=start, ops=len(rows)-start, callbacks=len(old), opaque=0, moved=[])
    check(0 < len(rows) <= 16384, "reader manifest too long")
    return rows, runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("census", "physical", "tape", "routes", "scalar", "cart", "ram", "q4", "donor"):
        p.add_argument(name, type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--remote", action="store_true")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--price", action="append", type=Path, default=[])
    args = vars(p.parse_args())
    path, manifest = args.pop("output"), args.pop("manifest")
    dispatch = args.pop("remote")
    old = json.loads(args.pop("baseline").read_text())["cases"]
    prices = {}
    for file in args.pop("price"):
        data = json.loads(file.read_text())
        check(data["share"] == 1 and not prices.keys() & data["prices"].keys(), "different grants")
        prices.update(data["prices"])
    inputs = [v.read_text() if k in ("routes", "tape") else json.loads(v.read_text())
              for k, v in args.items()]
    values = inputs, old, prices
    result = remote(values, (__spec__.name, __file__)) if dispatch else assessment(values)
    if "samples" in result:
        check(manifest, "missing probes require --manifest")
        rows, _ = vectors(result["samples"])
        with manifest.open("x") as f:
            print(len(rows), file=f)
            for row in rows:
                print(*row, file=f)
    with path.open("x") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    print(result["evidence"], result["metrics"])


if __name__ == "__main__":
    main()
