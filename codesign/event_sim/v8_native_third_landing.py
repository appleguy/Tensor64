"""Bound a third RDRAM landing under the matched b18 within-projection PI rules."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

from .v8_native_buffers import chains, projection_runs
from .v8_native_combined import bindings
from .v8_native_factorial import PHASES, rates, summarize, with_cpu
from .v8_native_overlap import bands
from .v8_native_rdram import Policy
from .v8_native_width_overlap import GroupChain, Terms
from .v8_sd_answer import SECTOR, stages
from .v8_sd_profile import HZ, ORDERS, callbacks, observations


class ThirdLanding(GroupChain):
    """Only grant a third PI issue after the existing two-slot policy tries it."""

    def __init__(self, *args, extra_sectors, **kwargs):
        super().__init__(*args, **kwargs)
        self.extra_sectors = extra_sectors
        self.small_owner = None
        self.offers = {}
        self.extra_issues = set()

    def issue_pi(self):
        i = self.next_pi
        if (self.pi is not None or i not in self.ready or len(self.rdram) != 2
                or i <= self.consumer or self.calls[i].boundary != "within" or i not in self.source):
            return super().issue_pi()
        c = self.calls[i]
        self.offers.setdefault(c.index, c.sectors)
        if not self.extra_sectors or (self.small_owner not in self.rdram and c.sectors > self.extra_sectors):
            return
        if self.consumer not in self.rdram:
            raise ValueError("third landing must coexist with the current reader")
        # Reuse the exact PI issuance/pricing helper with one extra free
        # destination. Restore the current reader before any other action.
        self.rdram.remove(self.consumer)
        try:
            super().issue_pi()
        finally:
            self.rdram.add(self.consumer)
        if self.pi is None or self.pi[0] != i or len(self.rdram) != 3:
            raise ValueError("third landing not leased before PI")
        if self.small_owner not in self.rdram:
            self.small_owner = i
        self.extra_issues.add(c.index)
        self.stats["rdram_peak"] = 3


def assess(census, physical, tape, routes, scalar, factorial, cpu, width):
    clocks = observations(physical)
    original, references = projection_runs(census, clocks, tape, routes, scalar)
    requests = list(stages(tape, routes, "b18", census["vocabulary"]))
    rows = list(callbacks(requests))
    work = bands(requests, scalar)
    retained = {r.index: work[r.file_call].retained for r in rows if r.file_call in work}
    transfer = bindings(rows, work, 48, "page")
    parts, _ = with_cpu(original, rows, work, requests, "restricted", "whole", rates(cpu)[0])
    clocks_old = {c.index:c.slots for calls in original.values() for c in calls}
    whole = {c.index for calls in parts.values() for c in calls if c.slots != clocks_old[c.index]}
    base = factorial["grid"]["restricted"]["chain/48-2-page/whole"]
    output = {}
    for scale in (1, 4):
        for mode, policy in (("nominal", Policy()), ("adverse", Policy(wire_pct=50,
                                                                      sd_blocked=True, cpu_slow_pct=20))):
            for size in (0, 39, 204):
                chronology = {}
                for phase in PHASES:
                    calls = parts.get(phase, ())
                    orders = []
                    for rep in range(len(ORDERS)):
                        charges, eligibility = Counter(), Counter()
                        for chunk in chains(calls, "routed"):
                            faster = [replace(c, slots=c.slots//scale) for c in chunk]
                            run = ThirdLanding(faster, clocks, retained, rep, policy, "unmerged", Terms(),
                                               transfer, 2, whole, local_pi=True, extra_sectors=size)
                            charges.update(run.run())
                            eligibility.update(run.offers.values())
                            charges["issued_to_third"] += len(run.extra_issues)
                            charges["eligible_small"] += sum(v <= 39 for v in run.offers.values())
                        charges["known_capacity_offers"] = sum(eligibility.values())
                        background = references[phase]["wall_by_order"][rep]-sum(
                            sum(c.costs[rep][:3]) for c in calls)
                        charges["io"] += background
                        missing = base[phase]["orders"][rep]["work"]-sum(c.slots//2 for c in calls)
                        charges["partial"] = charges["io"]+charges["work"]+missing//scale
                        if scale == 1 and not size:
                            check = width["cases"][f"restricted/2rd/pinned/routed/unmerged/{mode}/local-pi"]
                            if charges["io"] != check["phases"][phase]["orders"][rep]["io"]:
                                raise ValueError("two-landing anchor drift")
                        orders.append(dict(charges, offer_bytes={k*SECTOR:v for k,v in eligibility.items()}))
                    chronology[phase] = summarize([{k:v for k,v in q.items() if k != "offer_bytes"}
                                                   for q in orders])
                    chronology[phase]["order_offer_bytes"] = [o["offer_bytes"] for o in orders]
                overall = summarize([dict(sum((Counter(p["orders"][rep]) for p in chronology.values()),
                                              Counter())) for rep in range(len(ORDERS))])
                output[f"{scale}x/{mode}/{size}"] = dict(phases=chronology, all=overall)
    return dict(scope="SIM-UNVALIDATED routed SD, local streamed PI; resident demand PI",
                hz=HZ, extra_payload_B={"39":39*SECTOR,"204":204*SECTOR}, retained_B=SECTOR,
                cases=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("census", "physical", "tape", "routes", "scalar", "factorial", "cpu", "width", "out"):
        parser.add_argument(k, type=Path)
    args = vars(parser.parse_args())
    out = args.pop("out")
    result = assess(**{k: p.read_text() if k in ("tape", "routes") else json.loads(p.read_text())
                       for k,p in args.items()})
    result["inputs"] = {k: str(p) for k,p in args.items()}
    out.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
