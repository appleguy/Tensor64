"""Two RDRAM projection landings over the native b18 SD command chains."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean

from .v8_native_buffers import MODES, calendar, chains, projection_runs
from .v8_native_overlap import STEPS
from .v8_sd_profile import HZ, ORDERS, observations


@dataclass(frozen=True)
class Policy:
    rows: int = 32
    check: int = 256
    reserve: int = 256
    retained: int = 256
    wire_pct: int = 100
    sd_blocked: bool = False
    cpu_speed: int = 1
    cpu_slow_pct: int = 0


class Chain:
    """FIFO SD and PI with one foreground consumer and exclusive leases."""

    # Fixed .355 control. The planner supplies capacity from the actual pool.
    landings = 2

    def __init__(self, calls, charges, retained, depth, order, policy, trace=None):
        self.calls, self.charges, self.retained = calls, charges, retained
        self.depth, self.order, self.policy, self.trace = depth, order, policy, trace
        self.now = self.next_sd = self.next_pi = 0
        self.sd = self.pi = None
        self.cart = set()
        self.rdram = set()
        self.ready = set()
        self.stats = Counter()

    def event(self, name, position):
        if self.trace is not None:
            self.trace.append([self.now, name, self.calls[position].index])

    def issue_sd(self):
        i = self.next_sd
        if self.pi is not None or self.sd is not None or i == len(self.calls) or len(self.cart) >= self.depth:
            return
        submit, wait, _, _ = self.calls[i].costs[self.order]
        self.now += submit
        reserve = min(self.policy.reserve, wait)
        self.sd = i, self.now+wait-reserve, reserve
        self.cart.add(i)
        self.next_sd += 1
        self.event("sd_issue", i)
        self.stats["sd_commands"] += 1
        self.stats["cart_peak"] = max(self.stats["cart_peak"], len(self.cart))

    def check_sd(self, wait):
        if self.pi is not None or self.sd is None:
            raise ValueError("SD status outside a legal control window")
        i, end, reserve = self.sd
        if not wait:
            self.now += self.policy.check
            self.stats["sd_checks"] += 1
            if self.now < end:
                self.event("sd_busy", i)
                return
        self.stats["sd_exposed"] += max(0, end-self.now)+reserve
        self.now = max(end, self.now)+reserve
        self.sd = None
        self.ready.add(i)
        self.event("sd_confirm", i)

    def issue_pi(self):
        i = self.next_pi
        if self.pi is not None or i not in self.ready or len(self.rdram) >= self.landings:
            return
        call = self.calls[i]
        key = (call.index, call.sectors)
        p = self.charges[key if key in self.charges else call.sectors][self.order]["charges"]["fast"]
        wire = p["pi_wait"]*self.policy.wire_pct//100
        setup = p["publish_cache"]+p["fast_arm"]+p["pi_issue"]+p["pi_wait"]-wire
        self.now += setup
        if self.policy.sd_blocked and self.sd is not None:
            j, end, join = self.sd
            if end > self.now:
                self.sd = j, end+wire, join
        self.rdram.add(i)
        self.ready.remove(i)
        self.pi = i, self.now+wire, p["fast_restore"]+p["tag_release"]
        self.next_pi += 1
        self.event("pi_issue", i)
        self.stats["pi_commands"] += 1
        self.stats["wire"] += wire
        self.stats["rdram_peak"] = max(self.stats["rdram_peak"], len(self.rdram))

    def check_pi(self, wait):
        i, end, restore = self.pi
        if not wait:
            self.now += self.policy.check
            self.stats["pi_checks"] += 1
            if self.now < end:
                self.event("pi_busy", i)
                return
        self.stats["pi_exposed"] += max(0, end-self.now)
        self.now = max(end, self.now)+restore
        self.pi = None
        self.cart.remove(i)
        self.event("pi_join_restore", i)

    def demand(self, i):
        if self.pi is not None:
            self.check_pi(True)
        if i in self.rdram:
            return
        self.issue_sd()
        if i not in self.ready:
            if self.sd is None or self.sd[0] != i:
                raise ValueError("demand SD order drift")
            self.check_sd(True)
        self.issue_sd()
        self.issue_pi()
        if self.pi is None or self.pi[0] != i:
            raise ValueError("demand PI order drift")
        self.check_pi(True)

    def progress(self):
        if self.pi is not None:
            self.check_pi(False)
            if self.pi is not None:
                return
        if self.sd is not None:
            self.check_sd(False)
        self.issue_sd()
        self.issue_pi()

    def math(self, work):
        if self.pi is not None:
            remaining = max(0, self.pi[1]-self.now)
            # CPU issue ticks per 100 wall ticks during the modeled PI service.
            rate = 100-self.policy.cpu_slow_pct
            slow = min(remaining, (100*work+rate-1)//rate)
            done = min(work, slow*rate//100)
            self.stats["pi_math_overlap"] += slow
            self.stats["cpu_stretch"] += slow-done
            self.now += slow-done
        self.now += work

    def run(self):
        for i, call in enumerate(self.calls):
            self.demand(i)
            if self.retained.get(call.index, 0):
                self.now += self.policy.retained
                self.stats["sector_copy_count"] += self.policy.retained
            self.issue_sd()
            # With an observed returned next SD, PI may issue at math entry.
            self.issue_pi()
            self.event("consume_begin", i)
            work = call.slots//(2*self.policy.cpu_speed)
            self.stats["work"] += work
            self.stats["serial_io"] += sum(call.costs[self.order][:3])
            self.stats["sd_service"] += call.costs[self.order][1]
            prev = 0
            for row in range(self.policy.rows, call.rows, self.policy.rows):
                if self.pi is None and self.sd is None:
                    break
                t = work*row//call.rows
                self.math(t-prev)
                prev = t
                self.progress()
            self.math(work-prev)
            self.rdram.remove(i)
            self.event("consume_end", i)
        if self.cart or self.rdram or self.ready or self.sd or self.pi:
            raise ValueError("chain ended with a live lease")
        if self.stats["sd_commands"] != len(self.calls) or self.stats["pi_commands"] != len(self.calls):
            raise ValueError("changed native command count")
        self.stats["io"] = self.now-self.stats["work"]
        s = self.stats
        serial_nonwire = s["serial_io"]-s["sd_service"]-s["wire"]
        checks = self.policy.check*(s["sd_checks"]+s["pi_checks"])
        if s["io"] != (serial_nonwire + s["sd_exposed"] + s["pi_exposed"] + checks
                       + s["sector_copy_count"] + s["cpu_stretch"]):
            raise ValueError("nonwire charges or overlap failed to close")
        self.stats["saved"] = self.stats["serial_io"]-self.stats["io"]
        return self.stats


def replay(parts, control, charges, retained, scope, depth, policy):
    phases = {}
    for phase, base in control.items():
        order_rows = []
        for order in range(len(ORDERS)):
            stats = Counter()
            for chunk in chains(parts.get(phase, ()), scope):
                row = Chain(chunk, charges, retained, depth, order, policy).run()
                for peak in ("cart_peak", "rdram_peak"):
                    stats[peak] = max(stats[peak], row.pop(peak))
                stats.update(row)
            order_rows.append(dict(stats, exposed=base["wall_by_order"][order]-stats["saved"]))
        phases[phase] = dict(orders=order_rows, exposed_s=mean(x["exposed"] for x in order_rows)/HZ)
    return dict(exposed_s=sum(x["exposed_s"] for x in phases.values()), phases=phases)


def assess(census, physical, tape, routes, scalar, reference, stream):
    charges = observations(physical)
    parts, control = projection_runs(census, charges, tape, routes, scalar)
    retained = {c["idx"]: c["retained"] for c in reference["transitions"]}
    controls = {}
    for scope in MODES:
        for name in (f"{scope}_2", f"{scope}_poll2", f"{scope}_poll3", f"{scope}_poll4"):
            source = stream["scenarios"][name]
            actual = calendar(parts, control, scope, source["slots"], **source["policy"])
            if actual != source:
                raise ValueError(f".349 control drift {name}")
            controls[name] = source["exposed_s"]
        quick = calendar(parts, control, scope, 2, speed=4, check=32, poll=256, reserve=256)
        if scope == "chain" and quick != stream["scenarios"]["chain_4x_poll2"]:
            raise ValueError("different .349 fast-CPU comparison")
        controls[f"{scope}_4x_poll2"] = quick["exposed_s"]
    nominal = Policy()
    cases = {
        "row32": nominal, "row32_blocked": Policy(sd_blocked=True),
        "row32_half_wire": Policy(wire_pct=50), "row32_slow_cpu_pi": Policy(cpu_slow_pct=20),
        "row32_blocked_half_wire_slow_cpu_pi": Policy(sd_blocked=True, wire_pct=50, cpu_slow_pct=20),
        "row32_expensive": Policy(check=1024, reserve=1024, retained=1024),
        "row32_4x_cpu": Policy(cpu_speed=4), "row32_4x_cpu_blocked": Policy(cpu_speed=4, sd_blocked=True),
        "row8_optimistic": Policy(rows=8, check=0, reserve=0, retained=0),
    }
    results, metrics = {}, {}
    for scope in MODES:
        for depth in (2, 3, 4, 8):
            for label, policy in cases.items():
                if depth > 2 and label not in ("row32", "row32_blocked"):
                    continue
                name = f"{scope}_{depth}_{label}"
                row = replay(parts, control, charges, retained, scope, depth, policy)
                row["policy"] = vars(policy)
                comparison = f"{scope}_4x_poll2" if policy.cpu_speed == 4 else f"{scope}_poll2"
                row["control"] = comparison
                row["delta_vs_poll2_s"] = row["exposed_s"]-controls[comparison]
                results[name] = row
                metrics[name+"_exposed_s"] = row["exposed_s"]
    chunk = next(ch for ch in chains(parts["decode1"], "chain") if len(ch) >= 10)
    trace = []
    witness = Chain(chunk, charges, retained, 2, 0, nominal, trace).run()
    from .v8_native_search import discover
    return dict(controls=controls, results=results, metrics=metrics,
                discovery=discover(census, physical, tape, routes, scalar),
                witness=dict(events=trace, counts=witness), evidence="SIM-UNVALIDATED",
                task="trial-dlq.12.45.24.355")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("census", "physical", "tape", "routes", "scalar", "reference", "stream", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()

    def load(p):
        return json.loads(p.read_text())

    score = assess(load(args.census), load(args.physical), args.tape.read_text(),
                   args.routes.read_text(), load(args.scalar), load(args.reference), load(args.stream))
    args.out.write_text(json.dumps(score, indent=2)+"\n")


if __name__ == "__main__":
    main()
