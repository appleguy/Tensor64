"""Replay native b18 SD merges with exclusive cart and RDRAM ownership."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

from .v8_native_buffers import PAGE, chains, projection_runs
from .v8_native_combined import Transfer, bindings, check_residency
from .v8_native_factorial import PHASES, rates, summarize, with_cpu
from .v8_native_overlap import bands
from .v8_native_rdram import Chain, Policy
from .v8_native_width import partition
from .v8_sd_answer import SECTOR, stages
from .v8_sd_profile import HZ, ORDERS, callbacks, observations

WORK = "trial-dlq.12.45.24.361"
WIDTHS = {"unmerged": 1, "tails128": 1, "select128": 1, "wire256": 2}


def width_pages(mode):
    if mode in WIDTHS:
        return WIDTHS[mode]
    if isinstance(mode, str) and mode.startswith("pages-"):
        value = int(mode[6:])
        if value > 0:
            return value
    raise ValueError(f"unrecognized transfer grouping {mode}")


@dataclass(frozen=True)
class Batch:
    indexes: tuple
    sectors: int
    seams: tuple

    @property
    def starts(self):
        return (self.sectors+PAGE-1)//PAGE


def batches(calls, transfers, mode):
    """Split at projection or permanent-owner changes before partitioning."""
    runs = []
    chunk = []
    for i, call in enumerate(calls):
        own = call.index in transfers
        if not chunk or own or calls[chunk[-1]].index in transfers or call.boundary != "within":
            chunk = []
            runs.append(chunk)
        chunk.append(i)
    for ids in runs:
        if transfers.get(calls[ids[0]].index, Transfer()).resident:
            continue
        if mode == "unmerged":
            groups = [(i,) for i in ids]
        else:
            at = ids[0]
            groups = []
            for group in partition([calls[i] for i in ids], width_pages(mode), "wire"):
                members = tuple(range(at, at+len(group)))
                # Demand-only fallback unless a prior known consumer could
                # cover the entire merged wait in both donor orders.
                if mode == "select128" and (not at or any(
                        calls[at-1].slots//2 < sum(c.costs[rep][1] for c in group)
                        for rep in range(len(group[0].costs)))):
                    groups.extend((i,) for i in members)
                else:
                    groups.append(members)
                at += len(group)
        for group in groups:
            total = 0
            seams = []
            for i in group:
                seams.append(int(total % PAGE+calls[i].sectors > PAGE))
                total += calls[i].sectors
            yield Batch(group, total, tuple(seams))


@dataclass(frozen=True)
class Terms:
    start_credit: int = 0
    extra_setup: int = 0
    seam: int = 0
    setup_shared: bool = True


def sd_price(rows, starts, terms):
    submit = rows[0][0] if terms.setup_shared else sum(c[0] for c in rows)
    submit += terms.extra_setup*(len(rows) > 1)
    wait = sum(c[1] for c in rows)-terms.start_credit*(len(rows)-starts)
    if wait < rows[0][1] or terms.start_credit > min(c[1] for c in rows):
        raise ValueError("startup credit exceeds removed donor wait")
    return submit, wait


class GroupChain(Chain):
    """Single outstanding SD submission, successful full writes before visibility."""

    def __init__(self, calls, charges, retained, order, policy, mode, terms, transfers, landings,
                 whole=(), trace=None, local_pi=False, depth=2, prepared=None):
        super().__init__(calls, charges, retained, depth, order, policy, trace)
        self.landings, self.terms, self.whole = landings, terms, whole
        self.local_pi = local_pi
        self.batches = list(batches(calls, transfers, mode)) if prepared is None else prepared
        self.source = {i: (batch, seam) for batch in self.batches
                       for i, seam in zip(batch.indexes, batch.seams, strict=True)}
        self.ready = set(range(len(calls)))-self.source.keys()
        self.partial = {}

    def cart_full(self):
        return len(self.cart) >= self.depth

    def issue_sd(self):
        if self.pi is not None or self.sd is not None or self.next_sd == len(self.batches) or self.cart_full():
            return
        batch = self.batches[self.next_sd]
        i = batch.indexes[0]
        rows = [self.calls[j].costs[self.order] for j in batch.indexes]
        submit, wait = sd_price(rows, batch.starts, self.terms)
        self.now += submit
        reserve = min(self.policy.reserve, wait)
        self.sd = i, self.now+wait-reserve, reserve
        self.partial[i] = batch
        self.cart.add(i)
        self.next_sd += 1
        self.event("sd_issue", i)
        self.stats.update(sd_commands=1, cmd18=batch.starts, sd_service=wait, sd_submit=submit,
                          sd_sectors=batch.sectors, merged=int(len(rows)>1),
                          first_ready_added=wait-rows[0][1],
                          before_first_sectors=batch.sectors-self.calls[i].sectors)
        self.stats["first_ready_max"] = max(self.stats["first_ready_max"], wait-rows[0][1])

    def check_sd(self, wait):
        i = self.sd[0]
        super().check_sd(wait)
        if self.sd is None:
            self.ready.update(self.partial.pop(i).indexes)

    def issue_pi(self):
        if len(self.rdram) >= self.landings:
            return
        i = self.next_pi
        if (self.local_pi and i > self.consumer and i < len(self.calls)
                and (self.calls[i].boundary != "within" or i not in self.source)):
            return
        if self.pi is None and i in self.ready and i not in self.source:
            host = self.calls[i].costs[self.order][0]
            self.now += host
            self.stats["resident_host"] += host
        super().issue_pi()
        if self.pi is None:
            return
        i, done, restore = self.pi
        # Parent may return early while an existing PI owns the engine.
        if i in self.charged_pi:
            return
        self.charged_pi.add(i)
        seam = self.source[i][1] if i in self.source else 0
        self.pi = i, done, restore+seam*self.terms.seam
        cost = self.calls[i].costs[self.order]
        self.stats.update(pi_seams=seam, seam_fee=seam*self.terms.seam,
                          pi_nonwire=cost[2]-cost[3]*self.policy.wire_pct//100)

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
        if i in self.source:
            group = self.source[i][0]
            if i == group.indexes[-1]:
                self.cart.remove(group.indexes[0])
        self.event("pi_join_restore", i)

    def retained_cost(self, i, call):
        return self.policy.retained if self.retained.get(call.index, 0) else 0

    def checkpoints(self, call, work):
        """Fixed .361 replay. Discovery supplies legal progress points per consumer."""
        if self.landings > 1 and call.index not in self.whole:
            for row in range(self.policy.rows, call.rows, self.policy.rows):
                if self.pi is None and self.sd is None:
                    break
                yield work*row//call.rows

    def run(self):
        self.charged_pi = set()
        for i, call in enumerate(self.calls):
            self.consumer = i
            self.demand(i)
            carry = self.retained_cost(i, call)
            if carry:
                self.now += carry
                self.stats["sector_copy_count"] += carry
            self.issue_sd()
            self.issue_pi()
            self.event("consume_begin", i)
            work = call.slots//(2*self.policy.cpu_speed)
            self.stats.update(work=work, pi_sectors=call.sectors)
            prev = 0
            for t in self.checkpoints(call, work):
                self.math(t-prev)
                prev = t
                self.progress()
            self.math(work-prev)
            self.rdram.remove(i)
            self.event("consume_end", i)
        s = self.stats
        if self.cart or self.partial or self.rdram or self.ready or self.sd or self.pi:
            raise ValueError("unretired source or landing")
        if s["pi_commands"] != len(self.calls) or s["sd_commands"] != len(self.batches):
            raise ValueError("changed callback or batch order")
        s["io"] = self.now-s["work"]
        s["checks"] = self.policy.check*(s["sd_checks"]+s["pi_checks"])
        s["sd_hidden"] = s["sd_service"]-s["sd_exposed"]
        s["pi_hidden"] = s["wire"]-s["pi_exposed"]
        if (min(s["sd_hidden"], s["pi_hidden"]) < 0 or s["io"] != sum(s[k] for k in (
                "sd_submit", "resident_host", "sd_exposed", "pi_nonwire", "pi_exposed", "checks",
                "sector_copy_count", "cpu_stretch", "seam_fee"))):
            raise ValueError("calendar does not close")
        return s


def replay(parts, base, control, clocks, retained, transfers, mode, terms, landings,
           scope="chain", stress=False, whole=(), local_pi=False):
    if landings == 1:
        policy = Policy(check=0, reserve=0, retained=0, sd_blocked=stress)
    else:
        policy = Policy(wire_pct=50, sd_blocked=True, cpu_slow_pct=20) if stress else Policy()
    phases = {}
    for p in PHASES:
        orders = []
        for rep in range(len(ORDERS)):
            stats = Counter()
            for chunk in chains(parts.get(p, ()), scope):
                r = GroupChain(chunk, clocks, retained, rep, policy, mode, terms, transfers,
                               landings, whole, local_pi=local_pi).run()
                for metric in ("first_ready_max", "rdram_peak"):
                    stats[metric] = max(stats[metric], r.pop(metric, 0))
                stats.update(r)
            background = control[p]["wall_by_order"][rep]-sum(
                sum(c.costs[rep][:3]) for c in parts.get(p, ()))
            stats["io_native"] = stats["io"]
            stats["io"] += background
            stats["partial"] = base[p]["orders"][rep]["work"]+stats["io"]
            orders.append(dict(stats))
        phases[p] = summarize(orders)
    sums = []
    for rep in range(len(ORDERS)):
        total = sum((Counter(phases[p]["orders"][rep]) for p in PHASES), Counter())
        for metric in ("first_ready_max", "rdram_peak"):
            total[metric] = max(phases[p]["orders"][rep].get(metric, 0) for p in PHASES)
        sums.append(dict(total))
    phases["all"] = summarize(sums)
    return phases


def verify_geometry(parts, ledger):
    for mode, control in (("tails128", "128KiB_wire"), ("wire256", "256KiB_wire")):
        for phase, calls in parts.items():
            groups = [g for chunk in chains(calls, "chain") for g in batches(chunk, {}, mode)]
            got = (len(groups), sum(g.starts for g in groups), sum(sum(g.seams) for g in groups))
            frozen = ledger["results"][control]["phases"][phase]
            want = (frozen["sc_reads"], frozen["cmd18"], frozen["extra_pi"])
            if got != want:
                raise ValueError(f".360 geometry differs: {mode} {phase}: {got} != {want}")


def assess(census, donor, tape, routes, scalar, stream, widths, resident, factorial, cpu):
    clocks = observations(donor)
    parts, control = projection_runs(census, clocks, tape, routes, scalar)
    verify_geometry(parts, widths)
    requests = list(stages(tape, routes, "b18", census["vocabulary"]))
    rows = list(callbacks(requests))
    work = bands(requests, scalar)
    retained = {r.index: work[r.file_call].retained for r in rows if r.file_call in work}
    binds = bindings(rows, work, 48, "page")
    check_residency(rows, binds, resident["variants"]["48-2-page"])
    if resident["variants"]["48-2-page"]["free_B"] < 2*PAGE*SECTOR:
        raise ValueError("48 MiB pins cannot be moved past widened active slots")
    score = dict(task=WORK, evidence="SIM-UNVALIDATED", hz=HZ, cases={}, metrics={})

    def run_group(parts, base, transfer, landings, scope, stress, whole, label, mode, credit, seam,
                  share, setup=0, local_pi=False):
        ticks = lambda us: round(us*HZ/1e6)
        terms = Terms(ticks(credit), ticks(setup), ticks(seam), share)
        case = replay(parts, base, control, clocks, retained, transfer, mode, terms, landings,
                      scope, stress, whole, local_pi)
        parms = dict(cart_slots=2, rdram_landings=landings, scope=scope, adverse=stress,
                     mode=mode, start_credit_us=credit, seam_us=seam, share_setup=share,
                     merged_setup_debit_us=setup, within_projection_stream_pi_only=local_pi)
        score["cases"][label] = dict(policy=parms, phases=case)
        return case

    for landings in (1, 2):
        for binding_name, transfer in (("cold", {}), ("pinned", binds)):
            base = factorial["grid"]["floor"][f"chain/{'48-2-page' if transfer else 'none'}/scalar"]
            prefix = f"{landings}rd/{binding_name}"
            run = lambda label, mode, credit, seam, share, setup=0, stress=False: run_group(
                parts, base, transfer, landings, "chain", stress, (), f"{prefix}/{label}",
                mode, credit, seam, share, setup)
            old = run("unmerged", "unmerged", 0, 0, True)
            if landings == 1:
                expected = base
            elif not transfer:
                expected = factorial["two_rdram_no_residency"]["floor/scalar"]["nominal"]
            else:
                expected = None
            if expected:
                for phase in PHASES:
                    actual = [r["io"] for r in old[phase]["orders"]]
                    if actual != [r["io"] for r in expected[phase]["orders"]]:
                        raise ValueError(f"published timing drift {prefix} {phase}")
            if landings == 1 and not transfer and abs(
                    old["all"]["seconds"]["io"]-stream["scenarios"]["chain_2"]["exposed_s"]) > 1e-8:
                raise ValueError(".349 timing drift")

            for mode in ("tails128", "select128", "wire256"):
                for credit in (0, 100, 250, 500):
                    # Compare the same payload with full setup credit and with none.
                    for share in (True, False):
                        run(f"{mode}/{credit}us/{'shared' if share else 'full'}", mode, credit, 25, share)
                run(f"{mode}/250us/full-plus50", mode, 250, 25, False, 50)
                run(f"{mode}/adverse", mode, 250, 100, False, 50, stress=True)
            run("wire256/250us/shared-seam100", "wire256", 250, 100, True)
            run("unmerged/adverse", "unmerged", 0, 0, True, stress=True)

    # Focused combined comparison on the unchanged projection shapes.
    price, _ = rates(cpu)
    adjusted, _ = with_cpu(parts, rows, work, requests, "restricted", "whole", price)
    original_slots = {c.index: c.slots for phase in parts.values() for c in phase}
    whole = {c.index for phase in adjusted.values() for c in phase if c.slots != original_slots[c.index]}
    base = factorial["grid"]["restricted"]["chain/48-2-page/whole"]
    for donors in ("chain", "routed"):
        for landings in (1, 2):
            for stress in (False, True):
                for mode in ("unmerged", "select128"):
                    label = f"restricted/{landings}rd/pinned/{donors}/{mode}/{'adverse' if stress else 'nominal'}"
                    run_group(adjusted, base, binds, landings, donors, stress, whole, label, mode,
                              250 if mode != "unmerged" else 0, 0, not stress,
                              50 if stress and mode != "unmerged" else 0)
                    if landings == 2:
                        run_group(adjusted, base, binds, landings, donors, stress, whole,
                                  label+"/local-pi", mode, 250 if mode != "unmerged" else 0, 0,
                                  not stress, 50 if stress and mode != "unmerged" else 0, local_pi=True)
    for k, c in score["cases"].items():
        r = c["phases"]["all"]
        alias = k.replace("/", "_")
        score["metrics"][alias+"_io_s"] = r["seconds"]["io"]
        score["metrics"][alias+"_sd_envelope_s"] = r["mean"]["sd_service"]/HZ
    from .v8_native_search import discover
    score["discovery"] = discover(census, donor, tape, routes, scalar)
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("census", "donor", "tape", "routes", "scalar", "stream", "widths", "resident",
              "factorial", "cpu", "out"):
        parser.add_argument(k, type=Path)
    args = vars(parser.parse_args())
    out = args.pop("out")
    result = assess(**{k: p.read_text() if k in ("tape", "routes") else json.loads(p.read_text())
                       for k, p in args.items()})
    result["inputs"] = {k: str(p) for k, p in args.items()}
    out.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
