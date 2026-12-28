"""Generate buffer schedules for the stock SD -> PI -> consumer path.

The reader provides ordered jobs, routing boundaries and actual charges. This
module expands its implementation into plans and replays them with Tick's
native lease calendar. No issue decision inspects a pending completion time.
"""
from collections import Counter, defaultdict
from bisect import bisect_left
from dataclasses import asdict, dataclass, replace
from itertools import product
from time import perf_counter, process_time

from .buffer_planning import Budget, check_coverage, disjoint, frontier, intervals, slots, widths
from . import buffer_timeline, v8_native_holes as holes
from .v8_native_buffers import MODES, PAGE, chains, projection_runs
from .v8_native_combined import Transfer
from .v8_native_rdram import Policy
from .v8_native_width_overlap import GroupChain, Terms, batches, width_pages
from .v8_sd_answer import BAND, SECTOR, stages
from .v8_sd_profile import HZ, ORDERS, callbacks, observations

PAGE_B = PAGE*SECTOR
# complete rows per progress point. 0 means no probes, negative uses the
# opposite measured order to estimate a first probe (then retry on rows).
PREDICT = -1


@dataclass(frozen=True)
class Plan:
    cart: int
    ram: int
    period: int
    entry: bool
    issue: str = "earliest"
    burst: int = 1
    pi: str = "available"
    skip_short: bool = False


def memory(cart, ram, *, retain=True, extra=()):
    """Only truly empty aligned pages can become scratch. Never infer free heap."""
    page = cart["page_B"]
    if page != PAGE_B:
        raise ValueError("different callback page geometry")
    grant = tuple(cart["conditional_grant"])
    if any(lo < grant[1] and hi > grant[0] for lo, hi, _ in cart["reservations"]):
        raise ValueError("grant overlaps another cartridge owner")
    if (len(grant) != 2 or grant[0] < 0 or grant[1] > 0x03800000 or
            grant[0] >= grant[1] or any(a % page for a in grant)):
        raise ValueError("unusable cartridge aperture")
    seen = set()
    used = list(extra)
    for row in cart["manifest"] if retain else ():
        a = row["offset"]
        b = a+row["sectors"]*SECTOR
        key = row["file_sector"], row["sectors"]
        if (key in seen or a % SECTOR or not grant[0] <= a < b <= grant[1]
                or a//page != (b-1)//page):
            raise ValueError("invalid resident span")
        seen.add(key)
        used.append((a, b))
    if any(not grant[0] <= a < b <= grant[1] for a, b in used):
        raise ValueError("outside granted cartridge range")
    free = tuple(slots((grant,), used, page, page))
    active = tuple(cart["scratch"])
    if len(set(active)) != len(active) or not set(active).issubset(free):
        raise ValueError("lost a linked scratch page")
    linked = ram["linked"]
    def span(pair):
        return tuple(int(x, 0) if isinstance(x, str) else x for x in pair)
    # The labels are from the legacy ELF reader. A new linker can supply any
    # number of disjoint ranges via landings, including a single large pool.
    regions = (linked["landings"] if "landings" in linked else
               [linked[k] for k in ("primary", "secondary") if k in linked])
    regions = tuple(map(span, regions))
    if "guarded_secondary" in linked and "landings" not in linked:
        lo, hi = span(linked["guarded_secondary"])
        a, b = span(linked["secondary"])
        if not lo < a < b < hi:
            raise ValueError("missing secondary guard")
        disjoint([span(linked["primary"]), (lo, hi)])
    size = BAND+SECTOR
    choices = tuple(slots(regions, (), size, 16))
    return Budget(active+tuple(v for v in free if v not in active), choices,
                  page, size, "conditional map and linked RDRAM")


def pinned(calls, manifest):
    """First occurrence fills the exact address. A hit needs PI but no SD."""
    mapping = {(r["file_sector"], r["sectors"]): r["offset"] for r in manifest}
    ready = set()
    transfers = {}
    for call in calls:
        key = call.sector, call.sectors
        if key in mapping:
            transfers[call.index] = Transfer(key in ready)
            ready.add(key)
    if ready != set(mapping):
        raise ValueError("unseen resident span")
    return transfers


class PlannedChain(GroupChain):
    """Charge the same calendar at different issue points and capacities."""

    def __init__(self, calls, clocks, retained, order, policy, plan, *,
                 mode="unmerged", terms=Terms(), transfers=None, steps=None, trace=None,
                 prepared=None, legacy_carry=False):
        if (min(plan.ram, plan.cart, plan.burst, policy.cpu_speed) < 1 or
                plan.issue not in ("demand", "drained", "next", "earliest") or
                plan.pi not in ("demand", "local", "available") or plan.period < PREDICT):
            raise ValueError("invalid plan")
        self.plan = plan
        self.legacy_carry = legacy_carry
        self.steps = steps or {}
        self.fixed = transfers or {}
        self.scratch = set()
        self.live = {}
        self.predicted = {}
        self.detail = trace
        super().__init__(calls, clocks, retained, order, policy, mode, terms, self.fixed,
                         plan.ram, trace=trace, depth=plan.cart, prepared=prepared)
        self.fixed_batches = {i for i, c in enumerate(calls) if c.index in self.fixed}

    def cart_full(self):
        if self.batches[self.next_sd].indexes[0] in self.fixed_batches:
            return False
        if len(self.scratch) >= self.depth:
            self.stats["cart_limited"] += 1
            return True
        return False

    def issue_sd(self):
        if self.sd is not None or self.pi is not None or self.next_sd == len(self.batches):
            if self.detail is not None and self.next_sd < len(self.batches):
                self.stats["denied_sd_pi_owner" if self.pi else "denied_sd_inflight"] += 1
            return
        group = self.batches[self.next_sd]
        i = group.indexes[0]
        if i > self.consumer:
            if (self.plan.issue == "demand" or
                    self.plan.issue == "drained" and self.next_pi <= self.consumer or
                    self.plan.issue == "next" and i > self.consumer+1):
                if self.detail is not None:
                    self.stats["denied_sd_issue_policy"] += 1
                return
        start = self.now
        super().issue_sd()
        if self.sd is None:
            return
        if i not in self.fixed_batches:
            self.scratch.add(i)
            self.stats["cart_peak"] = max(self.stats["cart_peak"], len(self.scratch))
            if self.detail is not None:
                # A merged source remains live through the final PI reader.
                slot = min(set(range(self.depth))-set(self.live.values()))
                self.live[i] = slot
                self.detail.insert(-1, [start, "cart_acquire", self.calls[i].index, slot])
        else:
            self.stats["cold_fill"] += 1
        if self.plan.period == PREDICT:
            # The comparison donor is a planning hint, never a grant. One
            # measured order alone cannot supply this type of predictor.
            rows = [self.calls[j].costs[1-self.order] for j in group.indexes]
            cost = sum(r[1] for r in rows)-self.terms.start_credit*(len(rows)-group.starts)
            self.predicted["sd"] = self.now+max(0, cost-self.policy.reserve)

    def issue_pi(self):
        i = self.next_pi
        if self.pi is not None or i >= len(self.calls) or i not in self.ready:
            if self.detail is not None and i < len(self.calls):
                self.stats["denied_pi_inflight" if self.pi else "denied_pi_source"] += 1
            return
        if i > self.consumer:
            if self.plan.pi == "demand" or (self.plan.pi == "local" and (
                    i != self.consumer+1 or self.calls[i].boundary != "within"
                    or not self.steps.get(self.calls[self.consumer].index, 1))):
                if self.detail is not None:
                    self.stats["denied_pi_issue_policy"] += 1
                return
        if self.detail is not None and len(self.rdram) >= self.landings:
            self.stats["denied_pi_live_landing"] += 1
        prior = self.sd
        acquire = self.now
        super().issue_pi()
        if self.pi is None:
            return
        if prior and self.sd:
            self.stats["sd_stretch"] += self.sd[1]-prior[1]
        c = self.calls[i]
        if self.plan.period == PREDICT:
            self.predicted["pi"] = self.now+c.costs[1-self.order][3]*self.policy.wire_pct//100
        if i not in self.source:
            self.stats["resident_hits"] += 1
        if i > self.consumer:
            self.stats["async_pi"] += 1
        if self.detail is not None:
            self.detail.insert(-1, [acquire, "ram_acquire", c.index, i % self.landings])
            self.detail.insert(-1, [self.now, "pi_source", c.index,
                                "hit" if i not in self.source else
                                "fill" if i in self.fixed_batches else "scratch",
                                self.calls[self.source[i][0].indexes[0]].index if i in self.source else c.index])

    def check_pi(self, wait):
        i, _, restore = self.pi
        super().check_pi(wait)
        if self.pi is None:
            if self.detail is not None:
                self.detail.insert(-1, [self.now-restore, "pi_idle", self.calls[i].index])
            if i in self.source:
                group = self.source[i][0]
                first = group.indexes[0]
                if i == group.indexes[-1] and first not in self.fixed_batches:
                    self.scratch.remove(first)
                    if self.detail is not None:
                        self.detail.append([self.now, "cart_release", self.calls[first].index,
                                            self.live.pop(first)])

    def retained_cost(self, i, call):
        if not self.legacy_carry or not self.retained.get(call.index):
            return 0
        if self.detail is not None:
            self.detail.append([self.now+self.policy.retained, "carry_done", call.index])
        self.stats["carry_copies"] += 1
        return self.policy.retained

    def demand(self, i):
        # A third landing can have PI outstanding for a later consumer.
        # The current request grants no free status check on that transfer.
        self.older_pi = self.pi is not None and self.pi[0] != i
        # Even one landing slides the previous tail to offset zero. With
        # distinct landings the PI payload starts one sector past that copy.
        if not self.legacy_carry and self.retained.get(self.calls[i].index):
            self.now += self.policy.retained
            self.stats.update(carry_copies=1, sector_copy_count=self.policy.retained)
            self.event("carry_done", i)
        if self.older_pi:
            if i not in self.rdram or self.pi[0] <= i:
                raise ValueError("out-of-order demand")
            return
        super().demand(i)

    def progress(self):
        # A short paid burst can rescue a narrow missed observation. Never
        # spin on a future job after successfully retiring the prior ticket.
        left = self.plan.burst
        while left:
            left -= 1
            before = self.stats["sd_checks"]+self.stats["pi_checks"]
            tickets = self.next_sd, self.next_pi
            active = self.pi or self.sd
            super().progress()
            if (self.next_sd, self.next_pi) != tickets or (self.sd is None and self.pi is None):
                break
            if self.stats["sd_checks"]+self.stats["pi_checks"] == before:
                break
            # This burst already committed to paying up to 'left' repeated
            # probes. Skip only provable, identical BUSY returns. Traced
            # validation enumerates every poll, including the last failure.
            charge = self.policy.check
            if (left and charge and self.detail is None and active is (self.pi or self.sd)):
                repeats = min(left, max(0, (active[1]-self.now-1)//charge))
                self.now += repeats*charge
                self.stats["pi_checks" if self.pi else "sd_checks"] += repeats
                left -= repeats

    def checkpoints(self, call, work):
        count = self.steps.get(call.index, call.rows)
        offsets = count if isinstance(count, tuple) else None
        if offsets:
            count = len(offsets)
        # A short successor may cost less than the probe itself. Never use
        # its current end time to decide this. Retain the unfiltered arm.
        if self.plan.skip_short and self.next_pi < len(self.calls):
            donor = self.calls[self.next_pi].costs
            if len(donor) != 2:
                raise ValueError("probe hint needs the opposite price sample")
            if donor[1-self.order][3]*self.policy.wire_pct//100 <= self.policy.check:
                return
        if self.plan.entry and ((self.sd is not None and self.pi is None)
                                or (getattr(self, "older_pi", False)
                                    and self.next_pi < len(self.calls))):
            self.stats["entry_checks"] += 1
            yield 0
        if not self.plan.period or count < 2:
            return
        step = elapsed = 0
        while self.pi is not None or self.sd is not None:
            if self.plan.period == PREDICT:
                if not work:
                    return
                # Estimate the next useful consumer boundary. Use integer
                # work elapsed and the other order, not the pending end tick.
                until = self.predicted["pi" if self.pi else "sd"]-self.now
                if offsets:
                    target = -(-(elapsed+until)*offsets[-1]//work)
                    step = max(step+1, bisect_left(offsets, target)+1)
                else:
                    step = max(step+1, -(-(elapsed+until)*count//work))
            else:
                step += self.plan.period
            if step >= count:
                return
            elapsed = work*offsets[step-1]//offsets[-1] if offsets else work*step//count
            yield elapsed

    def run(self):
        stats = super().run()
        if self.scratch or self.live:
            raise ValueError("unretired scratch page")
        stats["sd_occupied"] = stats["sd_service"]+stats["sd_stretch"]
        return stats

@dataclass
class Reader:
    """A repeatable, measured-order program with explicit nonprojection time."""
    parts: dict
    clocks: dict
    retained: dict
    steps: dict
    background: tuple
    other_work: int
    bytes_outside: int
    addresses: dict

    def ordered(self):
        return tuple(c for phase in self.parts.values() for c in phase)


def reader(census, physical, tape, routes, scalar, q4=None):
    from .v8_native_overlap import bands
    from .v8_native_factorial import rates, with_cpu

    clocks = observations(physical)
    parts, control = projection_runs(census, clocks, tape, routes, scalar)
    requests = list(stages(tape, routes, "b18", census["vocabulary"]))
    rows = list(callbacks(requests))
    jobs = bands(requests, scalar)
    by_index = {r.index: jobs[r.file_call] for r in rows if r.file_call in jobs}
    retained = {k: v.retained for k, v in by_index.items()}
    background = tuple(sum(b["wall_by_order"][rep] for b in control.values()) -
                       sum(sum(c.costs[rep][:3]) for calls in parts.values() for c in calls)
                       for rep in range(len(ORDERS)))
    outside = sum(r.sectors for r in rows)-sum(c.sectors for p in parts.values() for c in p)
    other = scalar["issue_slots"]//2-sum(c.slots//2 for p in parts.values() for c in p)
    if min(*background, other, outside) < 0:
        raise ValueError("overlapping foreground and background charges")
    # Compare matched CPU anchors only. Whole-band pairs expose complete rows
    # within each traversal. Stripe32 V has no checkpoint in this reader.
    if q4:
        clocks_cpu, _ = rates(q4[0])
        parts, _ = with_cpu(parts, rows, jobs, requests, "restricted", q4[1], clocks_cpu)
    steps = {}
    for part in parts.values():
        for c in part:
            b = by_index[c.index]
            if b.item == "v":
                steps[c.index] = 0
            elif q4 and q4[1] == "whole" and b.slots != c.slots:
                steps[c.index] = c.rows*((b.jobs+1)//2)
    return Reader(dict(parts), clocks, retained, steps, background, other,
                  outside*SECTOR, {})


@dataclass(frozen=True)
class Variant:
    scope: str
    merge: str = "unmerged"
    policy: Policy = Policy()
    terms: Terms = Terms()
    physical_fences: bool = True
    legacy_carry: bool = False


@dataclass
class Program:
    groups: tuple
    reader: Reader
    transfers: dict
    budget: Budget
    variant: Variant
    span: int
    longest: int
    batches: dict


def compile_program(source, budget, variant, transfers=None):
    """Fold exact shape repetitions only inside a common price/ownership case."""
    transfers = transfers or {}
    seen = {}
    peak_steps = longest = 0
    steps = source.steps if variant.physical_fences else {}
    for phase in source.parts.values():
        for chunk in chains(phase, variant.scope):
            longest = max(longest, len(chunk))
            key = []
            for i, c in enumerate(chunk):
                before = chunk[i-1] if i else None
                count = steps.get(c.index, c.rows)
                if isinstance(count, tuple):
                    if not count or any(type(x) is not int or x <= y for x,y in zip(count,(0,)+count)):
                        raise ValueError("invalid consumer progress")
                    nsteps = len(count)
                else:
                    nsteps = count
                peak_steps = max(peak_steps, nsteps)
                if (c.sectors < 1 or c.rows < 1 or c.slots < 0 or nsteps < 0 or
                        c.sectors*SECTOR > budget.page_bytes or
                        c.sectors*SECTOR+source.retained.get(c.index, 0) > budget.landing_bytes):
                    raise ValueError("callback exceeds its actual landing")
                kind = transfers.get(c.index)
                # Equal wire and wall totals can still hide a different
                # cache setup vs restore split. Never coalesce those jobs.
                price = source.clocks.get((c.index,c.sectors),source.clocks.get(c.sectors,()))
                split = tuple(rep["charges"]["fast"]["fast_restore"]+
                              rep["charges"]["fast"]["tag_release"] for rep in price)
                key.append((c.sectors, c.slots, c.rows, count, c.costs, c.boundary,
                            source.retained.get(c.index, 0), kind, split,
                            bool(i and before.sector+before.sectors == c.sector)))
            signature = tuple(key)
            if signature not in seen:
                seen[signature] = [tuple(chunk), 0]
            seen[signature][1] += 1
    if not seen:
        raise ValueError("no usable reader events")
    if width_pages(variant.merge)*PAGE_B > budget.page_bytes:
        raise ValueError("wider groups need explicit contiguous slots")
    if variant.merge != "unmerged" and any(v % PAGE_B for v in budget.cart):
        raise ValueError("misaligned SD staging slot")
    prepared = {group[0].index: tuple(batches(group, transfers, variant.merge))
                for group, _ in seen.values()}
    if any(g.sectors*SECTOR > budget.page_bytes for group in prepared.values() for g in group):
        raise ValueError("SD acquisition too large for scratch")
    return Program(tuple(seen.values()), source, transfers, budget, variant,
                   max(1, peak_steps), longest, prepared)


PEAKS = {"cart_peak", "rdram_peak", "first_ready_max"}


def replay(program, plan, *, trace=None, reusable=None):
    """Reprice both physical orders, including work outside the searched spans."""
    source = program.reader
    v = program.variant
    if plan.cart > len(program.budget.cart) or plan.ram > len(program.budget.ram):
        raise ValueError("insufficient granted storage")
    result = []
    for order, background in enumerate(source.background):
        totals = Counter()
        for chunk, n in program.groups:
            # Once this exact shape needed no extra page, larger depths
            # preserve its whole trace. This cache lives for one fixed policy.
            key = order, chunk[0].index
            stats = reusable.get(key) if reusable is not None else None
            if stats is None:
                machine = PlannedChain(chunk, source.clocks, source.retained, order, v.policy,
                                       plan, mode=v.merge, terms=v.terms, transfers=program.transfers,
                                       steps=source.steps if v.physical_fences else {}, trace=trace,
                                       prepared=program.batches[chunk[0].index],
                                       legacy_carry=v.legacy_carry)
                stats = machine.run()
                if reusable is not None and not stats["cart_limited"]:
                    reusable[key] = stats
            for key, value in stats.items():
                if key in PEAKS:
                    totals[key] = max(totals[key], value)
                else:
                    totals[key] += n*value
        totals["io"] += background
        totals["work"] += source.other_work//v.policy.cpu_speed
        totals["partial"] = totals["work"]+totals["io"]
        totals["sd_bytes"] = totals["sd_sectors"]*SECTOR+source.bytes_outside
        totals["pi_bytes"] = totals["pi_sectors"]*SECTOR+source.bytes_outside
        totals["foreground"] = totals["io"]-totals["pi_exposed"]-totals["sd_exposed"]
        result.append(totals)
    return result


def summary(plan, orders):
    def avg(key):
        return sum(o[key] for o in orders)/len(orders)
    def peak(key):
        return max(o[key] for o in orders)
    return dict(plan=asdict(plan), partial=avg("partial"), io=avg("io"),
                samples=[o["partial"] for o in orders], worst=max(
        o["partial"] for o in orders), occupancy=avg("sd_occupied"), wire=avg("wire"),
        foreground=avg("foreground"), checks=avg("checks"), sd=avg("sd_bytes"),
        pi_pieces=avg("pi_commands")+avg("pi_seams"), carries=avg("carry_copies"),
        carry_ticks=avg("sector_copy_count"), seam_ticks=avg("seam_fee"),
        service=avg("sd_service"), cpu_stretch=avg("cpu_stretch"),
        pi=avg("pi_bytes"), starts=avg("cmd18"), submissions=avg("sd_commands"),
        cart=plan.cart, ram=plan.ram, cart_peak=peak("cart_peak"),
        ram_peak=peak("rdram_peak"), busy=peak("cart_limited"), cpu=avg("work"),
        sd_hidden=avg("sd_hidden"), pi_hidden=avg("pi_hidden"))


def schedules(program, exhaustive=False, through=None):
    """Generate actions, never derive the menu from the implementation under test."""
    max_lands = min(program.longest, len(program.budget.ram))
    periods = intervals([program.span], exhaustive)
    if through is not None:
        if through < 1 or exhaustive:
            raise ValueError("use either all periods or a positive dense prefix")
        periods = tuple(sorted(set(periods) | set(range(min(program.span, through+1)))))
    if len(program.reader.background) == 2:
        periods += (PREDICT,)
    short = len(program.reader.background) == 2 and any(
        x[3]*program.variant.policy.wire_pct//100 <= program.variant.policy.check
        for group, _ in program.groups for c in group for x in c.costs)
    for ram in range(1, max_lands+1):
        yield Plan(1, ram, 0, False, "demand", pi="demand")
        yield Plan(1, ram, 0, False, "drained")
        for period in periods:
            for entry in (False, True):
                plan = Plan(1, ram, period, entry)
                yield plan
                if short and (period or entry):
                    yield replace(plan, skip_short=True)
                if period in (0, PREDICT, 1) or exhaustive or through:
                    yield replace(plan, issue="next", pi="local")
                    if ram > 1:
                        # Keep command timing independent of the PI source
                        # and offer policy. These are distinct constraints.
                        yield replace(plan, pi="local")
                        yield replace(plan, issue="next")
                if ((entry and not period) or period == PREDICT or
                        (period > 0 and (exhaustive or through) and period & (period-1) == 0)):
                    # A second status read at entry can catch a just-issued
                    # transfer even when no interior checkpoints exist.
                    # An unrelated short PI must not cap the next one's gain.
                    cost = program.variant.policy.check
                    limit = max(x[3] for chunk, _ in program.groups
                                for c in chunk for x in c.costs)
                    burst = 2
                    while cost and (burst-1)*cost <= limit:
                        yield replace(plan, burst=burst)
                        burst *= 2


def sweep(program, plan):
    """Grow until an entire replay makes no request for another scratch page.

    No allocation-dependent clock is changed by adding one interchangeable
    slot. Without a denied issue the trace therefore replays identically at
    *every* higher depth. This equivalence is local to the plan and scenario.
    """
    rows, reusable = [], {}
    cap = min(len(program.budget.cart), program.longest)
    for n in range(1, cap+1):
        candidate = replace(plan, cart=n)
        record = summary(candidate, replay(program, candidate, reusable=reusable))
        rows.append(record)
        if not record["busy"]:
            record["equivalent_through"] = cap
            break
    return rows


OBJECTIVES = ("partial", "worst", "sd", "pi", "starts", "submissions", "occupancy",
              "wire", "foreground", "cpu", "cart", "ram", "pi_pieces", "checks", "cpu_stretch",
              "service", "carry_ticks", "seam_ticks")


def _phase_account(stats):
    """Partition foreground costs. Denied calls count opportunities, never durations."""
    costs = {k:stats[k] for k in ("work","sd_submit","sd_exposed","resident_host",
                                  "pi_nonwire","pi_exposed","checks","sector_copy_count",
                                  "cpu_stretch","seam_fee")}
    if sum(costs.values()) != stats["io"]+stats["work"]:
        raise ValueError("foreground accounting mismatch")
    return dict(foreground_ticks=costs,
                parallel_ticks={k:stats[k] for k in ("sd_service","sd_hidden","sd_stretch",
                                                     "wire","pi_hidden","pi_math_overlap")},
                denied_attempts={**{k:n for k,n in stats.items() if k.startswith("denied_")},
                                 "denied_sd_live_page":stats["cart_limited"]})


def certify(program, plan, orders):
    """Replay the actual uncompressed callbacks, including last use and carry.

    Search may merge repeated shapes. This independent pass verifies the
    selected plan against the entire ordered input and the placement map.
    """
    source, v = program.reader, program.variant
    proof = []
    for order, reference in enumerate(orders):
        total = Counter()
        peaks = Counter()
        examples = {}
        published = {}
        phases = {}
        for name, phase in source.parts.items():
            measurements = Counter()
            for chunk in chains(phase, v.scope):
                events = []
                machine = PlannedChain(chunk, source.clocks, source.retained, order, v.policy,
                                       plan, mode=v.merge, terms=v.terms, transfers=program.transfers,
                                       steps=source.steps if v.physical_fences else {}, trace=events,
                                       legacy_carry=v.legacy_carry)
                clocks = machine.run()
                measurements.update(clocks)
                checked = buffer_timeline.verify(events, chunk, plan, program.budget, source.retained,
                                                 source.addresses, program.transfers, SECTOR)
                total.update(checked["counts"])
                total.update(io=clocks["io"], work=clocks["work"])
                for k, value in checked["peaks"].items():
                    peaks[k] = max(peaks[k], value)
                for k, value in checked["examples"].items():
                    examples.setdefault(k, value)
                for c in chunk:
                    binding = program.transfers.get(c.index)
                    if binding is None:
                        continue
                    addr = source.addresses[c.index]
                    if binding.resident:
                        if published.get(addr) != (c.sector,c.sectors):
                            raise ValueError("unpublished or stale hit")
                    elif addr in published:
                        raise ValueError("resident address reused")
                    else:
                        published[addr] = (c.sector,c.sectors)
            phases[name] = _phase_account(measurements)
        total["io"] += source.background[order]
        total["work"] += source.other_work//v.policy.cpu_speed
        total["sd_bytes"] += source.bytes_outside
        total["pi_bytes"] += source.bytes_outside
        if total["pi_pieces"] != reference["pi_commands"]+reference["pi_seams"]:
            raise ValueError("PI pieces disagree with physical addresses")
        if total["carries"] != reference.get("carry_copies", 0):
            raise ValueError("retained sectors disagree with replay")
        for got, expected in (("work","work"), ("io","io"), ("pi_transfers","pi_commands"),
                              ("card_starts","cmd18"),
                              ("commands","sd_commands"), ("pi_bytes","pi_bytes"),
                              ("sd_bytes","sd_bytes"), ("hit","resident_hits"), ("fill","cold_fill")):
            if total[got] != reference[expected]:
                raise ValueError(f"unfolded replay differs: {got}={total[got]} vs {reference[expected]}")
        outside = dict(io=source.background[order],work=source.other_work//v.policy.cpu_speed)
        if (sum(sum(p["foreground_ticks"].values()) for p in phases.values())
                + sum(outside.values()) != total["io"]+total["work"]):
            raise ValueError("phase ledger does not cover full modeled schedule")
        proof.append(dict(totals=dict(total), peaks=dict(peaks), examples=examples,
                          phases=phases, outside_projection_ticks=outside))
    return proof


def rank(program, results, requested):
    rows = [r for group in results for r in group]
    keys = {Plan(**r["plan"]) for r in rows}
    check_coverage(keys, requested)
    bound = min(program.longest, len(program.budget.cart))
    # Independently check all resource pairs even if the policy generator was
    # accidentally changed. Reject a silent fallback to a linked baseline.
    complete = {}
    for r in rows:
        base = replace(Plan(**r["plan"]), cart=1)
        if r["cart"] != complete.get(base, 0)+1:
            raise ValueError("missing allocation without an equivalence")
        complete[base] = r["cart"] if r["busy"] else r.get("equivalent_through", r["cart"])
    if any(complete[base] != bound for base in requested):
        raise ValueError("incomplete resource frontier")
    dimensions = set(program.budget.dimensions(program.longest))
    check_coverage({p.ram for p in requested}, {r for _,r in dimensions})
    required = {(c, r) for c, r in dimensions if c <= 2}
    # Include the explicit (2,2) price even when its timing is equivalent.
    missing = required-{(r["cart"], r["ram"]) for r in rows}
    for c, r in sorted(missing):
        plan = Plan(c, r, 1 if program.span > 1 else 0, True)
        rows.append(summary(plan, replay(program, plan)))
    actual = {(r["cart"], r["ram"]) for r in rows}
    check_coverage(actual, required)
    if program.span > 1:
        check_coverage({(r["plan"]["entry"], r["plan"]["period"] > 0)
                        for r in rows if r["plan"]["issue"] == "earliest"},
                       product((False, True), repeat=2))
    def best(candidates):
        return min(candidates, key=lambda x: tuple(x[k] for k in OBJECTIVES))
    # A non-blocked trace is still eligible at *all* higher depths. Without
    # it a slower explicit row can incorrectly win that capacity's ranking.
    exact = defaultdict(list)
    for row in rows:
        exact[row["ram"], row["cart"]].append(row)
    best_by = {}
    for l in sorted({r for _,r in dimensions}):
        inherited = None
        for c in range(1,bound+1):
            active = exact[l,c]
            if inherited is not None:
                active.append(inherited)
            winner = best(active)
            allocation = dict(winner, cart=c, plan=dict(winner["plan"], cart=c))
            if c != winner["cart"]:
                allocation["equivalent_from"] = winner["cart"]
            best_by[f"{c}x{l}"] = allocation
            inherited = min((x for x in active if x.get("equivalent_through", c) > c),
                            key=lambda x: tuple(x[k] for k in OBJECTIVES), default=None)
    ranked = dict(sorted(best_by.items(), key=lambda p: tuple(p[1][k] for k in OBJECTIVES)))
    placement = buffer_timeline.select(ranked, program.budget, len(program.reader.background))
    pick = ranked[placement["geometry"]]
    if pick["partial"] != best(rows)["partial"]:
        raise ValueError("shared planner and schedule ranking disagree")
    selected = Plan(**pick["plan"])
    orders = replay(program, selected)
    witness = certify(program, selected, orders)
    validation = []
    if len(orders) == 2:
        # Select a fixed policy on one donor and replay on the other.
        # Exclude all rules that consulted the opposite timing order.
        fixed = [x for x in rows if x["plan"]["period"] != PREDICT and not x["plan"]["skip_short"]]
        for train in range(2):
            winner = min(fixed, key=lambda x:(x["samples"][train], x["cart"], x["ram"]))
            other = 1-train
            validation.append(dict(train=train, test=other, plan=winner["plan"],
                                   test_ticks=winner["samples"][other],
                                   regret_ticks=winner["samples"][other]-
                                   min(x["samples"][other] for x in fixed)))
    return dict(best=pick, orders=orders, placement=placement, witness=witness,
                cross_order=validation,
                allocations=best_by, pareto=frontier(rows, OBJECTIVES),
                evaluated=len(rows), strategies=len(requested),
                capacity_equivalents=sum(r.get("equivalent_through", r["cart"])-r["cart"]
                                         for r in rows)-len(missing),
                cart_budget=len(program.budget.cart), ram_budget=len(program.budget.ram),
                basis=program.budget.source, ticks_per_second=HZ,
                shapes=len(program.groups), largest_chain=program.longest,
                raw_calls=sum(len(chunk)*n for chunk, n in program.groups),
                longest_consumer=program.span)


def search(program, exhaustive=False):
    menu = tuple(schedules(program, exhaustive))
    return rank(program, [sweep(program, plan) for plan in menu], menu)

def profiles(source, budget, *, manifest=(), merge="unmerged", terms=Terms(),
             scopes=None, policy=Policy(), physical_fences=True):
    """Split only at true dependency boundaries, including the next selected expert."""
    pins = pinned(source.ordered(), manifest)
    if pins:
        locations = {(r["file_sector"], r["sectors"]): r["offset"] for r in manifest}
        if len(locations) != len(manifest):
            raise ValueError("duplicate exact span in manifest")
        disjoint([(x, x+budget.page_bytes) for x in budget.cart]+[
            (a, a+n*SECTOR) for (_, n), a in locations.items()])
        if any(a % SECTOR or a//PAGE_B != (a+n*SECTOR-1)//PAGE_B
               for (_, n), a in locations.items()):
            raise ValueError("pin straddles a page")
        source = replace(source, addresses={c.index: locations[c.sector, c.sectors]
                         for c in source.ordered() if c.index in pins})
    active = {c.boundary for c in source.ordered()}-{None}
    unknown = active-set.union(*MODES.values())
    if unknown:
        raise ValueError(f"unhandled reader dependency: {unknown}")
    for scope in scopes or MODES:
        if scope not in MODES:
            raise ValueError("unknown scheduling scope")
        variant = Variant(scope, merge, policy, terms, physical_fences)
        yield scope, compile_program(source, budget, variant, pins)


def sizing(source):
    """Probe a queue with no assumed one- or two-slot implementation limit.

    These are address-free estimates. Use absolute hardware capacity only
    for the pressure probe. A supplied map always replaces this heuristic.
    """
    span = max(len(c) for part in source.parts.values() for c in chains(part, "routed"))
    cap = min(span,(64<<20)//PAGE_B)
    lands = min(span,(8<<20)//(BAND+SECTOR))
    loose = Budget(tuple(i*PAGE_B for i in range(cap)),
                   tuple(i*(BAND+SECTOR) for i in range(lands)),PAGE_B,BAND+SECTOR,
                   "sizing only, no placement supplied")
    peaks = {"cart_peak":min(2,cap),"rdram_peak":min(2,lands)}
    for _, p in profiles(source,loose):
        # Also test bottleneck inversions. More staging can be useful
        # precisely when the other side of the pipeline stays narrow.
        for pages,ram in {(cap,lands),(cap,1),(cap,min(2,lands)),(1,lands)}:
            for order in replay(p,Plan(pages,ram,1,True)):
                for k in peaks:
                    peaks[k] = max(peaks[k],order[k])
    return replace(loose,cart=loose.cart[:peaks["cart_peak"]],ram=loose.ram[:peaks["rdram_peak"]])


def pressure_comparison(program, baseline):
    """Probe large anonymous capacities without treating them as linked addresses."""
    def sizes(count):
        n = min(program.longest,count)
        return sorted({n, *range(1,min(n,3)+1),
                       *(1<<k for k in range(2,(n-1).bit_length()))})
    pages = sizes(len(program.budget.cart))
    lands = sizes(len(program.budget.ram))
    incumbent = Plan(**baseline["best"]["plan"])
    trials = []
    for cart, ram in product(pages,lands):
        policies = (replace(incumbent, cart=cart, ram=ram), Plan(cart,ram,1,True))
        for plan in dict.fromkeys(policies):
            trials.append(summary(plan, replay(program, plan)))
    points = frontier(trials, OBJECTIVES)
    choice = Plan(**points[0]["plan"])
    return dict(basis="sizing pressure only, no allocation or execution credit",
                cart_counts=pages, ram_counts=lands, evaluated=len(trials),
                fastest=points[0], pareto=points,
                witness=certify(program,choice,replay(program,choice)))


def normal(source, budget=None):
    """Always compare unit resources separately and together on an ordinary run."""
    pressure = None
    if budget is None:
        pressure = sizing(source)
        # The unplaced upper bound can consume the entire console. Fully
        # tune the pipeline neighborhood, then probe both dimensions out to
        # the pressure limit. A declared map always gets the full search.
        budget = replace(pressure,cart=pressure.cart[:3],ram=pressure.ram[:2])
    outputs = {}
    for scope, program in profiles(source, budget):
        scores = search(program)
        if pressure is not None:
            scores["pressure"] = pressure_comparison(replace(program,budget=pressure),scores)
        outputs[scope] = scores
    return dict(evidence="SIM-UNVALIDATED", basis=budget.source,
                simulated_alternatives=True, profiles=outputs,
                conditional_edges={"within": "one projection",
                                   "chain": "known adjacent matrices",
                                   "routed": "next expert after routing only"},
                cautions="Estimated schedules only. Spare slots require verified ownership. "
                         "Elapsed excludes work outside the matched reads and projection loops.")


def discover(census, physical, tape, routes, scalar):
    return normal(reader(census, physical, tape, routes, scalar))


def _init_worker(programs):
    global _programs
    _programs = programs


def _evaluate(task):
    key, plan = task
    t = process_time()
    rows = sweep(_programs[key], plan)
    return key, rows, process_time()-t


def evaluate(programs, workers=1, exhaustive=False, progress=False, through=None):
    """Distribute independent strategies, not just prompts. Reduce deterministically."""
    import multiprocessing as mp
    import sys
    if workers < 1:
        raise ValueError("need a positive worker count")
    start = perf_counter()
    menus = {key: tuple(schedules(p, exhaustive, through)) for key, p in programs.items()}
    tasks = [(key, plan) for key, menu in menus.items() for plan in menu]
    jobs = defaultdict(list)
    cpu = 0.
    if workers == 1:
        _init_worker(programs)
        pool = None
        iterator = map(_evaluate, tasks)
    else:
        context = mp.get_context("fork" if sys.platform == "linux" else "spawn")
        pool = context.Pool(workers, initializer=_init_worker, initargs=(programs,))
        iterator = pool.imap(_evaluate, tasks, chunksize=1)
    try:
        for done, (key, rows, used) in enumerate(iterator, 1):
            cpu += used
            jobs[key].append(rows)
            if progress and (done == 1 or done == len(tasks) or done % max(1, len(tasks)//10) == 0):
                print(f"strategies {done}/{len(tasks)} after {perf_counter()-start:.2f}s", file=sys.stderr)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    scores = {key: rank(p, jobs[key], menus[key]) for key, p in programs.items()}
    metrics = dict(worker_cpu_s=cpu, elapsed_s=perf_counter()-start, workers=workers,
                   policies=len(tasks), priced=sum(s["evaluated"] for s in scores.values()),
                   equivalent=sum(s["capacity_equivalents"] for s in scores.values()))
    return dict(evidence="SIM-UNVALIDATED", metrics=metrics, profiles=scores)


def layouts(census, tape, routes, scalar, cart, ram, source, budget):
    """Enumerate contiguous widths and causal pin placements on one frozen map.

    Vary the amount staged per command separately from the number of live
    commands. A hole is useful only if a complete PI source fits. Pin picks
    are made by the prompt's router, before seeing a decode prediction.
    """
    requests = list(stages(tape, routes, "b18", census["vocabulary"]))
    rows = list(callbacks(requests))
    work = holes.bands(requests, scalar)
    space = holes.layout(cart)
    pins = tuple(cart["manifest"])
    fees = Terms(start_credit=round(HZ*250e-6), seam=round(HZ*25e-6))
    blocked = Policy(sd_blocked=True)
    layers = {b.layer for b in work.values() if b.phase == "prefill" and b.item == "gate"}

    def make(name, pool, mode, extra=(), note=None):
        scope, prog = next(profiles(source, pool, manifest=pins+tuple(extra),
                                   merge=mode, scopes=("chain",), policy=blocked, terms=fees))
        # Independently compare placement admission and the actual reader.
        if extra:
            expected = {i: (entry["offset"], i != entry["fill_callback"])
                        for entry in extra for i in (entry["fill_callback"], *entry["hit_callbacks"])}
            addresses = {entry["offset"] for entry in extra}
            actual = {i: (a, prog.transfers[i].resident)
                      for i, a in prog.reader.addresses.items() if a in addresses}
            if actual != expected:
                raise ValueError("pin demand differs from prompt admission")
        info = dict(bank_B=pool.page_bytes, banks=len(pool.cart), allocations=len(extra),
                    reserved_B=sum(x["sectors"]*SECTOR for x in extra),
                    extra_pages=len(budget.cart)-len(pool.cart) if note else 0)
        if note:
            info.update(note)
        return name, prog, info

    for n, wide in widths(budget):
        yield make(f"layout/bank/{n}", wide, f"pages-{n}")
    for pool in holes.MODES:
        for quota in range(1, len(layers)+1):
            entry, _ = holes.plan(rows, work, space, pool, quota)
            extra = entry["manifest"]
            reduced = memory(dict(cart, manifest=(*pins, *extra)), ram)
            if len(reduced.cart)+entry["whole_pages_used"] != len(budget.cart):
                raise ValueError("pin packing changed free page accounting")
            yield make(f"layout/{pool}/{quota}", reduced, "tails128", extra,
                       dict(manifest=extra, hits=entry["total"]["hits"],
                            avoided_SD_B=entry["total"]["sd_saved_B"]))


def layout_comparison(scores, details):
    """Retain byte/space/service wins even on a flat or losing elapsed result."""
    rows = []
    for name, spec in details.items():
        if name not in scores:
            continue
        for point in scores[name]["pareto"]:
            # Whole pages and occupied bytes matter independently. A tail can
            # occupy the slack in a pinned page without spending a free page.
            rows.append(dict(point, profile=name,
                             cart_pages=point["cart"]*(spec["bank_B"]//PAGE_B)+spec["extra_pages"],
                             cart_B=point["cart"]*spec["bank_B"]+spec["reserved_B"]))
    if not rows:
        return {}
    objectives = tuple(k for k in OBJECTIVES if k != "cart")+("cart_B","cart_pages")
    tradeoffs = frontier(rows, objectives)
    return dict(layouts={k:v for k,v in details.items() if k in scores},
                objectives=objectives, pareto=tradeoffs, fastest=tradeoffs[0],
                basis="paired whole-band restricted chain, fixed resident pins, blocked SD during PI",
                costs="250 us avoided startup, 25 us per PI split. No lookup or packer credit. "
                      "Count occupied bytes and pages beyond the common fixed pins.")


def assessment(inputs, workers=1, deep=False, progress=False, *, focus=None, through=None):
    """Replay priors separately from the causal search."""
    census, physical, tape, routes, scalar, cart, ram, reference, q4 = inputs
    source = reader(census, physical, tape, routes, scalar)
    budget = memory(cart, ram)
    programs, controls = {}, {}
    for label, policy in (("nominal", Policy()), ("blocked", Policy(sd_blocked=True)),
                          ("fast_cpu_blocked", Policy(sd_blocked=True, cpu_speed=4))):
        for scope, program in profiles(source, budget, policy=policy, physical_fences=False):
            if label == "nominal" or scope == "chain":
                prior = Plan(2, 2, 32, False)
                historical = replace(program, variant=replace(program.variant, legacy_carry=True))
                frozen = summary(prior, replay(historical, prior))
                stamp = {"nominal":"", "blocked":"_blocked", "fast_cpu_blocked":"_4x_cpu_blocked"}[label]
                ref = reference["metrics"][f"{scope}_2_row32{stamp}_exposed_s"]
                if abs(frozen["io"]/HZ - ref) > 1e-9:
                    raise ValueError(f"prior replay disagrees {scope} {label}: {frozen['io']/HZ} vs {ref}")
                controls[f"{scope}/{label}"] = frozen
            if label == "nominal" or scope != "within":
                programs[f"scalar/{scope}/{label}"] = program
    for arm in ("scalar", "whole"):
        timed = reader(census, physical, tape, routes, scalar, (q4, arm))
        for retain in (False, True):
            for mode in ("unmerged", "tails128"):
                # Keep acquisitions under the same conservative grant for
                # paired comparisons. Losing a hit never removes its PI.
                for stress in (False, True):
                    policy = Policy(sd_blocked=True, wire_pct=50 if stress else 100,
                                    cpu_slow_pct=20 if stress else 0)
                    terms = Terms(start_credit=round(HZ*250e-6) if mode != "unmerged" else 0,
                                  extra_setup=round(HZ*50e-6) if stress else 0,
                                  setup_shared=not stress)
                    tag = "/".join((arm, "pins" if retain else "scratch", mode,
                                    "adverse" if stress else "blocked"))
                    for scope, program in profiles(timed, budget, policy=policy, terms=terms, merge=mode,
                                                  manifest=cart["manifest"] if retain else (),
                                                  scopes=("chain","routed")):
                        programs[f"matched/{tag}/{scope}"] = program
    placements = {}
    for key, program, meta in layouts(census, tape, routes, scalar, cart, ram, timed, budget):
        programs[key] = program
        placements[key] = meta
    available = list(programs)
    if focus:
        check_coverage(programs, focus)
        programs = {k:p for k,p in programs.items() if k in focus}
    out = evaluate(programs, workers, deep, progress, through)
    out["search"] = dict(available=available, selected=list(programs),
                         all_periods=deep, dense_through=through)
    out["controls"] = controls
    out["layout_comparison"] = layout_comparison(out["profiles"], placements)
    out["budget"] = asdict(budget)
    out["metrics"]["controls"] = len(controls)
    for key, score in out["profiles"].items():
        out["metrics"][key.replace("/", "_")+"_transport_s"] = score["best"]["io"]/HZ
    return out


def main(argv=None):
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("census", "physical", "tape", "routes", "scalar", "cart", "ram", "reference", "q4"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", default=1, type=int)
    tier = parser.add_mutually_exclusive_group()
    tier.add_argument("--deep", action="store_true", help="every integral checkpoint period")
    tier.add_argument("--through", type=int, help="dense periods up to N in addition to geometric")
    parser.add_argument("--focus", action="append", help="score this named profile (repeatable)")
    args = parser.parse_args(argv)
    data = [p.read_text() if k in ("tape", "routes") else json.loads(p.read_text())
            for k, p in vars(args).items() if isinstance(p, Path)]
    print(json.dumps(assessment(data, args.workers, args.deep, True, focus=args.focus,
                                through=args.through), separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
