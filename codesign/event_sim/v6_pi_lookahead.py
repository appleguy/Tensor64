"""Two-slot PI policies on the frozen v6 K144 suffix schedule.

All policies retain band order, whole-band observation and the 6/6/6
publication cuts. Relative Count starts after observation of all early jobs.
The optional row checkpoint is a priced sensitivity, not measured hardware.
"""
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import accumulate
import json
from statistics import mean

from . import v6_prefix_depth as depth
from . import v6_decision_impact as impact
from .cart_leases import cleared
from .v6_cart_leases import repartition
from .v6_depth_diagnosis import host_prior
from .v6_horizon import setup
from .v6_release_search import CONTROL, splits
from .v6_schedule import (BANDS, BUNDLE, IDLE_COUNT, K144, LAYERS, MS, PAGE, PI_PAGE_BYTES, RING_SLOTS,
                          SECTOR, TOP, Service, _price_pi, profiles, summarize)


@dataclass(frozen=True)
class Policy:
    rank: bool = False
    gate: bool = False
    longer: bool = False
    checkpoint: int = 0
    test: int = 0
    rank_mask: int = 15


@dataclass(frozen=True)
class ActivationCarry:
    """Post-gate PI brackets and full activation Count with PI issued."""

    active: int
    to_len: int
    lead: int
    join: int
    gate_check: bool = False
    measured_bytes: int | None = None

    def __post_init__(self):
        if (any(type(cost) is not int or cost < 0 for cost in
                (self.active, self.to_len, self.lead, self.join))
                or not self.active or self.to_len > self.lead
                or type(self.gate_check) is not bool
                or (self.measured_bytes is not None and
                    (type(self.measured_bytes) is not int or self.measured_bytes <= 0))):
            raise ValueError("invalid activation carry calibration")


@dataclass(frozen=True)
class SplitProbe:
    """One nonwaiting status probe at row 32 of a carried dn6 seam."""

    probe: int
    low_to_len: int
    low_lead: int
    low_join: int
    band: int | None = 106
    first_work: int | None = None

    def __post_init__(self):
        if (any(type(n) is not int or n < 0 for n in
                (self.probe, self.low_to_len, self.low_lead, self.low_join))
                or self.low_to_len > self.low_lead
                or (self.first_work is not None and
                    (type(self.first_work) is not int or self.first_work <= 0))
                or (self.band is not None and (type(self.band) is not int or
                    not 16 <= self.band % BANDS < BANDS-1 or not 0 <= self.band < TOP*BANDS))):
            raise ValueError("invalid native split probe")

    def matches(self, consumed, parts):
        if ((self.band is not None and consumed != self.band)
                or not 16 <= consumed % BANDS < BANDS-1 or len(parts) != 2):
            return False
        low, high = parts
        return (low[1:3] == (12544, 0) and high[1:3] == (14336, 12544)
                and low[0]+low[1] == high[0] and high[0] % PI_PAGE_BYTES == 0
                and low[3]+low[1] == high[3])


@dataclass(frozen=True)
class Gate48Probe:
    """One nonwaiting row-48 checkpoint, with all fees in Count."""

    probe: int
    suffix_to_len: int
    suffix_lead: int
    suffix_join: int
    segment: int
    band: int | None = 89
    first_work: int | None = None

    def __post_init__(self):
        costs = (self.probe, self.suffix_to_len, self.suffix_lead, self.suffix_join, self.segment)
        if (any(type(n) is not int or n < 0 for n in costs)
                or self.suffix_to_len > self.suffix_lead
                or (self.first_work is not None and
                    (type(self.first_work) is not int or self.first_work <= 0))
                or (self.band is not None and (type(self.band) is not int or
                    not 0 <= self.band < TOP*BANDS or self.band % BANDS >= 7))):
            raise ValueError("invalid gate4 row-48 probe")

    def matches(self, consumed, parts):
        if ((self.band is not None and consumed != self.band)
                or not 0 <= consumed % BANDS < 7 or len(parts) != 2):
            return False
        prefix, suffix = parts
        return (prefix[1:3] == (17408, 0) and suffix[1:3] == (11008, 17408)
                and prefix[0]+prefix[1] == suffix[0] and suffix[0] % PI_PAGE_BYTES == 0
                and prefix[3]+prefix[1] == suffix[3])


@dataclass(frozen=True)
class ExpertPrep:
    """Serial Count costs for one native layer (four ranks, one IMEM image)."""

    normalized: int = 0
    q4_setup: int = 0
    down_activation: int = 0
    q6_setup: int | None = None
    activation_carry: ActivationCarry | None = None

    def __post_init__(self):
        costs = (self.normalized, self.q4_setup, self.down_activation)
        if self.q6_setup is not None:
            costs += (self.q6_setup,)
        if any(type(cost) is not int or cost < 0 for cost in costs):
            raise ValueError("expert prep costs must be nonnegative integer Count")
        if self.activation_carry is not None and (
                not isinstance(self.activation_carry, ActivationCarry) or not self.down_activation):
            raise ValueError("activation carry needs a serial activation control")


@dataclass(frozen=True)
class RankBridge:
    """Incremental first-band PI over the preceding terminal Down consumer.

    Price a check at *every* eligible boundary, including a fallback. Mask
    bits 0,1,2 enable A→B, B→C, C→D. The durations are transferred estimates,
    not a measurement of the joint operation. No change to normal carries.
    """
    mask: int = 7
    branch: int = 256
    extra_work: int = 1790
    to_len: int = 63
    lead: int = 155
    join: int = 507
    first_fragment: int = 0

    def __post_init__(self):
        if (any(type(v) is not int or v < 0 for v in vars(self).values())
                or self.mask >= 1 << (TOP-1) or self.to_len > self.lead
                or self.first_fragment > 1):
            raise ValueError("invalid terminal carry calibration")


# Each extra check is serialized on the CPU. A row hook pays the listed
# extra amount once in addition to the second issue, join, HEAD and PI wait.
POLICIES = {
    "current": Policy(),
    "rank": Policy(rank=True, test=128),
    "gate": Policy(gate=True, test=128),
    "long": Policy(longer=True, test=128),
    "combined": Policy(rank=True, gate=True, longer=True, test=128),
    "row": Policy(checkpoint=512, test=128),
    "all": Policy(rank=True, gate=True, checkpoint=512, test=128),
    "stall": Policy(rank=True, gate=True, checkpoint=3500, test=128),
}


@lru_cache(None)
def geometry(depths, slots, commands=None):
    if slots is None:
        slots = depth.bases(depths)
    if tuple(map(len, slots)) != depths or len({a for row in slots for a in row}) != sum(depths):
        raise ValueError("invalid hot placement")
    counts = (len(K144)-d for d in depths) if commands is None else map(len, commands)
    starts = tuple(accumulate(counts, initial=0))
    rows = []
    for r, pages in enumerate(slots):
        offset = 0
        if commands is not None:
            ends = tuple(accumulate(commands[r], initial=depths[r]*PAGE))
        for band in depth.bands(pages):
            fence = band[-1][-1]
            pieces, dest = [], 0
            for addr, size, _ in band:
                pieces.append((addr, size, dest, offset))
                dest += size
                offset += size//SECTOR
            if dest > 52224 or len(pieces) > 2:
                raise ValueError("invalid slot or PI cut")
            if commands is not None:
                # HEAD is exclusive. Require all sectors through the far end
                # of the whole band, including a possible cold second piece.
                fence = bisect_left(ends, offset)
            rows.append((starts[r]+fence if fence else 0, tuple(pieces)))
        if offset != BUNDLE:
            raise ValueError("wrong expert bytes")
    return starts, tuple(rows)


@dataclass(frozen=True)
class PackedTransfers:
    """Band-major byte coordinates for an already-bound K144 release plan.

    One row per band holds (exclusive required HEAD, PI pieces). A piece
    names (cart byte, bytes, destination offset, expert byte offset).
    The visibility fence still covers the entire band before first issue.
    """
    starts: tuple
    rows: tuple
    bundle_bytes: int
    initial_bytes: int


def carry_groups(parts, first, work):
    """Split *one* consumer over up to eight static, eight-row checkpoints.

    Choose all cuts from lengths alone. Joining a late DMA delays the rest
    of this consumer, never increases the amount of compute available.
    """
    if not 1 < len(parts) <= 8 or work < 8 or not 0 <= first < len(parts):
        raise ValueError("unsupported grouped carry")
    order = [first] + [i for i in range(len(parts)) if i != first]
    total = sum(x[1] for x in parts)
    issued = previous = 0
    for index, k in enumerate(order):
        issued += parts[k][1]
        group = min(9-len(parts)+index, max(previous+1, (8*issued+total//2)//total))
        yield k, work*group//8-work*previous//8
        previous = group


@dataclass(frozen=True)
class InlineIssue:
    """Incremental elapsed cost relative to a direct whole request.

    The measured low-address transfer precedes the disjoint high-offset
    owner. Neither physical piece may itself need page reissue. One shared
    first launch and one final join survive, plus one handoff. Wire waits
    are evaluated independently at each of the two work boundaries.
    """
    second: dict
    lookup: int = 0
    after_len: bool = False

    def __post_init__(self):
        if type(self.lookup) is not int or self.lookup < 0 or any(
                type(fee) is not int or fee < 0 or not 0 < left < width
                for (width,left),fee in self.second.items()):
            raise ValueError("invalid incremental PI cost")

    def ports(self, parts, first, carry):
        if first or len(parts)!=2:
            return None
        (a,left,lo,x),(b,right,hi,y)=parts
        fee=self.second.get((left+right,left))
        if (fee is None or lo or hi!=left or y!=x+left or a is None or b is None
                or not (a+left<b or b+right<a)
                or a%PI_PAGE_BYTES+left>PI_PAGE_BYTES
                or b%PI_PAGE_BYTES+right>PI_PAGE_BYTES):
            return None
        start,lead,_,join=carry
        # No inner Count samples locate the increment. Place it on the
        # critical path into the second LEN, or test it just after LEN.
        return ((start,lead,0 if self.after_len else fee),
                (0,fee if self.after_len else 0,join))


def simulate(service, depths, policy, *, split=-1, slots=None, detail=False, queue=None,
             redispatch=False, placement=None, fast_idle=None, idle_extra=0, idle_poll=None,
             timing=None, bridge=None, commands=None, transport=None, resident=None,
             wire_delta=None, packed=None, reentry=None, inline=False,
             issue_cost=None, indexed=0, misses=0, miss_cost=0, descriptor_cost=0,
             prep=None, row_probe=None, read_head=None, gate48_probe=None, idle_pause=IDLE_COUNT,
             input_bridge=None):
    """One PI at a time. A carry is always joined before the next dispatch.

    ready is the last fully observed HEAD. ACK is local to each reader and
    only advances over the contiguous joined portion of its logical bytes.
    redispatch=True matches the guest's idle and partial-band loop re-entry.
    False reproduces the original once-per-band forecasts.
    A placement supplies explicit physical releases and cart addresses.
    Its ACK dependencies replace the fixed, shared scratch thresholds.
    idle_extra prices host work beyond the requested 50 us delay. idle_poll
    can price idle reads separately. By default, detailed traces perform
    every read. The wait_groups ledger indexes [first_read, stop_read) in
    reads by the exact consumer band and its exclusive HEAD fence. Summary
    runs batch only provably unchanged HEAD samples.
    An optional operation clock prices the two-slot guest's actual control
    flow, including gaps, normal and idle reads, and concurrent PI work.
    It supplies the full host cost, so no synthetic split-test fee is used.
    bridge is a separate priced, opt-in rank crossing on this clock. There
    is no speculative read and there is no publication during the carry.
    commands supplies one tuple of SD lengths per rank in logical order.
    In this mode DAT and gap prices cover issued commands consecutively,
    and the shared scratch map uses sector-based range releases.
    transport(global_band, rank_sector, logical_bytes) can supply an
    alternate PI byte count for a fixed logical fragment. It affects wire
    time and carry contention only. Addresses, HEAD and ACK remain logical.
    This is a sensitivity, not a physical packed layout or a decode price.
    resident(global_band, rank_sector, logical_bytes) is an optional proof
    of a full RDRAM hit. Drop only the wire and its concurrent contention,
    keeping the old CPU dispatch, event joins, HEAD reads and SD commands.
    This predicate must be stable for the four-rank call. A resident first
    band suppresses a rank crossing and takes its ordinary dispatch, retaining
    the whole-band fence. The caller prices metadata and replacement.
    wire_delta(band, part, offset_in_sectors, wire_bytes, wire_count) changes
    service on the measured event clock before computing a carried join.
    It never runs for a resident read. Charge only differences from the donor.
    packed provides the actual PI pieces and requires a matching placement.
    Its ACK fences, transfer offsets and callback offsets are all in bytes.
    The number and order of jobs per rank remain those of K144.
    reentry enables grouped carries, charging a per-checkpoint CPU fee
    on top of the modeled launch, join, status, and transition costs.
    inline keeps the entire already-admitted band inside one callback.
    It skips the intervening outer dispatch and HEAD sample only.
    issue_cost replaces the extra carry setup for matched two-owner shapes.
    indexed selects ranks that resolve a table entry at their first real PI.
    misses selects the subset incurring a hypothetical extra address stall.
    descriptor_cost charges extra address work per cold job before its TAIL.
    prep serializes activation and IMEM work on the packed event clock.
    The already-posted SD queue continues, but prep does not issue/read PI or
    status. Prep is included in host_gap, with its own detailed intervals.
    An activation_carry can issue one already-observed first-down piece and
    joins it before any setup, dispatch or poll.
    Its optional gate_check makes one ordinary read at gate exit, using the
    fitted consume-read entry and sample bracket. It never waits to check.

    In a detailed replay, read_head(reason, ready, sent) may supply the
    next observed relative HEAD or return None to resume modeled reads.
    The caller owns the finite observation stream and its correspondence
    to the simulated bus operations. The DAT tariff stays unchanged.

    gate48_probe checks the already-issued gate4 prefix at row 48. A clear
    sample joins that prefix and launches the unchanged suffix. A busy sample
    resumes the consumer and leaves the suffix to the ordinary sync path.
    The segment fee is paid on either outcome, separate from the probe fee.
    first_work replaces the default three-quarter share of the same consumer.
    """
    if read_head is not None and (not detail or fast_idle or not callable(read_head)):
        raise ValueError("observed HEAD needs individual detailed reads")
    if (type(descriptor_cost) is not int or descriptor_cost<0 or
            (descriptor_cost and packed is None)):
        raise ValueError("invalid packed descriptor charge")
    if (type(indexed) is not int or not 0<=indexed<1<<TOP or
            any(indexed>>r & 1 and not d for r,d in enumerate(depths)) or
            (indexed and issue_cost is None)):
        raise ValueError("missing indexed prefix or lookup cost")
    if (type(misses) is not int or misses<0 or misses & ~indexed or
            type(miss_cost) is not int or miss_cost<0):
        raise ValueError("invalid lookup miss charge")
    if issue_cost is not None and (not isinstance(issue_cost,InlineIssue) or
                                   not inline or reentry!=0):
        raise ValueError("issue calibration replaces the inline handoff")
    if inline and reentry is None:
        raise ValueError("inline carry requires grouped transfers")
    if reentry is not None and (packed is None or type(reentry) is not int or reentry < 0):
        raise ValueError("grouped carries need packed transfers and a nonnegative fee")
    if commands is not None:
        if placement is not None or slots is not None or queue is not None:
            raise ValueError("descriptor replay owns the range placement")
        placement = repartition(depths, commands)
        if sum(map(len, commands)) != len(service.dat) or len(service.dat) != len(service.gaps):
            raise ValueError("one pair of prices per issued descriptor required")
    if bridge is not None and (not isinstance(bridge, RankBridge) or timing is None):
        raise ValueError("terminal carry requires the measured event clock")
    if input_bridge is not None and (not isinstance(input_bridge, RankBridge) or not prep
                                     or timing is None or packed is None or resident is not None):
        raise ValueError("input bridge needs a priced packed first band")
    if resident is not None and timing is None:
        raise ValueError("residency requires the two-slot event clock")
    if row_probe is not None and (not isinstance(row_probe, SplitProbe) or packed is None
                                  or timing is None or reentry is not None or resident is not None):
        raise ValueError("row probe requires the ordinary nonresident packed carry")
    if gate48_probe is not None and (not isinstance(gate48_probe, Gate48Probe) or packed is None
                                    or timing is None or reentry is not None or resident is not None):
        raise ValueError("gate48 probe requires the ordinary nonresident packed carry")
    if prep is not None and (not isinstance(prep, ExpertPrep) or packed is None or timing is None):
        raise ValueError("expert prep requires the packed event clock")
    if wire_delta is not None and timing is None:
        raise ValueError("wire adjustment requires the two-slot event clock")
    if timing is not None:
        if (queue is not None or policy.rank or policy.gate or policy.checkpoint or
                policy.test or idle_extra or idle_poll is not None):
            raise ValueError("event prices require the measured two-slot loop without extra fees")
        idle_poll = timing.read["idle"]
        idle_extra = timing.gap("idle","idle") - IDLE_COUNT
    if fast_idle is None:
        fast_idle = not detail
    if idle_poll is None:
        idle_poll = service.poll
    if type(idle_extra) is not int or idle_extra < 0 or type(idle_poll) is not int or idle_poll < 0:
        raise ValueError("invalid idle polling costs")
    if type(idle_pause) is not int or idle_pause <= 0:
        raise ValueError("positive idle pause required")
    wait = idle_pause + idle_extra
    period = wait + idle_poll
    if placement is not None and (placement.depths != depths or slots is not None):
        raise ValueError("a placement must own all source addresses")
    if packed is None:
        starts, bands = geometry(depths, slots, commands)
        unit, end, initial_bytes = SECTOR, BUNDLE, 52224
    else:
        if (placement is None or timing is None or commands is not None or
                transport is not None or policy.checkpoint or queue is not None):
            raise ValueError("packed transfers require the physical two-slot release plan")
        starts, bands = packed.starts, packed.rows
        if (len(bands) != BANDS*TOP or
                starts != tuple(accumulate((len(K144)-d for d in depths), initial=0))):
            raise ValueError("unexpected packed request or publication count")
        unit, end, initial_bytes = 1, packed.bundle_bytes, packed.initial_bytes
    count = 2 if queue is None else queue.slots
    if queue is not None and (count < 2 or policy != Policy()):
        raise ValueError("the queue replaces the local piece-selection policy")
    now = ready = peak = sent = 0
    raw, posts, transfers, reads = [], [], [], []
    wait_groups = [] if detail else None
    ack = [0]*TOP
    done = [0]*len(bands)
    holes = [{} for _ in range(TOP)]
    stats = Counter()
    previous = "begin"
    timeline = [] if detail and timing is not None else None
    last = 0
    row_poll_band = None
    gate48 = [] if detail and gate48_probe is not None else None

    def record(event, key, lo, hi):
        """Same partition as v6_event_cost.observations."""
        nonlocal last
        if lo < last:
            raise ValueError("overlapping host events")
        timeline.append((event, key, lo-last, hi-lo))
        last = hi

    def enter(event):
        nonlocal now, previous
        cost = timing.gap(previous,event)
        now += cost
        previous = event
        stats["host_gap"] += cost

    def prepare(kind, rank, cost):
        nonlocal now
        if cost:
            start = now
            now += cost
            stats["host_gap"] += cost
            if timeline is not None:
                record("prep_"+kind, (rank,), start, now)

    def post(r, j, n, band):
        nonlocal now, peak, sent
        before = now
        last = starts[r-1] + min(8, starts[r]-starts[r-1]) if r else 0
        lengths = K144 if commands is None else commands[r]
        upto = depths[r]*PAGE + sum(lengths[:j+n])
        index = len(posts)
        if placement is None:
            permitted = ready >= last and (not r or ack[r-1] >= upto)
        else:
            release = placement.releases[index]
            permitted = (ready >= release.head and cleared(release.fence, ack)
                         and (r, j, n) == (release.rank, release.first, release.jobs))
        if (sent != starts[r]+j or sent+n-ready > RING_SLOTS or not permitted or upto > BUNDLE):
            raise ValueError("premature post")
        if timing is not None:
            enter("post")
            before = now
            now += timing.post(index,n) + 350*(index == split) + n*descriptor_cost
            if descriptor_cost:
                stats["descriptor_cost"] += n*descriptor_cost
            stats["publish"] += now-before
            if timeline is not None:
                record("post",(index,n),before,now)
        else:
            now += service.post[index] + 350*(index == split)
        posts.append((band, sent, n, ready, ack[r-1] if r else 0, before, now))
        sent += n
        peak = max(peak, sent-ready)
        source = 10*r+j if commands is None else starts[r]+j
        for k in range(source, source+n):
            begin = max(now, raw[-1]+service.gaps[k]) if raw else now
            raw.append(begin+service.dat[k])

    def poll(reason="consume", cost=service.poll, *, gate_need=None):
        nonlocal ready, now, previous
        if ready < sent:
            if timing is not None:
                if reason != "idle":
                    enter("read_"+reason)
                    cost = timing.read[reason]
                else:
                    previous = "idle"
                stats["read_cost"] += cost
            observed = None if read_head is None else read_head(reason, ready, sent)
            if observed is None:
                ready = bisect_right(raw, now+cost//2-service.visibility, lo=ready)
            elif type(observed) is int and ready <= observed <= sent:
                ready = observed
            else:
                raise ValueError("observed HEAD outside published interval")
            now += cost
            stats["polls"] += 1
            if detail:
                reads.append((now-cost, now, ready))
                if timeline is not None:
                    event, key = (previous, ()) if gate_need is None else ("read_gate", (gate_need,))
                    record(event,key,now-cost,now)

    def is_resident(band, part):
        _, size, _, offset = bands[band][1][part]
        hit = resident(band, offset, size)
        if type(hit) is not bool:
            raise ValueError("residency must cover a full piece or none")
        return hit

    def retire(band, part, issue, finish, label, payload):
        need, parts = bands[band]
        addr, size, dest, offset = parts[part]
        r = band//BANDS
        done[band] |= 1 << part
        # A joined high piece leaves the low hole in the contiguous ACK.
        if offset < ack[r] or offset in holes[r]:
            raise ValueError("overlapping joined fragments")
        holes[r][offset] = offset+size//unit
        while ack[r] in holes[r]:
            ack[r] = holes[r].pop(ack[r])
        if detail:
            if placement is not None and packed is None:
                addr = placement.address(r, offset)
            transfers.append(dict(band=band, part=part, slot=band%count, dest=dest,
                                  cart=addr, size=size, need=need, head=ready, issue=issue,
                                  finish=finish, joined=now, ack=ack[r], overlap=label))
            if transport is not None or resident is not None:
                transfers[-1]["wire_bytes"] = payload
            if resident is not None:
                transfers[-1]["resident"] = not payload

    def wire(band, part, offset, payload):
        ticks = (0 if not payload else timing.wire[payload]
                 if payload in timing.wire else _price_pi(payload))
        if wire_delta is not None and payload:
            adjustment = wire_delta(band, part, offset, payload, ticks)
            if type(adjustment) is not int or ticks + adjustment <= 0:
                raise ValueError("invalid service adjustment")
            ticks += adjustment
            stats["wire_delta"] += adjustment
        return ticks

    def piece(band, part, work=0, label="sync", *, share=None, port=None):
        nonlocal now, indexed, row_poll_band
        need, parts = bands[band]
        addr, size, dest, offset = parts[part]
        r = band//BANDS
        activation = label in ("activation", "input")
        if ready < need or done[band] & (1 << part):
            raise ValueError("unobserved or repeated PI")
        payload = size if transport is None else transport(band, offset, size)
        if type(payload) is not int or payload <= 0:
            raise ValueError("expected a positive PI byte count")
        if resident is not None and is_resident(band, part):
            stats["resident_pieces"] += 1
            stats["resident_bytes"] += payload
            payload = 0
        if timing is not None:
            if not (inline and label=="continuation"):
                enter("carry" if work and not activation else "sync")
            elif previous!="carry" or not work or share is None:
                raise ValueError("unexpected inline PI continuation")
            if payload and indexed & (1<<r):
                indexed &= ~(1<<r)
                miss = (misses>>r)&1
                charge = issue_cost.lookup+miss*miss_cost
                now += charge
                stats["host_gap"] += charge
                stats["address_reads"] += 1
                stats["address_cost"] += charge
                stats["address_misses"] += miss
                stats["miss_cost"] += miss*miss_cost
            issue = now
            ticks = wire(band, part, offset, payload)
            if work:
                if activation:
                    to_len, lead, join = port
                    stats["host_gap"] += work
                    if label == "activation":
                        stats["activation_prep_delta"] += work-prep.down_activation
                elif label == "rank":
                    # Optional split-entry experiment. Keep the complete band
                    # HEAD guard, carry only part zero, retire its own ACK and
                    # require the ordinary join of all other parts before use.
                    if (band % BANDS or part or offset or
                            (not bridge.first_fragment and (len(parts) != 1 or size != initial_bytes))):
                        raise ValueError("expected one whole initial band")
                    to_len, lead, join = bridge.to_len, bridge.lead, bridge.join
                    work = timing.consume[band-1] + bridge.extra_work
                    stats["cold_bridge" if need else "warm_bridge"] += 1
                else:
                    to_len, lead, work, join = timing.carry(band-1,payload)
                    if share is not None:
                        work = share
                    if port is not None:
                        to_len, lead, join = port
                finish = issue + to_len + ticks
                checkpoint = None
                gate_checkpoint = False
                if not done[band] and ack[r] == parts[0][3]:
                    if row_probe is not None and label == "high" and row_probe.matches(band-1,parts):
                        checkpoint = row_probe
                    elif (gate48_probe is not None and label == "first" and part == 0
                          and gate48_probe.matches(band-1,parts)):
                        checkpoint = gate48_probe
                        gate_checkpoint = True
                if checkpoint is not None:
                    if gate_checkpoint:
                        default_first = work*3//4
                        segment = checkpoint.segment
                        next_part = 1
                        next_port = checkpoint.suffix_to_len, checkpoint.suffix_lead, checkpoint.suffix_join
                    else:
                        default_first = work//2
                        segment = 0
                        next_part = 0
                        next_port = checkpoint.low_to_len, checkpoint.low_lead, checkpoint.low_join
                    first = default_first if checkpoint.first_work is None else checkpoint.first_work
                    if not 0 < first < work:
                        raise ValueError("row probe must leave an original consumer suffix")
                    sample = issue+lead+first
                    hit = finish <= sample
                    tail = 0 if hit else work-first
                    checkpoint_cost = checkpoint.probe+segment
                    now = max(sample+checkpoint_cost+tail,finish)+join
                    if gate_checkpoint:
                        stats.update(gate48_checks=1,gate48_hits=int(hit),
                                     gate48_probe_cost=checkpoint.probe,gate48_segment_cost=segment)
                        if gate48 is not None:
                            gate48.append(dict(consumer=band-1, band=band, slot=band%count, head=ready,
                                               probe=(sample,sample+checkpoint.probe), idle=hit,
                                               segment=(sample+checkpoint.probe,sample+checkpoint_cost)))
                    else:
                        stats.update(row_checks=1,row_hits=int(hit))
                    stats.update({label: 1})
                    stats.update(host_gap=checkpoint_cost,
                                 work=work,carried_bytes=payload,carried_service=ticks,
                                 carried_requests=1)
                    stats["exposed"] += now-issue-first-tail-checkpoint_cost
                    retire(band,part,issue,finish,label,payload)
                    if timeline is not None:
                        record("row_pi",(band-1,to_len,lead,first,checkpoint_cost,tail,join,True,hit),
                               issue,now)
                    if hit:
                        _, suffix, _, suffix_offset = parts[next_part]
                        next_to_len, next_lead, next_join = next_port
                        next_ticks = wire(band,next_part,suffix_offset,suffix)
                        issue = now
                        finish = issue+next_to_len+next_ticks
                        now = max(issue+next_lead+work-first,finish)+next_join
                        stats.update(carried_bytes=suffix,carried_service=next_ticks,carried_requests=1,
                                     exposed=now-issue-(work-first))
                        retire(band,next_part,issue,finish,"row_suffix" if gate_checkpoint else "row_low",suffix)
                        if timeline is not None:
                            record("row_pi",(band-1,next_to_len,next_lead,
                                             work-first,0,0,next_join,False,True),issue,now)
                        row_poll_band = band
                    poll("join")
                    return
                now = max(issue + lead + work, finish) + join
                if not activation:
                    stats["work"] += work
            else:
                finish = now = issue + ticks
            if packed is not None and payload:
                category = "carried" if work else "sync"
                stats[category+"_bytes"] += payload
                stats[category+"_service"] += ticks
                stats[category+"_requests"] += 1
        else:
            issue = now
            if work:
                now += service.launch
            ticks = service.pi[payload] if payload in service.pi else _price_pi(payload)
            finish = now + ticks
            now += max(work,ticks) + (service.join if work else 0)
        if work:
            stats[label] += 1
        stats["exposed"] += now-issue-work
        retire(band,part,issue,finish,label,payload)
        if detail:
            if timeline is not None:
                if activation:
                    record("input_pi" if label=="input" else "activation_pi",
                           (r,to_len,lead,work,join),issue,now)
                elif work:
                    record("carry",(band-1,payload,to_len,lead,work),issue,now)
                else:
                    record("sync",(payload,),issue,now)
        if not activation and not (inline and share is not None and done[band] != (1<<len(parts))-1):
            poll("join" if work else "pi")

    def slot_issue(i, work, gate):
        nonlocal now
        fee, decision = queue.choose(bands, done, ready, i, work, gate)
        if fee < 0:
            raise ValueError("negative choice time")
        now += fee
        stats["fees"] += fee
        if decision is None:
            now += work
            if not gate:
                poll()
            return
        target, part = decision
        # The current slot is still live throughout consumption. A gate
        # starts after the consumer and may reuse that slot.
        if not i < target < min(i+count+int(gate), len(bands)):
            raise ValueError("PI would overwrite a live band")
        stats["distance_"+str(target-i)] += 1
        piece(target, part, work, "gate" if gate else "consumer")

    def dispatch(i, rank):
        if placement is not None:
            while len(posts) < len(placement.releases):
                p = placement.releases[len(posts)]
                if ready < p.head or not cleared(p.fence, ack):
                    break
                post(p.rank, p.first, p.jobs, i)
            return
        for dest in range(max(rank,1), min(rank+2,TOP)):
            prior = dest-1
            n = 6-depths[dest]
            if (sent == starts[dest] and ready >= min(starts[prior]+8,starts[dest])
                    and ack[prior] >= 1424):
                post(dest,0,n,i)
            if sent == starts[dest]+n and ack[prior] == BUNDLE:
                post(dest,n,4,i)

    post(0,0,starts[1],0)
    if prep is not None:
        # Only a known warm prefix can start at entry. Never peek at raw SD
        # progress. Finish PI before the Q4 upload or any new command access.
        if input_bridge and prep.normalized and bands[0][0] == 0:
            b = input_bridge
            piece(0, 0, prep.normalized, "input", port=(b.to_len, b.lead, b.join))
        else:
            prepare("normalized", 0, prep.normalized)
        prepare("q4_setup", 0, prep.q4_setup)
    for i,(need,parts) in enumerate(bands):
        rank, local = divmod(i,BANDS)
        activation_joined = False
        if prep is not None:
            if local == 0 and rank and prep.q6_setup is not None:
                prepare("q4_setup", rank, prep.q4_setup)
            if local == 16:
                carry = prep.activation_carry
                # Local 15 (including its gate and any carried first-down
                # piece) has finished. The parity destination is now free.
                if carry is not None and (ready >= need or (carry.gate_check and need <= sent)):
                    part = next((k for k, p in enumerate(parts)
                                 if not done[i] & (1<<k) and p[3] == ack[rank]), None)
                    if (part is not None and (resident is None or not is_resident(i,part))
                            and (carry.measured_bytes is None or
                                 (len(parts)==1 and parts[part][1]==carry.measured_bytes and transport is None))):
                        if ready < need:
                            stats["gate_checks"] += 1
                            poll(gate_need=need)
                            stats["gate_ready"] += ready >= need
                        if ready >= need:
                            piece(i,part,carry.active,"activation",
                                  port=(carry.to_len,carry.lead,carry.join))
                            activation_joined = True
                if not activation_joined:
                    prepare("down_activation", rank, prep.down_activation)
                prepare("q6_setup", rank, prep.q6_setup or 0)
        dispatch(i,rank)
        if i == row_poll_band:
            poll("pi")
        if activation_joined:
            poll("pi")
            if redispatch and done[i] != (1<<len(parts))-1:
                dispatch(i,rank)
        if detail:
            first_read = len(reads)
        while ready < need:
            if ready == sent:
                raise ValueError("unpublished band")
            delay = wait if timing is None else max(0, timing.gap(previous,"idle")+idle_pause-IDLE_COUNT)
            if fast_idle and delay == wait:
                # No PI or consumer is active here. With HEAD and joins
                # unchanged dispatch cannot do anything new. Stop at the
                # next observable entry, even when this band needs more:
                # that intermediate HEAD can permit a publication.
                delta = raw[ready]+service.visibility-(now+wait+idle_poll//2)
                if delta > 0:
                    # A tie belongs to the advancing poll (bisect_right).
                    # Ceiling division also preserves half-Count donors.
                    stale = int(-(-delta // period))
                    if detail:
                        for j in range(stale):
                            lo = now+wait+j*period
                            reads.append((lo,lo+idle_poll,ready))
                            if timeline is not None:
                                record("idle",(),lo,lo+idle_poll)
                    now += stale*period
                    stats["idle"] += stale
                    stats["polls"] += stale
                    if timing is not None:
                        stats["read_cost"] += stale*idle_poll
                        stats["idle_wait"] += stale*wait
            now += delay
            if timing is not None:
                stats["idle_wait"] += delay
            stats["idle"] += 1
            poll("idle",idle_poll)
            if redispatch:
                dispatch(i,rank)
        if detail and len(reads) > first_read:
            # A successful sample may expose several jobs. The blocker is
            # always need-1, not the newest job in the returned HEAD. Record
            # only after release so none of this timing drives the schedule.
            wait_groups.append(dict(band=i, need=need, first_read=first_read,
                                    stop_read=len(reads), raw_end=raw[need-1],
                                    visible_by=raw[need-1]+service.visibility))
        for k in range(len(parts)):
            if not (done[i] & (1 << k)):
                piece(i,k)
                # Only an unfinished synchronous band loops back. A joined
                # upper carry can leave a hole that this low piece closes.
                if redispatch and done[i] != (1 << len(parts))-1:
                    dispatch(i,rank)
        if ack[rank] < parts[-1][3] + parts[-1][1]//unit:
            raise ValueError("unauthorized consumer")
        work = service.consumer[i]
        if queue is not None:
            slot_issue(i,work,False)
            if local == 15:
                slot_issue(i,service.gates[rank],True)
            continue
        cross = local+1 == BANDS
        nxt = i+1
        if bridge is not None and cross and nxt < len(bands):
            # At this point the prior slot is still owned by its consumer.
            # Use only the alternate slot, with the previously sampled HEAD.
            # If unavailable, keep the ordinary consume/read then sync path.
            now += bridge.branch
            stats["host_gap"] += bridge.branch
            stats["boundary_tests"] += 1
            if (bridge.mask >> rank) & 1:
                if resident is not None and is_resident(nxt, 0):
                    stats["bridge_resident"] += 1
                elif ready >= bands[nxt][0]:
                    piece(nxt,0,work,"rank")
                    work = 0
                else:
                    stats["bridge_blocked"] += 1
        elif nxt < len(bands) and (not cross or policy.rank):
            required, following = bands[nxt]
            split_band = len(following) > 1
            longer = policy.longer and (policy.rank_mask >> rank) & 1
            if cross or (split_band and (longer or policy.checkpoint)):
                now += policy.test
                stats["checks"] += 1
            if ready >= required:
                if split_band and policy.checkpoint:
                    # Complete a group of rows before returning to the CPU.
                    # Static row index depends on geometry alone; never sample
                    # the next raw completion to choose when to pause.
                    rows = checkpoint(following[0][1], local)
                    first = (work*rows)//8
                    piece(nxt,0,first,"first")
                    now += policy.checkpoint
                    piece(nxt,1,work-first,"second")
                else:
                    high = (max(range(len(following)),key=lambda j:following[j][1])
                            if split_band and longer else 0)
                    if reentry is not None and split_band and not cross:
                        # Same alternate slot, same required HEAD. Pay for
                        # every PI launch and join. Never dispatch or expose
                        # the partial band to a reader between checkpoints.
                        total = sum(p[1] for p in following)
                        whole = timing.carry(i,total)
                        budget = whole[2]
                        ports = (issue_cost.ports(following,high,whole)
                                 if issue_cost is not None else None)
                        if ports is not None:
                            stats["matched_second"] += 1
                            stats["second_cost"] += ports[0][2]+ports[1][1]
                            stats["left_"+str(following[0][1])] += 1
                        for j,(k,t) in enumerate(carry_groups(following,high,budget)):
                            if j:
                                now += reentry
                                stats["host_gap"] += reentry
                                stats["reentries"] += 1
                                stats["reentry_fee"] += reentry
                            piece(nxt,k,t,"continuation" if j else "first",share=t,
                                  port=ports[j] if ports is not None else None)
                    else:
                        piece(nxt,high,work,"rank" if cross else "high" if high else "first")
                work = 0
        if work:
            if timing is not None:
                enter("consume")
                work = timing.consume[i]
                stats["work"] += work
                if packed is not None and i == len(bands)-1 and ready == sent == starts[-1]:
                    # All writes observed and all PI pieces joined. The final
                    # consume has no later rank, gate, or outstanding read.
                    stats["terminal_window"] = work
            now += work
            if timeline is not None:
                record("consume",(i,),now-work,now)
            poll()
        if local == 15:
            if policy.gate and not done[nxt]:
                now += policy.test
                stats["checks"] += 1
                if ready >= bands[nxt][0]:
                    piece(nxt,0,service.gates[rank],"gate")
                    continue
            if timing is not None:
                enter("gate")
                now += timing.gate[rank]
                stats["gate_cost"] += timing.gate[rank]
                if timeline is not None:
                    record("gate",(rank,),now-timing.gate[rank],now)
            else:
                now += service.gates[rank]
    if timing is not None:
        enter("end")
        if timeline is not None:
            record("end",(),now,now)
        if now != sum(stats[k] for k in ("host_gap","publish","read_cost","work","exposed",
                                          "idle_wait","gate_cost")):
            raise ValueError("event prices do not close")
    if indexed or ready != sent or sent != starts[-1] or ack != [end]*TOP or any(holes) or len(posts) != 7:
        raise ValueError("nonterminal ownership")
    result = dict(ticks=now, jobs=sent, peak=peak, stats=dict(stats))
    if detail:
        result.update(posts=posts, pi=transfers, reads=reads, wait_groups=wait_groups)
        if timeline is not None:
            result["timeline"] = timeline
        if prep is not None:
            result["prep_enabled"] = True
        if gate48 is not None:
            result["gate48"] = gate48
        if placement is not None:
            result.update(placement=asdict(placement), raw=raw)
    return result


def checkpoint(size, local):
    """Row after which to join the low fragment. Eight output rows of eight lanes."""
    row_price = 8250 if local < 16 else 5500
    return max(1, min(7, (round(size*.915)+row_price-1)//row_price))

def inputs(root, *, masks=False):
    data = impact.inputs(root)
    data.pop("observed",None)
    base = root/"console-cycle-20261227"
    donors = profiles(*(json.loads((root / f"chain-resident{suffix}-measured/comparison.json").read_bytes())
                        for suffix in ("-watch","")))
    rank = json.loads((base/"v6/rank/measured/comparison.json").read_bytes())
    data["host"] = [asdict(host_prior(rank["cases"][4+i], service)[0]["phase"])
                    for i,service in enumerate(donors)]
    bench = base/"search/depth"
    fixture = json.loads((bench/"freeze.json").read_bytes())
    measured = json.loads((bench/"bench/measured/score.json").read_bytes())
    data["bench"] = {name: {k:dict(mask=row["mask"], depths=row["depths"],
                                         ticks=row["ticks"], physical=measured["rows"][k][i]["observed"])
                                for k,row in profile["arms"].items()}
                     for i,(name,profile) in enumerate((name,fixture["profiles"][name])
                                                       for name in impact.PROFILES)}
    data["pages"] = fixture["pages"]
    if masks:
        data["masks"] = json.loads((base/"search/lookahead/selected.json").read_bytes())["masks"]
    data["baseline"] = {name:[wall for f in data["control"] for wall in f["runs"][name]["wall"]]
                        for name in impact.PROFILES}
    return data


def hosts(data):
    return {s["name"]:Service(**dict(s,pi={int(k):v for k,v in s["pi"].items()}))
            for s in data["host"]}


def fixture(data, services, *, masks=False):
    result = {}
    for clock, bank in (("frozen", services), ("host", hosts(data))):
        result[clock] = {}
        for name, s in bank.items():
            arms = result[clock][name] = {}
            for key, x in data["bench"][name].items():
                depths = tuple(x["depths"])
                slots = tuple(tuple(p["cart"] for p in data["pages"]
                                    if p["label"][0] == rank and p["page"] < h)
                              for rank,h in zip("ABCD",depths))
                out = arms[key] = {}
                menu = POLICIES
                if masks:
                    mask = data["masks"][depth.VECTORS.index(depths)]
                    menu = dict(current=POLICIES["current"], last=Policy(longer=True,test=128,rank_mask=8),
                                selected=Policy(longer=True,test=128,rank_mask=mask))
                for tag, policy in menu.items():
                    record = simulate(s, depths, policy, slots=slots, detail=True)
                    if tag == "current" and clock == "frozen" and record["ticks"] != x["ticks"]:
                        raise ValueError("fixture control mismatch")
                    out[tag] = record
                    lookup = 256 if tag=="selected" else 0
                    gain = out["current"]["ticks"] - record["ticks"] - lookup
                    if masks:
                        record.update(lookup=lookup, rank_mask=policy.rank_mask if policy.longer else 0)
                    record.update(mask=x["mask"], saved=gain,
                                  conditional_wall=x["physical"]["wall"]-gain,
                                  conditional_combined=x["physical"]["combined"]-gain)
                    if tag not in ("long","combined","all","last","selected"):
                        del record["pi"],record["reads"]
    return result


ORDER = ("c33_0","l33_1","c43_2","l43_3","c23_4","l23_5",
         "l23_6","c23_7","l43_8","c43_9","l33_10","c33_11")


def ordered(data, services):
    """Predict the given pairs from pre-existing control clocks only.

    A paired donor is the primary comparison. Independently varying the
    service donor on each side and varying the assumed check price are
    separate transfer sensitivities, not sample confidence intervals.
    """
    result = {}
    for clock, bank in (("frozen",services), ("host",hosts(data))):
        samples = {}
        for name,s in bank.items():
            records = samples[name] = {}
            for key in ("A3B3","A4B3","A2B3"):
                arm = data["bench"][name][key]
                depths = tuple(arm["depths"])
                records[key] = {}
                for price in ("c",0,128,256):
                    policy = Policy() if price=="c" else Policy(longer=True,test=price)
                    trial = simulate(s, depths, policy, detail=True)
                    records[key][price] = dict(wall=trial["ticks"],
                        combined=trial["ticks"]+arm["physical"]["early"], stats=trial["stats"],
                        bands=[p[0] for p in trial["posts"]], post_ends=[p[-1] for p in trial["posts"]])
        exact = []
        for i,label in enumerate(ORDER):
            name = "resident1" if i<6 else "resident6"
            key = "A"+label[1]+"B"+label[2]
            pair = samples[name][key]
            record = pair["c" if label[0]=="c" else 128]
            fixed = data["bench"][name][key]["physical"]
            exact.append(dict(case=label, arm=key, profile=name,
                              matched_combined=fixed["combined"]+record["wall"]-pair["c"]["wall"],
                              **record))
        contrasts = {}
        for key in samples["resident1"]:
            rows = [x[key] for x in samples.values()]
            matched = [x["c"]["wall"]-x[128]["wall"] for x in rows]
            mixed = [x["c"]["wall"]-y[128]["wall"] for x in rows for y in rows]
            recent = {fee:[x["c"]["wall"]-x[fee]["wall"] for x in rows] for fee in (0,128,256)}
            contrasts[key] = dict(matched=matched, mean=mean(matched),
                                  crossed=[min(mixed),max(mixed)], checks=recent)
        result[clock] = dict(cases=exact, pairs=contrasts)
    return result


def histories(prepared):
    """Preserve per-prompt phase reset and the actual counts in every later step."""
    prompts = []
    for prompt in prepared:
        sent = 0
        rows = []
        for r in prompt:
            sent += 8
            d = r.vectors[0]
            rows.append((d,sent%64))
            sent += 40 - sum(d)
        prompts.append(rows)
    return prompts


@lru_cache(None)
def split_table(depths):
    return splits(depths,CONTROL)


def score(service, prompts, *, reference=None, wall=None, menu=POLICIES):
    @lru_cache(None)
    def costs(d, split):
        prices = {k:simulate(service,d,p,split=split) for k,p in menu.items()}
        if reference:
            control = prices["current"]["ticks"]
            if control != depth.simulate(service,d,split=split)["ticks"]:
                raise ValueError("current schedule drift")
        return prices

    totals = {k:Counter() for k in menu}
    changes = {k:[] for k in menu}
    results = {}
    for prompt in prompts:
        by_step = {k:[] for k in menu}
        for j in range(0,len(prompt),LAYERS):
            step = Counter()
            for d, first in prompt[j:j+LAYERS]:
                rows = costs(d, split_table(d)[first])
                base = rows["current"]["ticks"]
                if reference and reference(d, first)[0]["ticks"] != base:
                    raise ValueError("wrong ring or legacy price")
                for k,v in rows.items():
                    step[k] += base-v["ticks"]
                    totals[k].update(v["stats"])
            for k in menu:
                by_step[k].append(step[k])
        for k,ticks in by_step.items():
            changes[k].append(ticks)
    for k, groups in changes.items():
        savings = [v*MS for prompt in groups for v in prompt]
        if len(savings) != 535:
            raise ValueError("wrong step count")
        penalties = summarize([-x for x in savings])
        summary = results[k] = dict(mean=mean(savings), slower=sum(x<0 for x in savings),
                                     p95_added=penalties["p95"], worst_added=max(-x for x in savings),
                                     prompt=[mean(t)*MS for t in groups], stats=totals[k],
                                     exposed_ms=totals[k]["exposed"]*MS/len(savings),
                                     idle_ms=totals[k]["idle"]*MS*IDLE_COUNT/len(savings),
                                     gain_count=[t for g in groups for t in g])
        if wall:
            summary["wall"] = summarize([a-b for a,b in zip(wall,savings,strict=True)])
    return results


def choose(clocks, prompts):
    """Select a four-bit rank mask *without* prompt data or actual service.

    Compile the full table at ring phase zero, choosing the largest worst
    gain over the two clocks x two service priors. Replay every actual split.
    Pay lookup before demand. No cross-rank carry or mid-consumer changes.
    """
    policies = [Policy(longer=True,test=128,rank_mask=m) for m in range(16)]
    bank = {f"{k}_{s.name}":s for k,group in clocks.items() for s in group.values()}
    @lru_cache(None)
    def ticks(key, d, mask, split=-1):
        return simulate(bank[key], d, policies[mask], split=split)["ticks"]

    table = {}
    for d in depth.VECTORS:
        refs = {k:ticks(k,d,0) for k in bank}
        def guaranteed(mask):
            return min(base-ticks(k,d,mask) for k,base in refs.items())
        table[d] = max(range(16),key=guaranteed)
    fee = 256
    result = dict(masks=[table[d] for d in depth.VECTORS], fee_count=fee,
                  index="125*A+25*B+5*C+D", profiles={},metrics={})
    usage = Counter()
    for prompt in prompts:
        usage.update(table[d] for d,first in prompt)
    result["usage"] = usage
    for k in bank:
        groups = []
        for prompt in prompts:
            gains = []
            for start in range(0,len(prompt),LAYERS):
                gain = 0
                for d,first in prompt[start:start+LAYERS]:
                    split = split_table(d)[first]
                    gain += ticks(k,d,0,split) - ticks(k,d,table[d],split) - fee
                gains.append(gain)
            groups.append(gains)
        all_steps = [t for g in groups for t in g]
        if len(all_steps)!=535:
            raise ValueError("partial replay")
        mean_ms = mean(all_steps)*MS
        result["profiles"][k] = dict(mean=mean_ms, slower=sum(t<0 for t in all_steps),
            penalties=summarize([-t*MS for t in all_steps]), prompt=[mean(g)*MS for g in groups],
            gain_count=all_steps)
        result["metrics"][k+"_mask_ms"] = mean_ms
    return result


def evaluate(stream,data,args):
    model, samples = setup(stream,data)
    if args == ["freeze"]:
        result = fixture(data,model.services)
    elif args in (["score"], ["select"], ["last"]):
        engines = {name:depth.Price(s) for name,s in model.services.items()}
        prepared = impact.routes(model, samples, engines, data)
        prompts = histories(prepared[4])
        if args == ["select"]:
            print(json.dumps(choose(dict(frozen=model.services,host=hosts(data)), prompts),
                             separators=(",",":")))
            return
        menu = POLICIES
        if args == ["last"]:
            menu = dict(current=POLICIES["current"], last=Policy(longer=True,test=128,rank_mask=8))
        result = dict(profiles={},metrics={},policies={k:asdict(p) for k,p in menu.items()})
        for clock, bank in (("frozen", model.services), ("host", hosts(data))):
            table = result["profiles"][clock] = {}
            for name,s in bank.items():
                wall = None
                if clock == "frozen":
                    wall = [a-b*MS for a,b in zip(data["baseline"][name],
                                                  data["frozen"][name]["4"],strict=True)]
                rows = table[name] = score(s,prompts,reference=engines[name] if wall else None,
                                            wall=wall,menu=menu)
                for k,row in rows.items():
                    result["metrics"][f"{clock}_{name}_{k}_ms"] = row["mean"]
    elif args == ["masks"]:
        result = fixture(data,model.services,masks=True)
    elif args == ["ordered"]:
        result = ordered(data,model.services)
    else:
        raise ValueError("expected freeze, score, select, last, masks or ordered")
    print(json.dumps(result,separators=(",",":")))


# Author · tensor64-sim · Codex GPT-6.3 Astra Extra High · 01a2b8a5-5b30-79f3-b083-9d908115000d · trial-dlq.12.45.11.9.2
