"""One-time SD fills inside the first 32K signed-strip readout.

Selection sees only the fixed prior and admitted cart owners. The resulting
mapping is usable *after* charge() has drained the final observed HEAD. Charge
the returned incremental Count once, even if prediction zero ends the turn.
The caller owns prefill reset, old-list drain and all subsequent calendars.
"""
from dataclasses import dataclass
from math import ceil, isfinite

from . import v6_consumer_pack as pack, v6_resource_limits as limits
from .v6_cart_prefix import DEPTH, WIDTH, WRAP
from .v6_schedule import IDLE_COUNT, LAYERS, SECTOR


MODES = ("none", "first8", "l0", "all")
PERIOD = 16
FULL = 307
WARM = pack.warm(111)
BASES = pack.expert_directory(tuple(420 if i in limits.DOWNS else 288 for i in range(LAYERS)))
# Image C joint/measured/curve-{mid,high}.json. SD 128 KiB transferred
# to 111 sectors, PI 64 KiB transferred to 65,520 B. These are sensitivities.
SERVICE = {
    "solo": (1., 1.),
    "nominal": (265553.6538461539 / 265566.3461538461, 60038.203125 / 59974.40625),
    "high": (265583.6538461539 / 265536.3461538461, 60062.0546875 / 59950.65625),
}


@dataclass(frozen=True)
class Plan:
    mode: str
    start: int
    jobs: tuple
    keys: tuple
    checks: int
    valid: dict

    @property
    def cursor(self):
        return self.start + len(self.jobs)


def select(owner, valid, selector, mode, cursor=0):
    """Plan from early.allocation(), early.initial() and frozen Tables only.

    Jobs use the same (file sector, sector count, cart byte) units as issue().
    Nothing here mutates the caller's prefill state or reads a scored route.
    """
    if mode not in MODES or not isinstance(cursor, int) or cursor < 0:
        raise ValueError("bad fill mode or absolute cursor")
    result = dict(valid)
    if mode == "none":
        return Plan(mode, cursor, (), (), 0, result)
    fixed, lazy, homes = owner
    if (tuple(fixed.values()) + tuple(lazy.values()) != pack.slots("stable213")[1]
            or len(fixed) != 69 or fixed.keys() & lazy.keys()
            or not fixed.keys() <= result.keys() or not homes.keys() <= fixed.keys()):
        raise ValueError("need the original stable213 owners")
    for key, addresses in result.items():
        if key in homes and addresses != (fixed[key],):
            home = homes[key]
            depth = home["depth"]
            if (depth not in (2, 3, 4) or home["sectors"] < WARM[depth]
                    or addresses != tuple(home["start"] + x*SECTOR for x in WARM[:depth])):
                raise ValueError("invalid retained prefix")
        elif ((key not in fixed and key not in lazy)
              or addresses != (fixed.get(key, lazy.get(key)),)):
            raise ValueError("invalid page-zero owner")

    # Negative sentinel selects fallback, prev=0, no recent tag. This is not
    # Tables.causal(seq), whose layer zero already knows the winning token.
    if -1 in selector.programs.post:
        raise ValueError("fallback sentinel is a real token")
    order = [(0, k) for k, page in selector.order(-1, 0, 0, None)
             if page == 0 and (0, k) in lazy]
    if len(set(order)) != len(order) or set(order) != {k for k in lazy if k[0] == 0}:
        raise ValueError("incomplete or duplicate layer-zero fallback")
    if mode == "all":
        order.extend(key for key in lazy if key[0] != 0)
    jobs, keys, checks = [], [], 0
    for key in order:
        checks += 1
        if key in result:
            continue
        layer, expert = key
        if not (0 <= layer < LAYERS and 0 <= expert < 24):
            raise ValueError("invalid expert key")
        jobs.append((BASES[24*layer + expert], WARM[1], lazy[key]))
        keys.append(key)
        result[key] = (lazy[key],)
        if mode == "first8" and len(jobs) == WIDTH:
            break
    return Plan(mode, cursor, tuple(jobs), tuple(keys), checks, result)


def _bands(head):
    """Count at each PI-idle issue point, issue cost, successor PI and work.

    With no emitted trace use only the archived .105 signed 32K medians.
    The first SD publication follows the cold PI join. Repeated joins are
    already in the underlying wall. The 72-row terminal has no successor.
    """
    if head is not None:
        stats = head["stats"]
        if (stats["workload"] != "strips" or not stats["signed"]
                or stats["full_bands"] != FULL or stats["tail"] != 72
                or head["count"] != sum(head["terms"].values())):
            raise ValueError("expected the complete signed 32K strip readout")
        if head.get("spans"):
            spans = head["spans"]
            starts = [(a, b) for a, b, _, label in spans if label.endswith(" open successor")]
            wire = [(a, b) for a, b, r, _ in spans if r == ["pi"]]
            work = [(a, b) for a, b, r, _ in spans if r == ["consumer"]]
            if len(starts) != FULL or len(work) != FULL+1 or len(wire) != FULL+1:
                raise ValueError("missing strip issues or joins")
            result = []
            for i, (a, b) in enumerate(starts):
                if (not wire[i][1] <= a < b == wire[i+1][0] == work[i][0]
                        or i and work[i-1][1] > a):
                    raise ValueError("publication would cross a live PI or consumer")
                result.append((a, b-a, wire[i+1][1]-b, work[i][1]-b))
            if not wire[-1][1] <= work[-1][0] < work[-1][1] <= head["count"]:
                raise ValueError("unterminated tail")
            return head["count"], result
        if head["count"] != 20416511 or stats["pair"] is not None:
            raise ValueError("nonstandard readout needs emitted spans")
    # v6_tied.project apportions fractional per-band Count by cumulative
    # rounding. Successor i+1 opens before work i. The tail has its own LEN.
    def take(i, n):
        return round((i+1)*n / PERIOD) - round(i*n / PERIOD)
    return 20416511, [
        (477 + 29330 + 59845 + round(i*1056792 / PERIOD) + take(i, 4859),
         take(i+1, 4859) if i < FULL-1 else 334,
         59845 if i < FULL-1 else 41412, take(i, 1040118)) for i in range(FULL)]


def charge(plan, endpoints, service, head=None, profile="nominal", *,
           setup=0, sd_scale=1., pi_scale=1., work_scale=1.):
    """Return only incremental first-prediction Count, including late drains.

    The measured list endpoint includes intrinsic startup and gaps. Setup is
    extra dispatch, separate from the caller's existing prompt reset. Optional
    multipliers stress SD service and concurrent PI and strip work. PI service
    contributes to elapsed only above the matched concurrent work.
    """
    if (profile not in SERVICE or not isinstance(setup, int) or setup < 0
            or any(not isfinite(x) or x < 1 for x in (sd_scale, pi_scale, work_scale))):
        raise ValueError("invalid contention or setup costs")
    wall, bands = _bands(head) if plan.jobs else (0, ())
    sd, pi = SERVICE[profile]
    terms = dict(setup=setup if plan.mode != "none" else 0, checks=16*plan.checks,
                 publish=0, wrap=0, updates=0, poll=0, idle=0, pi=0, work=0)
    groups = []
    cursor, polls, wraps, misses, joint, raw_total = plan.start, 0, 0, 0, 0, 0
    active = None
    if len(plan.jobs) > (FULL // PERIOD)*WIDTH:
        raise ValueError("insufficient full-band windows for all publications")

    def observe(base, force):
        nonlocal active, polls, misses
        now = base + sum(terms.values())
        lead = active["visible"] - (now + service.poll//2)
        retries = 0
        if lead > 0 and force:
            retries = ceil(lead / (IDLE_COUNT + service.poll))
        polls += retries + 1
        terms["poll"] += (retries + 1)*service.poll
        terms["idle"] += retries*IDLE_COUNT
        misses += retries + int(lead > 0 and not force)
        if lead <= 0 or force:
            active["observed"] = base + sum(terms.values())
            terms["updates"] += 128*active["jobs"]
            active = None

    for i, (base, launch, wire, work) in enumerate(bands):
        if active is None and cursor == plan.cursor:
            break
        if i % PERIOD == 0:
            remaining = ceil((plan.cursor-cursor) / WIDTH)
            windows = (FULL-i) // PERIOD
            if active is not None:
                # Prefer useful strip work to polling. Block only when another
                # deferral would take the last required launch window.
                observe(base, remaining > 0 and windows == remaining)
            if active is None and remaining:
                off = cursor - plan.start
                jobs = plan.jobs[off:off+WIDTH]
                wrap = int(cursor % DEPTH + len(jobs) > DEPTH)
                wraps += wrap
                terms["wrap"] += wrap*WRAP
                terms["publish"] += service.post[0]
                posted = base + sum(terms.values())
                raw = ceil(limits.raw_service(endpoints, jobs)[-1]*sd*sd_scale)
                raw_total += raw
                cursor += len(jobs)
                active = dict(band=i, first=cursor-len(jobs), jobs=len(jobs), full_head=cursor,
                              posted=posted, end=posted+raw, visible=posted+raw+service.visibility)
                groups.append(active)
        if active is not None:
            # Time before the joined transfer starts is already paid. The
            # legacy strip clock includes a join and winner after each work.
            overlap = max(0, active["end"] - (base + sum(terms.values()) + launch))
            joint += min(wire, overlap)
            extra = ceil(min(work, overlap)*(work_scale-1))
            penalty = ceil(min(wire, overlap)*(pi*pi_scale-1))
            terms["work"] += extra
            terms["pi"] += max(0, penalty-extra-max(0, work-wire))
    before = sum(terms.values())
    if active is not None:
        observe(wall, True)
    if cursor != plan.cursor or active is not None:
        raise ValueError("undrained readout list")
    count = sum(terms.values())
    return dict(count=count, terms=terms, groups=groups, sectors=sum(n for _, n, _ in plan.jobs),
                polls=polls, misses=misses, wraps=wraps, cursor=cursor, raw=raw_total,
                joint_pi=joint, drain=count-before)
