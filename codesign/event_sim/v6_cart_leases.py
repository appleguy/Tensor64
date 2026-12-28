"""Aligned K144 scratch placements after the four expert IDs are known.

Every rank's cold suffix is contiguous at its own physical base. Moving by
whole 128 KiB pages preserves both PI cuts and DAT command sizes. Prefix and
tail writes can have different release requirements, even for one rank.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import accumulate

from .cart_leases import Claim, compile_fences
from .v6_prefix_depth import SCRATCH, SLOTS, CAP
from .v6_schedule import BUNDLE, K144, PAGE, PI_PAGE_BYTES, SECTOR, TOP

PAGES = len(K144)
POOL = PAGES + len(SLOTS)
ENDS = tuple(accumulate(K144, initial=0))


@dataclass(frozen=True, slots=True)
class Publication:
    rank: int
    first: int
    jobs: int
    head: int
    fence: tuple
    claim: Claim


@dataclass(frozen=True, slots=True)
class Placement:
    depths: tuple
    cold: tuple
    hot: tuple
    capacity: int
    releases: tuple

    def address(self, rank, sector):
        """Return physical cart byte offset from expert-relative sector."""
        page, offset = divmod(sector, PAGE)
        if not 0 <= sector < BUNDLE:
            raise ValueError("outside expert")
        n = self.depths[rank]
        slot = self.hot[rank][page] if page < n else self.cold[rank] + page - n
        return SCRATCH + slot*PI_PAGE_BYTES + offset*SECTOR

    def signature(self):
        """Release equivalence under address-invariant transfer prices."""
        return tuple((p.jobs, p.head, p.fence) for p in self.releases)


def place(depths, cold, capacity, *, guard=True, cuts=(6, 6, 6), hot=None):
    """All page indices are relative to SCRATCH. Capacity includes padding.

    By default all hot pages are placed beyond the writable pool, using
    representative distinct aligned addresses. Explicit hot addresses can
    share it, e.g. after a temporary landing page's last PI joins.
    guard=True preserves the eighth-command threshold. "range" states
    the predecessor's matching K144 fence explicitly for fixed scratch.
    False uses only the compiled joins, each already gated on HEAD.
    """
    depths, cold = tuple(depths), tuple(cold)
    if guard == "range":
        if cold != depths or tuple(cuts) != (6, 6, 6):
            raise ValueError("range guard requires original physical cuts")
    elif type(guard) is not bool:
        raise ValueError("unknown completion guard")
    if (len(depths) != TOP or len(cold) != TOP or len(cuts) != TOP-1 or
            any(type(d) is not int or not 0 <= d <= CAP for d in depths) or
            type(capacity) is not int or not PAGES <= capacity <= POOL or
            any(type(x) is not int or x < 0 for x in cold)):
        raise ValueError("invalid layout")
    if SCRATCH+PAGES*PI_PAGE_BYTES != SLOTS[0] or SLOTS[-1] != SCRATCH+(POOL-1)*PI_PAGE_BYTES:
        raise ValueError("expected a contiguous lower cart pool")
    if hot is None:
        first = tuple(accumulate(depths, initial=capacity))
        hot = tuple(tuple(range(first[r], first[r+1])) for r in range(TOP))
    else:
        hot = tuple(tuple(row) for row in hot)
    indices = [p for row in hot for p in row]
    if (tuple(map(len, hot)) != depths or len(set(indices)) != len(indices)
            or any(type(p) is not int or not 0 <= p < POOL for p in indices)):
        raise ValueError("invalid hot placement")
    initial = [Claim(p*PAGE, PAGE, r, j*PAGE)
               for r, row in enumerate(hot) for j, p in enumerate(row) if p < capacity]
    groups, commands = [], []
    prev = done = 0
    for r, d in enumerate(depths):
        n = PAGES-d
        cut = n if not r else cuts[r-1]-d
        if type(cut) is not int or not 0 < cut <= n or (r and cut == n):
            raise ValueError("invalid release cut")
        head = min(prev+8, done) if guard else 0
        for a, b in ((0, cut), (cut, n)):
            if a == b:
                continue
            if guard == "range" and r:
                head = done if a else prev+6-depths[r-1]
            claim = Claim(cold[r]*PAGE+ENDS[a], ENDS[b]-ENDS[a], r, d*PAGE+ENDS[a])
            groups.append((claim,))
            commands.append((r, a, b-a, head))
        prev, done = done, done+n
    deps = compile_fences(groups, initial=initial, regions=((0, capacity*PAGE),))
    releases = tuple(Publication(*c, fence, g[0])
                     for c, fence, g in zip(commands, deps, groups, strict=True))
    return Placement(depths, cold, hot, capacity, releases)


@lru_cache(None)
def repartition(depths, commands):
    """Rebuild range HEAD predicates without changing the byte claims.

    Rank A is published in full. B/C/D keep the exact sector-1424 and
    sector-2448 cuts. The outgoing rank's exclusive HEAD must cover the
    corresponding byte range even when that takes more or fewer jobs.
    """
    if len(commands) != TOP:
        raise ValueError("four ordered descriptor lists required")
    p = place(depths, depths, PAGES, guard="range")
    prefix = []
    for d, jobs in zip(depths, commands, strict=True):
        if not jobs or any(type(n) is not int or not 1 <= n <= PAGE for n in jobs):
            raise ValueError("SD job outside 1..256 sectors")
        ends = tuple(accumulate(jobs, initial=d*PAGE))
        if ends[-1] != BUNDLE or ENDS[6] not in ends:
            raise ValueError("changed publication ranges")
        prefix.append(ends.index(ENDS[6]))
    starts = tuple(accumulate(map(len, commands), initial=0))
    posts = []
    for release in p.releases:
        r = release.rank
        first = prefix[r] if release.first else 0
        if not r:
            head, stop = 0, len(commands[r])
        elif first:
            head, stop = starts[r], len(commands[r])
        else:
            head, stop = starts[r-1]+prefix[r-1], prefix[r]
        if sum(commands[r][first:stop]) != release.claim.size:
            raise ValueError("lease size changed")
        posts.append(replace(release, first=first, jobs=stop-first, head=head))
    return replace(p, releases=tuple(posts))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.11.19
