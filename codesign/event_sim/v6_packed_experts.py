"""Physical V8 expert bands, immutable prefix destinations and K144 scratch.

The storage format is the native Q4_K/Q6_K superblock stream in band order.
One sector has one owner even when a block or an output row crosses a job.
All PI waits use *whole* band visibility. Physical ACKs count joined bytes.
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import cache, lru_cache
from itertools import accumulate, pairwise

from .cart_leases import Claim, compile_fences
from .pi_cuts import pi_cuts
from .v6_cart_prefix import FIRST, FIXED, PAGES
from .v6_pi_lookahead import PackedTransfers
from .v6_schedule import BANDS, BUNDLE, K144, PAGE, PI_PAGE_BYTES, SECTOR, TOP, memory

LOGICAL = tuple(accumulate((52224,)*16+(34816,)*12,initial=0))
CUT = sum(K144[:6])
ENDS = tuple(accumulate(K144,initial=0))
CART, PINS = memory(False)
SCRATCH, LIMIT = CART["cold_scratch"]
EXTENT = FIRST, FIRST + PAGES * PI_PAGE_BYTES
ORIGINAL = PINS[0], PINS[FIXED]
SLATE = tuple(PINS[FIXED:])
FULL = 136
WIDTHS = (108, 128, FULL)
LAYOUT = (0x019e7400, 0x02527400)
# The tenth scratch page has room for 144 sectors only. Put the leading
# 54-sector read there and let the final 210-sector Q6 job use page zero.
SLOT = (9,1,2,3,4,5,6,7,8,0)
MODES = ("native","bands","slots","tail","pocket")
# Only explicit whole-band partitions can lend their retired bytes to
# persistent reads. The old permutation writes here, including Q6-down jobs.
DENSE_END = SCRATCH + 6*PI_PAGE_BYTES
TAIL = tuple(DENSE_END + i*(PI_PAGE_BYTES//2) for i in range(6))
# Reserve six 108-sector destinations at the start of page 6. Arrange
# measured crossings last, with the first-band crossing at lowest priority.
# The seventh position holds a regular 108-sector job. The last partial
# page is long enough for one such job too. Every cold *band* is page safe.
POCKET = tuple(DENSE_END+i*108*SECTOR for i in (0,1,3,5,4,2))
POCKET_JOB = (0,458,54,9*PAGE,PAGE,6*PAGE+648,2*PAGE+54,3*PAGE,4*PAGE,5*PAGE)


@cache
def offsets(down):
    if down not in (288,420):
        raise ValueError("expected a Q4_K or Q6_K down row")
    return tuple(accumulate((27648,)*16+(down*64,)*12,initial=0))


@cache
def frontier(e,down):
    """Logical sector endpoint to exclusive physical sector after block cover."""
    if not 0<=e<=BUNDLE:
        raise ValueError("invalid logical cut")
    b=bisect_right(LOGICAL,e*SECTOR)-1
    inside=e*SECTOR-LOGICAL[b]
    block=144 if b<16 else down//2
    n=offsets(down)[b]+(inside+271)//272*block
    return (n+SECTOR-1)//SECTOR


@cache
def warm(width,mode="native"):
    # For a shorter first reservation the adjacent job, early or cold, owns
    # the rest. Never round each job independently or discard partial blocks.
    if mode not in MODES or width not in WIDTHS:
        raise ValueError("unsupported first prefix")
    if mode!="native":
        if width!=108:
            raise ValueError("whole-band frontiers require two first bands")
        return 0,108,270,378,540
    return (0,width,*(frontier(p*PAGE,288) for p in range(2,5)))


@cache
def cold(down,width,depth,mode="native"):
    if not 0<=depth<=4:
        raise ValueError("invalid depth")
    def endpoint(e):
        if mode=="native":
            return frontier(e,down)
        n=offsets(down)[bisect_right(LOGICAL,e*SECTOR)-1]
        if n%SECTOR:
            raise ValueError("band not sector aligned")
        return n//SECTOR
    ends=(warm(width,mode)[depth],*(endpoint(depth*PAGE+e) for e in ENDS[1:11-depth]))
    if (len(ends)!=11-depth or ends[6-depth]!=(755 if mode=="native" else 702)
            or ends[-1]*SECTOR!=offsets(down)[-1]
            or any(not 0<b-a<=PAGE for a,b in pairwise(ends))):
        raise ValueError("invalid packed demand")
    return ends


def seam_cost(address,width):
    """First-order serialization proxy for sorting slots, in sectors.

    Prefer an uncut first band, then a small synchronous remainder. The
    actual scorer recomputes every carry and charge on the issued calendar.
    """
    left=PAGE-address//SECTOR%PAGE
    if left>=width or left in (54,108):
        return 0
    if left<54:
        return 2*54
    if left<108:
        return min(left-54,108-left)+1
    return min(left-108,width-left)+1


def measured_slots(cap,repack):
    """Place 108-sector prefixes with the fewest first-band crossings.

    With three starts in one page, start 3 is at least 216 sectors in,
    so its first 54-sector band must cross. Seven prefixes in three pages
    achieve the lower bound of one such crossing. The two internal seams
    leave 40 and 26 sectors to the end of a band's first page. Both are
    independently paired lengths in cross27. No special case at cold read.
    """
    areas = [EXTENT,ORIGINAL] if repack else [EXTENT]
    pages = sum((b-a)//PI_PAGE_BYTES for a,b in areas)
    n = cap + (FIXED if repack else 0)
    triples = max(0,n-2*pages)
    free = set()
    for start,end in areas:
        # Spend the reclaimed extent first to keep as many existing
        # base-69 destinations as possible at their original addresses.
        groups = min((end-start)//(3*PI_PAGE_BYTES),triples)
        triples -= groups
        bound = start+groups*3*PI_PAGE_BYTES
        for page in range(start,bound,3*PI_PAGE_BYTES):
            free.update(page+i*108*SECTOR for i in range(7))
        for page in range(bound,end,PI_PAGE_BYTES):
            free.update((page,page+128*SECTOR))
    if triples or len(free)<n:
        raise ValueError("not enough measured seam groups")
    base = list(PINS[:FIXED])
    if repack:
        keep = free.intersection(base)
        free.difference_update(keep)
        for i,x in enumerate(base):
            if x not in keep:
                base[i] = min(free,key=lambda addr:(seam_cost(addr,108),addr))
                free.remove(base[i])
    rest = sorted(free,key=lambda addr:(seam_cost(addr,108),addr))
    return tuple(base+rest[:cap])


def bind_slots(cap,width,stride,*,repack=False,ranked=True,groups=False):
    """Bind page-zero destinations to fixed extents, in training rank order.

    No held token or observed decode frequency can influence this assignment.
    The old pins can be reordered only in a build which repacks their pool.
    """
    if not (0<=cap<=219 and width in WIDTHS and width<=stride<=PAGE):
        raise ValueError("unsupported width or capacity")
    a,b=CART["attention"]
    if (not a<=LAYOUT[0]<LAYOUT[1]<=EXTENT[0]<EXTENT[1]<=b or
            not b<=SCRATCH<LIMIT<=ORIGINAL[0] or len(SLATE)!=8 or
            PINS!=list(range(PINS[0],CART["usb"][0],PI_PAGE_BYTES))):
        raise ValueError("source map changed")
    def slots(pool):
        start,end=pool
        return list(range(start,end-width*SECTOR+1,stride*SECTOR))
    primary=slots(EXTENT)
    extra=slots(ORIGINAL) if repack else []
    order=lambda x:(seam_cost(x,width),x)
    # Use the best physical addresses first only within the allowed pools.
    pool=primary+extra
    if ranked:
        pool.sort(key=order)
    n=cap+(FIXED if repack else 0)
    if len(pool)<n:
        raise ValueError("not enough non-overlapping slots")
    if repack and not ranked:
        pool=extra+primary
    if groups:
        if (width,stride,ranked)!=(108,108,True):
            raise ValueError("seven-in-three requires packed whole-band prefixes")
        mapping=measured_slots(cap,repack)
    else:
        mapping=tuple([] if repack else PINS[:FIXED])+tuple(pool[:n])
    occupied=sorted((addr,addr+width*SECTOR) for addr in mapping)
    if (any(end>lo for (_,end),(lo,_) in pairwise(occupied)) or
            any(addr%SECTOR or not any(a<=addr<end<=b for a,b in (EXTENT,ORIGINAL))
                for addr,end in occupied)):
        raise ValueError("overlapping or unaligned assignment")
    return mapping


def extra_slots(mode):
    return {"tail":TAIL,"pocket":POCKET}.get(mode,())


def tail_slots(cap,mode="tail"):
    """Keep 69 starts and the 213 placements, then use retired sectors."""
    if not 213<=cap<=219:
        raise ValueError("tail plan extends the 213 layout")
    mapping=bind_slots(213,108,108,repack=True,groups=True)
    slots=extra_slots(mode)
    end=108*SECTOR
    if (mapping[:FIXED]!=tuple(PINS[:FIXED]) or len(slots)!=6
            or max(offsets(down)[-1] for down in (288,420))>DENSE_END-SCRATCH
            or any(a+end>b for a,b in pairwise(sorted(slots)))
            or any(a<SCRATCH or a+end>LIMIT or a%SECTOR
                   or any(a<hi and a+end>lo for lo,hi in scratch_ranges(mode)) for a in slots)):
        raise ValueError("incompatible expert layout")
    return mapping+slots[:cap-213]


def scratch_ranges(mode):
    if mode not in MODES:
        raise ValueError("unknown scratch map")
    if mode=="pocket":
        return ((SCRATCH,DENSE_END),(DENSE_END+648*SECTOR,LIMIT))
    return ((SCRATCH,DENSE_END if mode=="tail" else LIMIT),)


def check_writer(mode, live, outstanding):
    """Validate changing the SD scratch writer between whole plans.

    A caller must drain pending reads and writes on the old map before
    switching. It must also retire each conflicting cache entry. No
    elapsed-time credit for switching is included in the fixed replays.
    """
    regions=scratch_ranges(mode)
    if outstanding:
        raise ValueError("old transfer still owns scratch")
    for a,b in live:
        if b<=a or any(a<hi and lo<b for lo,hi in regions):
            raise ValueError("scratch writer overlaps a retained prefix")


@dataclass(frozen=True)
class Publication:
    rank: int
    first: int
    jobs: int
    head: int
    fence: tuple
    claims: tuple


@dataclass(frozen=True)
class Releases:
    depths: tuple
    releases: tuple


@cache
def scratch(down,width,depth,mode):
    """One (cart base, reader byte, size) per actual SD descriptor."""
    jobs=[]
    for j,(a,b) in enumerate(pairwise(cold(down,width,depth,mode))):
        begin=SCRATCH+(SLOT[depth+j]*PI_PAGE_BYTES if mode=="slots" else a*SECTOR)
        if mode=="pocket":
            # Retain the offset in any leading partially warm job. Its
            # untouched beginning can still have an older live reader.
            k=depth+j
            delta=a-cold(down,width,0,mode)[k]
            begin=SCRATCH+(POCKET_JOB[k]+delta)*SECTOR
        size=(b-a)*SECTOR
        if not any(lo<=begin<begin+size<=hi for lo,hi in scratch_ranges(mode)):
            raise ValueError("job overlaps the end of scratch")
        jobs.append((begin,a*SECTOR,size))
    if mode=="pocket" and any(a+n>b for (a,_,n),(b,_,_) in pairwise(sorted(jobs))):
        raise ValueError("overlapping dense scratch writes")
    return tuple(jobs)


@cache
def release_plan(down,width,depths,mode="native"):
    """Publish A once, then B/C/D prefix and tail at their physical fences."""
    if len(depths)!=TOP:
        raise ValueError("expected four ordered ranks")
    starts=tuple(accumulate((10-d for d in depths),initial=0))
    groups=[]
    calls=[]
    for rank,d in enumerate(depths):
        jobs=scratch(down,width,d,mode)
        last=len(jobs)
        for left,right in (((0,last),) if not rank else ((0,last-4),(last-4,last))):
            need=(starts[rank]-(0 if left else 4)) if rank else 0
            groups.append(tuple(Claim(addr,n,rank,off) for addr,off,n in jobs[left:right]))
            calls.append((rank,left,right-left,need))
    fences=compile_fences(groups,regions=scratch_ranges(mode))
    releases=tuple(Publication(*call,fence,g) for call,fence,g in zip(calls,fences,groups,strict=True))
    return starts,Releases(depths,releases)


@lru_cache(16384)
def rank_pieces(down,width,owners,hit=False,mode="native",reissue=False):
    """Reassemble each band from sector owners and absolute PI pages."""
    d=len(owners)
    hot=tuple(s*SECTOR for s in warm(width,mode)[:d+1])
    for i,a in enumerate(owners):
        stop=a+hot[i+1]-hot[i]
        if a<LIMIT and stop>SCRATCH and not (
                not i and a in extra_slots(mode) and stop==a+108*SECTOR):
            raise ValueError("a retained prefix aliases live scratch")
    ends=tuple(s*SECTOR for s in cold(down,width,d,mode))
    jobs=scratch(down,width,d,mode)
    logical=tuple((d*PAGE+e)*SECTOR for e in ENDS[:11-d])
    rows=[]
    for band,(lo,hi) in enumerate(pairwise(offsets(down))):
        need=bisect_left(ends,hi)
        # Preserve at least the old whole-band observation, even if different
        # packing or rounding could allow earlier access.
        need=max(need,bisect_left(logical,LOGICAL[band+1]))
        parts=[]
        x=lo
        while x<hi:
            pos=bisect_right(hot,x)-1
            if pos<d:
                src=owners[pos]+x-hot[pos]
                stop=min(hi,hot[pos+1])
            elif mode in ("slots","pocket"):
                addr,offset,n=jobs[bisect_right(ends,x)-1]
                src=addr+x-offset
                stop=min(hi,offset+n)
            else:
                src=SCRATCH+x
                stop=hi
            # Hardware reissue can remove an internal page edge only within
            # one fully observed, contiguous SDRAM owner. A split between two
            # owners remains mandatory even at adjacent physical addresses.
            # True is an explicit all-width sensitivity. With measured
            # prices only the covered (length, bytes before seam) may merge.
            left=PI_PAGE_BYTES-src%PI_PAGE_BYTES
            if reissue is True or (reissue and (stop-x,left) in reissue):
                if not 0<=src<src+stop-x<=CART["usb"][0] or stop-x>65536:
                    raise ValueError("reissue outside linear SDRAM or PI length")
                chunks=((src,stop-x),)
            else:
                chunks=pi_cuts(src,stop-x,PI_PAGE_BYTES,cap=65536)
            for addr,size in chunks:
                if (addr|size|(x-lo))&7:
                    raise ValueError("misaligned transfer")
                parts.append((addr,size,x-lo,x))
                x+=size
        if not parts or x!=hi or sum(p[1] for p in parts)!=hi-lo:
            raise ValueError("incomplete consumer")
        if hit and not band:
            # No cart transaction is issued on a whole RDRAM hit. Retain
            # one zero-wire control path, independent of physical seams.
            parts=[(None,hi-lo,0,lo)]
        rows.append((need,tuple(parts)))
    return tuple(rows)


def transfers(down,width,owners,hits,mode="native",reissue=False):
    depths=tuple(map(len,owners))
    starts,placement=release_plan(down,width,depths,mode)
    rows=[]
    for r,hot in enumerate(owners):
        for head,parts in rank_pieces(down,width,hot,bool(hits>>r&1),mode,reissue):
            rows.append((starts[r]+head if head else 0,parts))
    return placement,PackedTransfers(starts,tuple(rows),offsets(down)[-1],27648)


def v6c_transfers(down,owners,*,release="logical"):
    """Bind V6C byte fences and PI fragments without changing old geometry."""
    from . import v6_consumer_pack as v6c
    depths=tuple(map(len,owners))
    starts,releases=v6c.release_plan(down,111,depths,release=release)
    rows=[]
    for rank,hot in enumerate(owners):
        for head,parts in v6c.rank_plan(down,111,hot,rank=rank,release=release):
            rows.append((starts[rank]+head if head else 0,parts))
    return Releases(depths,releases),PackedTransfers(starts,tuple(rows),v6c.offsets(down)[-1],v6c.GATE)


def bridge_mask(plan,hits):
    return sum(1<<(r-1) for r in range(1,TOP)
               if not (hits>>r)&1 and not plan.rows[r*BANDS][0]
               and len(plan.rows[r*BANDS][1])==1)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22.37
