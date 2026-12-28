"""V6C packet encoding and prospective sector/PI geometry. No I/O on import."""
from bisect import bisect_left, bisect_right
from functools import cache
from itertools import accumulate, pairwise
from struct import pack
from typing import NamedTuple

from .cart_leases import Claim, compile_fences
from .pi_cuts import pi_cuts
from .v6_packed_experts import EXTENT, LAYOUT, LIMIT, LOGICAL, ORIGINAL, SCRATCH, SLATE
from .v6_schedule import K144, PAGE, PI_PAGE_BYTES, SECTOR

NATIVE = {"q4": 144, "q6": 210}
PACKET = {"q4": 1184, "q6": 1680}
ACTIVATION = {"q4": 528, "q6": 288}
# Weight DMA, CPU metadata start, SP output bytes, SP weight address, SP output address.
KERNEL = {"q4": (1152, 1152, 64, 0x640, 0xe00),
          "q6": (1664, 1664, 32, 0x240, 0xf60)}
ENDS = tuple(accumulate(K144, initial=0))
GATE = 24 * PACKET["q4"]
HEAD = 48 * PACKET["q6"]
STABLE_EXTENT = (0x02530000, EXTENT[1])
SHAPES = {"gate4": ("q4", 64, 3), "up4": ("q4", 64, 3),
          "dn4": ("q4", 64, 2), "dn6": ("q6", 64, 2), "head6": ("q6", 128, 3)}


def _q4_coeff(block, g):
    if g < 4:
        return block[4 + g] & 63, block[8 + g] & 63
    return ((block[8 + g] & 15) | ((block[g] >> 6) << 4),
            (block[8 + g] >> 4) | ((block[4 + g] >> 6) << 4))


def _q6_native_index(j):
    half, lane, t = j // 128, j // 32 % 4, j % 32
    return 64 * half + 32 * (lane % 2) + t, 4 * (lane // 2), 128 + 32 * half + t, 2 * lane


def encode_tile(kind, blocks):
    """Eight GGUF LE blocks in row order → one V6C packet with BE CPU halves."""
    if len(blocks) != 8 or any(len(b) != NATIVE[kind] for b in blocks):
        raise ValueError("expected eight complete native blocks")
    out = bytearray(PACKET[kind])
    for lane, block in enumerate(blocks):
        if kind == "q4":
            for j in range(0, 256, 2):
                pos, shift = 16 + (j // 64) * 32 + j % 32, 4 * (j // 32 % 2)
                out[4 * j + lane] = ((block[pos] >> shift) & 15) | ((block[pos + 1] >> shift) & 15) << 4
            for g in range(8):
                sc, mn = _q4_coeff(block, g)
                out[1024 + 8 * g + lane] = sc
                out[1088 + 8 * g + lane] = mn
            out[1152 + 2 * lane:1154 + 2 * lane] = block[0:2][::-1]
            out[1168 + 2 * lane:1170 + 2 * lane] = block[2:4][::-1]
        else:
            for j in range(256):
                lo, shift, hi, shift_hi = _q6_native_index(j)
                at = (j // 4) * 24 + lane
                out[at + 8 * (j % 4 // 2)] |= ((block[lo] >> shift) & 15) << (4 * (j % 2))
                out[at + 16] |= ((block[hi] >> shift_hi) & 3) << (2 * (j % 4))
            out[1536 + lane:1664:8] = block[192:208]
            out[1664 + 2 * lane:1666 + 2 * lane] = block[208:210][::-1]
    return bytes(out)


def unpack_lane(kind, tile, lane):
    """Reconstruct the native GGUF block in one row lane without dequantizing."""
    if len(tile) != PACKET[kind] or not 0 <= lane < 8:
        raise ValueError("invalid packet or lane")
    out = bytearray(NATIVE[kind])
    if kind == "q4":
        out[:2] = tile[1152 + 2 * lane:1154 + 2 * lane][::-1]
        out[2:4] = tile[1168 + 2 * lane:1170 + 2 * lane][::-1]
        for g in range(8):
            sc, mn = tile[1024 + 8 * g + lane], tile[1088 + 8 * g + lane]
            if sc > 63 or mn > 63:
                raise ValueError("invalid Q4 scale/min plane")
            if g < 4:
                out[4 + g] |= sc
                out[8 + g] |= mn
            else:
                out[g] |= (sc >> 4) << 6
                out[4 + g] |= (mn >> 4) << 6
                out[8 + g] = (sc & 15) | ((mn & 15) << 4)
        for j in range(256):
            code = (tile[(j // 2) * 8 + lane] >> (4 * (j % 2))) & 15
            out[16 + (j // 64) * 32 + j % 32] |= code << (4 * (j // 32 % 2))
    else:
        for j in range(256):
            lo, shift, hi, shift_hi = _q6_native_index(j)
            at = (j // 4) * 24 + lane
            code_lo = (tile[at + 8 * (j % 4 // 2)] >> (4 * (j % 2))) & 15
            code_hi = (tile[at + 16] >> (2 * (j % 4))) & 3
            out[lo] |= code_lo << shift
            out[hi] |= code_hi << shift_hi
        out[192:208] = tile[1536 + lane:1664:8]
        out[208:210] = tile[1664 + 2 * lane:1666 + 2 * lane][::-1]
    return bytes(out)


def activation_packet(kind, codes):
    """V6C DMEM bytes for already quantized signed activation codes."""
    if len(codes) != 256 or any(not -128 <= x <= 127 for x in codes):
        raise ValueError("expected 256 signed eight-bit activation codes")
    if kind == "q4":
        pair = [0] * 256
        for j in range(0, 256, 2):
            k = j // 16 * 16 + j // 2 % 8
            x, y = codes[j:j + 2]
            pair[k], pair[k + 8] = y, 16 * x - y
        sums = [sum(codes[j:j + 32]) for j in range(0, 256, 32)]
        return pack(">264h", *pair, *sums)
    if kind != "q6":
        raise ValueError("unknown activation format")
    return pack(">256b16h", *codes, *[-4 * sum(codes[j:j + 16]) for j in range(0, 256, 16)])


def encode_band(shape, native):
    """Encode a single consumer band, slab-major then eight consecutive rows."""
    kind, rows, slabs = SHAPES[shape]
    width = NATIVE[kind]
    if len(native) != rows * slabs * width:
        raise ValueError("native band length")
    return b"".join(encode_tile(kind, [native[(r * slabs + s) * width:(r * slabs + s + 1) * width]
                                       for r in range(t, t + 8)])
                    for s in range(slabs) for t in range(0, rows, 8))


def gup_slabs(gate, up):
    """PI ranges (cart, bytes, paired packet offset) for one matched band pair."""
    per_slab = 8 * PACKET["q4"]
    return tuple((base + s * per_slab, per_slab, (2 * s + m) * per_slab)
                 for s in range(3) for m, base in enumerate((gate, up)))


def encode_gup(gate, up):
    """V6C paired layout for two native 64-row ×768 matrices."""
    g, u = encode_band("gate4", gate), encode_band("up4", up)
    slab = 8 * PACKET["q4"]
    return b"".join(data[a:a+slab] for a in range(0,GATE,slab) for data in (g,u))


def embedding_tiles(row):
    """Byte offsets of a token's three Q6 tiles in a tightly packed head."""
    if not 0 <= row < 32000:
        raise ValueError("vocabulary row")
    band, within = divmod(row, 128)
    return tuple(band * HEAD + (s * 16 + within // 8) * PACKET["q6"] for s in range(3))


def embedding_native_row(row, tiles):
    """Recover three GGUF blocks from separately gathered head tiles."""
    if len(tiles) != 3:
        raise ValueError("expected three head tiles")
    embedding_tiles(row)
    return b"".join(unpack_lane("q6", tile, row % 8) for tile in tiles)


def head_pi(base, band):
    """(Cart byte, PI length) requests for one complete head band."""
    if not 0 <= band < 250 or base < 0 or base % 8:
        raise ValueError("invalid tied head address")
    return tuple(pi_cuts(base + band * HEAD, HEAD, PI_PAGE_BYTES, cap=65536))


def embedding_pi(base, row):
    """Three independent PI gathers for embedding_native_row, with real seams."""
    if base < 0 or base % 8:
        raise ValueError("invalid tied head address")
    return tuple(tuple(pi_cuts(base + start, PACKET["q6"], PI_PAGE_BYTES))
                 for start in embedding_tiles(row))


@cache
def offsets(down):
    """Packed byte edges. The down argument is the old native row width."""
    if down not in (288, 420):
        raise ValueError("invalid down kind")
    return tuple(accumulate((GATE,) * 16 + (64 * (296 if down == 288 else 420),) * 12, initial=0))


def _sector(byte):
    return (byte + SECTOR - 1) // SECTOR


@cache
def frontier(e, down, mode="logical"):
    """Conservative sector cover of a logical checkpoint or whole-band floor.

    A fractional checkpoint is a transport boundary only. Readiness always
    checks the complete packed band, never a fraction of a transposed tile.
    """
    if mode not in ("logical", "bands") or not 0 <= e <= ENDS[-1]:
        raise ValueError("invalid logical endpoint or cut mode")
    edges = offsets(down)
    band = bisect_right(LOGICAL, e * SECTOR) - 1
    if mode == "bands" or band == 28:
        return _sector(edges[band])
    size = 148 if band < 16 or down == 288 else 210
    blocks = (e * SECTOR - LOGICAL[band] + 271) // 272
    return _sector(edges[band] + blocks * size)


@cache
def warm(width, mode="logical"):
    if width not in (111, 128, 136, frontier(PAGE, 288)):
        raise ValueError("unsupported warm width")
    return (0, width, *(frontier(p * PAGE, 288, mode) for p in range(2, 5)))


@cache
def cold(down, width, depth, mode="logical"):
    if not 0 <= depth <= 4:
        raise ValueError("invalid depth")
    ends = (warm(width, mode)[depth],
            *(frontier(depth * PAGE + e, down, mode) for e in ENDS[1:11 - depth]))
    if ends[-1] * SECTOR != offsets(down)[-1] or any(not 0 < b-a <= PAGE for a,b in pairwise(ends)):
        raise ValueError("invalid demand lengths")
    return ends


RELEASE_MODES = ("logical", "d-complete", "all-complete", "abc-prefix", "taper888", "taper888-fused")

# Only the last slice of an early fill is variable. A retained four-page
# prefix has the original extent, even in the same rank list as a recut.
FIRST_CUT = {"finish12":12,"finish13":13}
STAGED = {"stage555":555, "stage611":611, **dict.fromkeys(FIRST_CUT,611)}


class StagedCut(NamedTuple):
    ends: tuple
    first_bands: int = 0


def bind_staging(owners, release, short_ranks=()):
    """Resolve temporary depth-four ownership before pricing a release."""
    if short_ranks and (release!="stage611" or not set(short_ranks)<=set(range(4))):
        raise ValueError("only a live stage611 owner can shorten its last fill")
    if release not in STAGED:
        return release
    if len(owners)!=4:
        raise ValueError("expected four ranks")
    stops=[]
    for rank,hot in enumerate(owners):
        final=STAGED["stage555"] if rank in short_ranks else STAGED[release]
        if len(hot)==4 and SLATE[0]<=hot[-1]<SLATE[-1]+PI_PAGE_BYTES:
            if hot[-1]+(final-warm(111)[3])*SECTOR>SLATE[-1]+PI_PAGE_BYTES:
                raise ValueError("staged extension exceeds arena")
            stops.append(final)
        else:
            if rank in short_ranks:
                raise ValueError("cannot shorten a fixed prefix or an unstaged key")
            stops.append(warm(111)[len(hot)])
    return StagedCut(tuple(stops),FIRST_CUT.get(release,0))


@cache
def demand_edges(down, width, depth, rank, release="logical", mode="logical"):
    """Sector edges and the first byte whose HEAD uses the physical cuts."""
    if isinstance(release,StagedCut):
        regular,recut=demand_edges(down,width,depth,rank,"taper888",mode)
        first=release.ends[rank]
        if first==regular[0]:
            return regular,recut
        if (depth!=4 or width!=111 or first not in STAGED.values()
                or not 0<regular[1]-first<=PAGE):
            raise ValueError("invalid staged cut")
        if release.first_bands:
            # A 611-sector prefix contains just 256 B of band 12.
            # Move only the first cold boundary. The two adjacent jobs
            # cover precisely the old union. Subsequent fees and guards
            # are unchanged, including the four-job downstream tail.
            if first!=611 or release.first_bands not in FIRST_CUT.values():
                raise ValueError("invalid first-band closure")
            stop=_sector(offsets(down)[release.first_bands])
            if not (0<stop-first<=PAGE and 0<regular[2]-stop<=PAGE):
                raise ValueError("invalid physical first boundary")
            return (first,stop,*regular[2:]),recut
        return (first,*regular[1:]),recut
    if release not in RELEASE_MODES or not 0 <= rank < 4:
        raise ValueError("invalid release policy or rank")
    if release == "taper888-fused":
        # This is a PI operation after full list completion. All SD jobs
        # and predecessor ACKs use the same byte boundaries as taper888.
        return demand_edges(down,width,depth,rank,"taper888",mode)
    original = cold(down,width,depth,mode)
    if release == "logical" or (release in ("d-complete", "taper888") and rank != 3):
        return original, offsets(down)[-1]
    if mode != "logical" or width != 111:
        raise ValueError("complete-band release requires native 111-sector packing")
    edges = tuple(map(_sector, offsets(down)))
    if release == "abc-prefix" and rank != 3:
        # Keep the successor prefix/tail boundary and all tail jobs fixed.
        stop = len(original)-5
        new = list(original)
        for i in range(1,stop):
            floor = edges[bisect_right(edges,original[i])-1]
            if new[i-1] < floor and original[i+1]-floor <= PAGE:
                new[i] = floor
        if tuple(new) == original:
            return original, offsets(down)[-1]
        return tuple(new), original[0]*SECTOR
    # The last expert has no successor. Publish through complete up band
    # 16 (888 sectors), then shorten the final reads. release_plan uses
    # these same physical edges to recompile every overlapping byte fence.
    tails = ((16,21,25,27,28) if down==288 else (16,20,24,26,28)) if release=="taper888" else (18,22,26,28)
    new = (*original[:-len(tails)], *(edges[i] for i in tails))
    if any(not 0 < b-a <= PAGE for a,b in pairwise(new)):
        raise ValueError("complete-band tail exceeds descriptor bounds")
    return new, original[-len(tails)-1]*SECTOR


def scratch_jobs(down, width, depth, mode="logical", scratch=SCRATCH, *, rank=0, release="logical"):
    """(Cart byte, expert source sector, sector count), in K144 ordinal order."""
    return tuple((scratch + a * SECTOR, a, b-a)
                 for a,b in pairwise(demand_edges(down,width,depth,rank,release,mode)[0]))


def pi_bands(down, width, hot, scratch=SCRATCH, *, mode="logical", fuse_staging=False,
             staged_end=None):
    """Each band: (cart byte, bytes, band destination offset, expert byte)."""
    depth = len(hot)
    if depth > 4 or scratch < 0 or scratch % SECTOR or any(a < 0 or a % SECTOR for a in hot):
        raise ValueError("invalid scratch or warm owner")
    owners = [s * SECTOR for s in warm(width, mode)[:depth+1]]
    if staged_end is not None and owners[-1]!=staged_end*SECTOR:
        if (depth!=4 or staged_end not in STAGED.values()
                or not SLATE[0]<=hot[-1]<SLATE[-1]+PI_PAGE_BYTES):
            raise ValueError("a retained prefix cannot change length")
        owners[-1]=staged_end*SECTOR
    spans = [(a, a+y-x) for a,(x,y) in zip(hot,pairwise(owners),strict=True)]
    if (any(a < scratch + (LIMIT-SCRATCH) and end > scratch for a,end in spans) or
            any(end > b for (_,end),(b,_) in pairwise(sorted(spans)))):
        raise ValueError("overlapping warm/scratch owners")
    rows = []
    for lo,hi in pairwise(offsets(down)):
        parts = []
        x = lo
        while x < hi:
            p = bisect_right(owners,x) - 1
            if p < depth:
                addr, stop = hot[p]+x-owners[p], min(hi,owners[p+1])
            else:
                addr, stop = scratch+x, hi
            for a,n in pi_cuts(addr,stop-x,PI_PAGE_BYTES,cap=65536):
                assert (a|n|(x-lo)) & 7 == 0
                # Only adjacencies of the same expert in fully published
                # temporary pages are eligible. Persistent pins, scratch
                # and a real PI page seam always remain separate.
                if (fuse_staging and parts and p < depth and parts[-1][0]>=SLATE[0]
                        and a+n<=SLATE[-1]+PI_PAGE_BYTES
                        and parts[-1][0]+parts[-1][1]==a
                        and parts[-1][0]//PI_PAGE_BYTES==(a+n-1)//PI_PAGE_BYTES
                        and parts[-1][1]+n<=65536):
                    start,size,dst,src=parts[-1]
                    assert dst+size==x-lo and src+size==x
                    parts[-1]=(start,size+n,dst,src)
                else:
                    parts.append((a,n,x-lo,x))
                x += n
        rows.append(tuple(parts))
    return tuple(rows)


def rank_plan(down, width, hot, scratch=SCRATCH, *, mode="logical", rank=0, release="logical"):
    """(Exclusive HEAD ordinal relative to this rank, actual PI pieces)."""
    d = len(hot)
    physical, recut = demand_edges(down,width,d,rank,release,mode)
    logical = tuple(d*PAGE+e for e in ENDS[:11-d])
    # Full early HEAD is observed before demand. A complete eleventh band
    # in the extended fill needs no cold HEAD, even though the old logical
    # map used one. Partial bands still wait for every contributing byte.
    staged=isinstance(release,StagedCut)
    ready=physical[0]*SECTOR if staged and physical[0]!=warm(width,mode)[d] else 0
    # For the changed first job HEAD+1 proves every byte through the
    # new stop. The old K144 floor at 1168 would delay band 12 to HEAD+2.
    first_ready=physical[1]*SECTOR if ready and release.first_bands else 0
    return tuple((0 if b<=ready else max(bisect_left(physical,_sector(b)),
                      bisect_left(logical,old//SECTOR) if first_ready<b<=recut else 0), parts)
                 for b,old,parts in zip(offsets(down)[1:],LOGICAL[1:],
                                       pi_bands(down,width,hot,scratch,mode=mode,
                                                staged_end=physical[0] if staged else None,
                                                fuse_staging=staged or release=="taper888-fused"),strict=True))


class Publication(NamedTuple):
    rank: int
    first: int
    jobs: int
    head: int
    fence: tuple
    claims: tuple


def release_plan(down, width, depths, mode="logical", *, release="logical"):
    """Fixed predecessor HEAD guards; all writer fences in physical bytes."""
    if len(depths) != 4:
        raise ValueError("expected four ordered ranks")
    starts = tuple(accumulate((10-d for d in depths),initial=0))
    calls, groups = [], []
    for rank,d in enumerate(depths):
        jobs = scratch_jobs(down,width,d,mode,rank=rank,release=release)
        n = len(jobs)
        for lo,hi in (((0,n),) if not rank else ((0,n-4),(n-4,n))):
            need = starts[rank] - (4 if rank and not lo else 0)
            calls.append((rank,lo,hi-lo,need))
            groups.append(tuple(Claim(a,s*SECTOR,rank,e*SECTOR) for a,e,s in jobs[lo:hi]))
    fences = compile_fences(groups,regions=((SCRATCH,LIMIT),))
    return starts, tuple(Publication(*c,f,g) for c,f,g in zip(calls,fences,groups,strict=True))


@cache
def slots(plan):
    """(Prefix sectors, immutable physical starts), original identities first.

    Dense213 uses all 142 starts in the reclaimed pool and places 71 extra
    among the old 69. It moves only six old starts, all in the final 8 pages.
    Stable213 also uses the retired attention tail, only with tight_plus1024.
    """
    width = 111
    size = width * SECTOR
    legacy = list(range(*ORIGINAL, PI_PAGE_BYTES))
    if plan == "aligned62":
        return width, tuple(legacy + list(range(*EXTENT, PI_PAGE_BYTES)))
    if plan == "stable213":
        start, stop = STABLE_EXTENT
        assert LAYOUT[1] <= start < stop <= SCRATCH
        reclaimed = list(range(start, stop-size+1, size))
        tails = [a+PI_PAGE_BYTES//2 for a in legacy]
        assert len(reclaimed) == 144 and len(tails) == 69
        return width, tuple(legacy + reclaimed + tails)
    if plan != "dense213":
        raise ValueError("unknown pin map")
    split = ORIGINAL[1] - 8 * PI_PAGE_BYTES
    original_candidates = [a+j*128*SECTOR for a in range(ORIGINAL[0], split, PI_PAGE_BYTES)
                           for j in range(2)]
    original_candidates += [a+j*size for a in range(split, ORIGINAL[1], 4*PI_PAGE_BYTES)
                            for j in range(9)]
    reserved = set(legacy).intersection(original_candidates)
    fillings = iter(a for a in original_candidates if a not in reserved)
    fixed = [a if a in reserved else next(fillings) for a in legacy]
    new = list(range(EXTENT[0], EXTENT[1]-size+1, size)) + list(fillings)
    assert len(new)==213 and len(reserved)==63
    return width, tuple(fixed + new)


def gup_pi(gate_parts, up_parts):
    """Convert separately owned bands into exact paired V6C DMA scatter.

    Each input is a complete band's pi_bands result. Wait for both read
    gates (or use independent slab pointers) before starting the pair.
    """
    out = []
    per_slab = 8 * PACKET["q4"]
    for slab in range(3):
        for matrix,parts in enumerate((gate_parts,up_parts)):
            lo,hi = slab*per_slab,(slab+1)*per_slab
            base = (2*slab+matrix)*per_slab
            covered = 0
            for addr,n,offset,expert in parts:
                start,stop = max(lo,offset),min(hi,offset+n)
                if start < stop:
                    delta = start-offset
                    out.append((addr+delta,stop-start,base+start-lo,expert+delta))
                    covered += stop-start
            if covered != per_slab:
                raise ValueError("incomplete paired slab")
    return tuple(out)


def expert_directory(down_rows, first_sector=0):
    """12×24 packed bundle bases in file sectors. No assumption about card LBAs."""
    if len(down_rows) != 12 or first_sector < 0:
        raise ValueError("expected a 12-layer file layout")
    return tuple(accumulate((_sector(offsets(d)[-1]) for d in down_rows for _ in range(24)),
                            initial=first_sector))
