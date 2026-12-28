"""Shared Q6 tied-table addresses and the measured 104-row streaming schedule."""
from collections import Counter
from functools import lru_cache
from statistics import median

from .pi_cuts import pi_cuts
from .v6_stream_price import PINS

PAGE=131072
WIDTH=630
ROWS=104
TILE=1680
MS=46875
VOCAB=32000


@lru_cache(maxsize=16)
def layout(base, vocab=VOCAB):
    """Keep two 65,520-byte payloads in a cart page. Only the last band may shrink."""
    if base<0 or base%PAGE or vocab<=0 or vocab%8:
        raise ValueError("expected a page-aligned table with complete groups of eight")
    parts=[]
    for i,token in enumerate(range(0,vocab,ROWS)):
        n=min(ROWS,vocab-token)
        a=base+(i//2)*PAGE+(i%2)*ROWS*WIDTH
        if list(pi_cuts(a,n*WIDTH,PAGE,cap=65536))!=[(a,n*WIDTH)]:
            raise ValueError("a band crosses a page or a PI cap")
        parts.append((a,n))
    return tuple(parts)


def gather(base, token, vocab=VOCAB):
    if not 0<=token<vocab:
        raise ValueError("bad token")
    i,k=divmod(token,ROWS)
    address,n=layout(base,vocab)[i]
    return tuple((address+(slab*(n//8)+k//8)*TILE,TILE) for slab in range(3))


def _arm(panel, shape, banks, *, signed=False, pair=None):
    cases=panel["details"][shape]["cases"]
    if signed:
        # The last 72 rows only have a d kernel. Keep adjacent control pairs,
        # including identical positions in the stream, on the two full arms.
        impl="d" if shape=="t" or banks=="dual" else "p"
        records=[r for r in cases if r["impl"]==impl and
                 (shape=="t" or (r["id"]>=2 if pair is None else r["id"]//2==pair))]
    else:
        records=[r for r in cases if r["sp"]==banks]
    if not records:
        raise ValueError("missing SP bank control")
    def med(fn):
        return round(median(map(fn,records)))
    stats={k:med(lambda r:r[k]) for k in ("prep","total","pi_open","pi_join","work","select","bytes")}
    first_key="pi_join" if signed else "wait0"
    stats["first"]=med(lambda r:r["samples"][0][first_key])
    if signed:
        stats["imem"]=med(lambda r:r["imem"])
    if shape=="b":
        stats["repeat"]=round(median((r["pi_join"]-r["samples"][0][first_key])/15 for r in records))
    return stats


def project(panel, banks="dual", vocab=VOCAB, base=1<<20, *, emit=False, setup_panel=None, pair=None):
    """Replace an entire readout, including its running maximum, from one clock.

    Remove one vector prep and cold PI join per measured 16-band sample,
    then restore both once per whole vocabulary. Tail uses its own work
    envelope with its first PI already overlapping the preceding consumer.
    The owner claim is external. Legacy V6H has a one-time setup. Signed
    V6HS reloads the image every prediction and switches for the dual tail.
    """
    signed=panel.get("rom_zhash")==PINS["v6-head-signed-stream"]
    if signed:
        if (panel.get("evidence")!="MEASURED-PHYS" or banks not in ("dual","strips")
                or not setup_panel or setup_panel.get("rom_zhash")!=PINS["v6-head-dual"]
                or setup_panel.get("evidence")!="MEASURED-PHYS" or pair not in (None,0,1,2,3)
                or vocab not in (VOCAB,16384)):
            raise ValueError("signed stream requires the measured setup, paired arms and known layout")
    elif (panel.get("rom_zhash")!=PINS["v6-head-dual"] or panel.get("evidence")!="MEASURED-PHYS"
            or banks not in ("single","dual") or vocab not in (VOCAB,16384) or pair is not None):
        raise ValueError("expected the matched V6H dual panel and known vocabulary geometry")
    bands=layout(base,vocab)
    b=_arm(panel,"b",banks,signed=signed,pair=pair)
    t=_arm(panel,"t",banks,signed=signed)
    # Marginal host cost is anchored to complete stream wall to preserve
    # uninstrumented work. Only measured first-wait0 is treated as cold.
    piece_count=b["total"]-b["prep"]-b["first"]+b["repeat"]
    tail_rows=bands[-1][1]
    def prorate(x):
        return round(x*tail_rows/72)
    tail_wall=t["total"]-t["prep"]-t["first"]+b["repeat"]
    if tail_rows!=72:
        tail_wall+=prorate(t["work"]+t["select"])-t["work"]-t["select"]
    sums=Counter()
    spans=[]
    tick=0
    def charge(key,n,engine,label):
        nonlocal tick
        if n<0:
            raise ValueError((key,n))
        if emit and n:
            spans.append([tick,tick+n,[engine],label])
        sums[key]+=n
        tick+=n

    if signed:
        # The V6HS CASE setup includes test poisoning. V6H load_setup
        # contains just the dual image and constants. Replace only its
        # IMEM portion by the paired difference for the strips.
        baseline=_arm(panel,"b","dual",signed=True,pair=pair)
        entry=setup_panel["init"]["setup"]+b["imem"]-baseline["imem"]
        charge("image",entry,"prep","Q6 image and constants · calibrated setup")
    charge("prep",b["prep"],"cpu","Prepare one Q6 vocabulary vector")
    charge("launch",round(b["pi_open"]/16),"cpu","Open first output PI")
    charge("cold",b["first"],"pi","Read first output band")
    for i,(addr,n) in enumerate(bands):
        last=i==len(bands)-1
        def take(x):
            return round((i+1)*x/16)-round(i*x/16)
        band_ticks=tail_wall if last else take(piece_count)
        work=prorate(t["work"]) if last else take(b["work"])
        pick=prorate(t["select"]) if last else take(b["select"])
        setup=t["pi_open"] if last else take(b["pi_open"])
        label=f"Output {i} · {n} rows"
        if i:
            charge("join",b["repeat"],"cpu",label+" join")
        if last and signed and banks=="strips":
            charge("image",t["imem"],"prep","Restore dual Q6 IMEM for the tail")
        if not last:
            launch=(t["pi_open"] if i+2==len(bands) else
                    round((i+2)*b["pi_open"]/16)-round((i+1)*b["pi_open"]/16))
            charge("launch",launch,"cpu",label+" open successor")
            # Interior PI duration is censored by the concurrent SP work.
            # A wait0-based estimate is a model span. It never adds time.
            if emit:
                active=prorate(t["first"]) if i+2==len(bands) else b["first"]
                spans.append([tick,tick+min(active,work+pick),["pi"],label+" successor transfer estimate"])
        kind=("signed strips" if banks=="strips" and not last else "signed dual") if signed else "Q6"
        charge("consumer",work,"consumer",label+" "+kind+" reduction and SP joins")
        charge("winner",pick,"cpu",label+" update best")
        charge("host",band_ticks-work-pick-setup-b["repeat"],"host_fixed",label+" unclassified")
    target=b["prep"]+b["first"]-b["repeat"]+round(piece_count*(len(bands)-1)/16)+tail_wall
    # Per-sample rounded launch widths are allocated in execution order.
    if tick!=target+sums["image"] or tick!=sum(sums.values()):
        raise ValueError(("head time mismatch",tick,target))
    size=bands[-1][0]+tail_rows*WIDTH-base
    stats=dict(requests=len(bands),pi_bytes=vocab*WIDTH,cart_bytes=size,padding=size-vocab*WIDTH,
               launches=vocab*3//8,tail=tail_rows,full_bands=len(bands)-1,
               resident_claim=panel["claim"]["count"],setup=0 if signed else panel["init"]["setup"],
               start=base,end=base+size,workload=banks)
    if signed:
        stats.update(signed=True,full_setup=entry,tail_setup=sums["image"]-entry,
                     repeat_join=b["repeat"],first_join=b["first"],pair=pair,
                     full_sp_starts=(3 if banks=="strips" else 39)*(len(bands)-1),
                     tail_sp_starts=tail_rows*3//8)
        stats["tiles"]=stats["launches"]
        stats["launches"]=stats["full_sp_starts"]+stats["tail_sp_starts"]
        return dict(count=tick,ms=tick/MS,terms=dict(sums),stats=stats,spans=spans,
                    evidence="Signed V6HS stream projection. Dual tail, measured initial transfer once. "
                             "Image setup uses V6H constants and the signed IMEM difference. "
                             "Interior PI occupancy estimated. 56-row tail, if used, is scaled.")
    return dict(count=tick,ms=tick/MS,terms=dict(sums),stats=stats,spans=spans,
                evidence="Projected from physical Q6 V6H. Exact 72-row tail or scaled 56-row tail. "
                         "Signed scale and Q6 activation equivalence require separate tests.")

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
