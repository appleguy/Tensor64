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


def _arm(panel, shape, banks):
    records=[r for r in panel["details"][shape]["cases"] if r["sp"]==banks]
    if not records:
        raise ValueError("missing SP bank control")
    def med(fn):
        return round(median(map(fn,records)))
    stats={k:med(lambda r:r[k]) for k in ("prep","total","pi_open","pi_join","work","select","bytes")}
    stats["first"]=med(lambda r:r["samples"][0]["wait0"])
    if shape=="b":
        stats["repeat"]=round(median((r["pi_join"]-r["samples"][0]["wait0"])/15 for r in records))
    return stats


def project(panel, banks="dual", vocab=VOCAB, base=1<<20, *, emit=False):
    """Replace an entire readout, including its running maximum, from one clock.

    Remove one vector prep and cold PI join per measured 16-band sample,
    then restore both once per whole vocabulary. Tail uses its own work
    envelope with its first PI already overlapping the preceding consumer.
    The separate owner claim and setup are charged by the calling lifetime.
    """
    if (panel.get("rom_zhash")!=PINS["v6-head-dual"] or panel.get("evidence")!="MEASURED-PHYS"
            or banks not in ("single","dual") or vocab not in (VOCAB,16384)):
        raise ValueError("expected the matched V6H dual panel and known vocabulary geometry")
    bands=layout(base,vocab)
    b=_arm(panel,"b",banks)
    t=_arm(panel,"t",banks)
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
        if not last:
            launch=(t["pi_open"] if i+2==len(bands) else
                    round((i+2)*b["pi_open"]/16)-round((i+1)*b["pi_open"]/16))
            charge("launch",launch,"cpu",label+" open successor")
            # Interior PI duration is censored by the concurrent SP work.
            # A wait0-based estimate is a model span. It never adds time.
            if emit:
                active=prorate(t["first"]) if i+2==len(bands) else b["first"]
                spans.append([tick,tick+min(active,work+pick),["pi"],label+" successor transfer estimate"])
        charge("consumer",work,"consumer",label+" Q6 reduction and SP joins")
        charge("winner",pick,"cpu",label+" update best")
        charge("host",band_ticks-work-pick-setup-b["repeat"],"host_fixed",label+" unclassified")
    target=b["prep"]+b["first"]-b["repeat"]+round(piece_count*(len(bands)-1)/16)+tail_wall
    # Per-sample rounded launch widths are allocated in execution order.
    if tick!=target or tick!=sum(sums.values()):
        raise ValueError(("head time mismatch",tick,target))
    size=bands[-1][0]+tail_rows*WIDTH-base
    stats=dict(requests=len(bands),pi_bytes=vocab*WIDTH,cart_bytes=size,padding=size-vocab*WIDTH,
               launches=vocab*3//8,tail=tail_rows,full_bands=len(bands)-1,
               resident_claim=panel["claim"]["count"],setup=panel["init"]["setup"],
               start=base,end=base+size,workload=banks)
    return dict(count=tick,ms=tick/MS,terms=dict(sums),stats=stats,spans=spans,
                evidence="Projected from physical Q6 V6H. Exact 72-row tail or scaled 56-row tail. "
                         "Signed scale and Q6 activation equivalence require separate tests.")

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
