"""Native affine DMEM enumeration and conditional SP/CPU/SD calendar comparison."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import cache
import json
from pathlib import Path

from .v8_native_affine import IMEM, PLANS, WORDS, batch, transformations
from .v8_native_overlap import STEPS
from .v8_native_buffers import calendar, projection_runs
from .v8_sd_profile import HZ, observations

DMEM = 4096
BLOCK = 256
WEIGHT = 144
RAW = 32


def layout(cols, banks, params=8):
    """Pack aligned half-open byte intervals, including over-limit examples."""
    if cols <= 0 or cols % BLOCK or not banks or min(banks) <= 0 or params < 8 or params % 8:
        raise ValueError("invalid native affine layout")
    blocks = cols // BLOCK
    regions = {}
    end = 0
    sizes = [("activation", 2*cols)]
    sizes += [(f"weights{i}", rows * blocks * WEIGHT) for i, rows in enumerate(banks)]
    sizes += [(f"raw{i}", rows * blocks * RAW) for i, rows in enumerate(banks)]
    sizes.append(("params", params))
    for name, size in sizes:
        align = 8 if name == "params" else 16
        start = (end + align - 1) // align * align
        end = start + size
        regions[name] = (start, end)
    return dict(regions=regions, end=end, free=DMEM-end, fits=end<=DMEM)


def enumerate_pairs(cols, params=8):
    limit = (DMEM-2*cols-params) // ((cols//BLOCK)*(WEIGHT+RAW))
    if limit < 2:
        return []
    return [(a,b) for a in range(1,limit) for b in range(1,a+1)
            if layout(cols,(a,b),params)["fits"]]


def jobs_for_tile(tile, jobs):
    """Forward/reverse traversal keeps the preceding activation in DMEM."""
    return range(jobs) if tile % 2 == 0 else range(jobs-1,-1,-1)


def row_words(cols):
    # native.S: two row-setup and three row-end words, four 45-word
    # nibble pairs plus four block-control words per 256 coefficients.
    return 5 + 184*(cols//BLOCK)


@dataclass(frozen=True)
class Price:
    # Illustrative Count coefficients. No console or Ares fit is assumed.
    dma_fixed: int = 24
    dma_bytes_per_count: int = 8
    rsp_count_num: int = 3
    rsp_count_den: int = 4
    launch: int = 80
    fold_block: int = 260
    raw_join: int = 24
    dispatch: int = 40
    activation_prepare_block: int = 840
    restage_row: int = 0
    sp_overlap: bool = True

    def __post_init__(self):
        if min(self.dma_bytes_per_count,self.rsp_count_den,self.rsp_count_num) <= 0:
            raise ValueError("service rates must be positive")
        if min(self.dma_fixed,self.launch,self.fold_block,self.raw_join,self.dispatch,
               self.activation_prepare_block,self.restage_row) < 0:
            raise ValueError("stage charges must be nonnegative")

    def dma(self, size):
        return self.dma_fixed + (size+self.dma_bytes_per_count-1)//self.dma_bytes_per_count

    def rsp(self, words):
        return (words*self.rsp_count_num+self.rsp_count_den-1)//self.rsp_count_den


def intersect(one, two):
    """Measure overlap between two ordered, internally disjoint timelines."""
    i = j = ticks = 0
    while i < len(one) and j < len(two):
        a,b = one[i]
        c,d = two[j]
        ticks += max(0,min(b,d)-max(a,c))
        if b <= d:
            i += 1
        else:
            j += 1
    return ticks


@cache
def compare_band(rows, jobs, cols, price, policy, *, sp_tail=True):
    """Band begins with its original bytes in RDRAM and ends after all folds.

    Alternating retains a weight tile across jobs and a last activation across
    tiles. The pipelined alternating case can fold after raw PI-free SP DMA
    while RSP works again. Persistent retains one activation across the whole
    band, with a single DMA owner and two DMEM/RDRAM return slots.
    """
    if policy not in ("alternating", "alternating_fold", "persistent"):
        raise ValueError("unknown policy")
    control = batch(rows, jobs, cols)
    blocks = cols//BLOCK
    stride, raw = blocks*WEIGHT, blocks*RAW
    persistent = policy == "persistent"
    if persistent:
        tile = max(b for a,b in enumerate_pairs(cols,32) if a == b)
    else:
        tile = 4
    n, tail = divmod(rows,tile)
    sizes = [tile]*n
    if persistent and sp_tail and tail:
        sizes.append(tail)
        tail = 0

    dma_active, rsp_active, cpu_active = [], [], []
    c = Counter(rows=rows, jobs=jobs, scalar_dots=tail*jobs, outputs=rows*jobs)
    dma_end = rsp_end = cpu_end = front = 0

    def dma(kind, size, ready):
        nonlocal dma_end
        start = max(ready,dma_end)
        dma_end = start+price.dma(size)
        dma_active.append((start,dma_end))
        c[kind+"_B"] += size
        c[kind+"_dmas"] += 1
        return dma_end

    def cpu(kind, duration, ready):
        nonlocal cpu_end
        start = max(ready,cpu_end)
        cpu_end = start+duration
        cpu_active.append((start,cpu_end))
        c[kind+"_count"] += duration
        return cpu_end

    def rsp(size, ready, startup, dispatch):
        nonlocal rsp_end
        start = max(ready,rsp_end)
        words = size*row_words(cols)+startup
        rsp_end = start+price.rsp(words)+dispatch
        rsp_active.append((start,rsp_end))
        c["rsp_words"] += words
        c["dispatcher_count"] += dispatch
        return start,rsp_end

    if sizes:
        # Quant/shift once per logical job into owned RDRAM. Same charge in both
        # schedules. Control shape is once/band, persistent descriptor once/job.
        front = cpu("prepare",jobs*blocks*price.activation_prepare_block,0)
    returned, consumed = [], []

    def fold(size, done):
        returned.append(done)
        consumed.append(cpu("fold",size*blocks*price.fold_block+price.raw_join,done))

    if sizes and persistent:
        for _ in range(jobs):
            # Reload or republish the native RDRAM band once per input as needed.
            front = cpu("restage",sum(sizes)*price.restage_row,front)
            front = dma("activation",2*cols,front)
            front = dma("shape",32,front)
            ready = dma("weight",sizes[0]*stride,front)
            front = cpu("launch",price.launch,ready)
            c["launches"] += 1
            for i,size in enumerate(sizes):
                k = len(returned)
                # Before recycling a DMEM raw bank, its previous RSP DMA must
                # retire. CPU acknowledgement separately protects RDRAM reuse.
                start,end = rsp(size,max(front,ready,returned[k-2] if k>=2 else 0,
                                         dma_end if not price.sp_overlap else 0),
                                11 if i==0 else 0,price.dispatch)
                if i+1 < len(sizes):
                    ready = dma("weight",sizes[i+1]*stride,start if price.sp_overlap else end)
                fold(size,dma("return",size*raw,max(end,consumed[k-2] if k>=2 else 0)))
            front = max(rsp_end,dma_end,cpu_end)
            c["task_final_dma_count"] += dma_end-rsp_end
            c["task_final_fold_count"] += front-dma_end
    elif sizes:
        front = dma("shape",8,front)
        loaded = None
        for t,size in enumerate(sizes):
            front = dma("weight",size*stride,front)
            for job in jobs_for_tile(t,jobs):
                if job != loaded:
                    front = dma("activation",2*cols,front)
                    loaded = job
                front = cpu("launch",price.launch,front)
                c["launches"] += 1
                _,end = rsp(size,front,11,0)
                k = len(returned)
                front = dma("return",size*raw,max(end,consumed[k-2] if k>=2 else 0))
                fold(size,front)
                if policy == "alternating":
                    front = cpu_end
        assert c["weight_B"] == control["tile_weight_bytes"]
        assert c["activation_B"] == control["tile_activation_bytes"]
        assert c["rsp_words"] == c["launches"] * WORDS[cols]

    steady_end = max(front,dma_end,rsp_end,cpu_end)
    serial_tail = tail*jobs*cols*15//4
    c["scalar_count"] = serial_tail
    c["wall"] = steady_end+serial_tail
    c["dma_count"] = sum(b-a for a,b in dma_active)
    c["rsp_count"] = sum(b-a for a,b in rsp_active)
    c["cpu_count"] = sum(b-a for a,b in cpu_active)+serial_tail
    c["dma_rsp_overlap"] = intersect(dma_active,rsp_active)
    c["fold_drain_count"] = max(0,cpu_end-max(rsp_end,dma_end))
    # Difference from serial resource occupancy, so triple overlap can save
    # two resource-Count in one wall-Count. DMA/RSP overlap is also reported
    # separately as actual interval intersection in this schedule.
    c["resource_overlap_count"] = c["dma_count"]+c["rsp_count"]+c["cpu_count"]-c["wall"]
    c["sp_B"] = sum(c[x+"_B"] for x in ("weight","activation","return","shape"))
    c["sp_dmas"] = sum(c[x+"_dmas"] for x in ("weight","activation","return","shape"))
    return c


def read_identity(identity):
    files = [Path(p) for p in json.loads(identity.read_text())["inputs"]]
    census, physical, tape, routes, scalar = [
        file.read_text() if i in (2,3) else json.loads(file.read_text())
        for i,file in enumerate(files[:5])
    ]
    parts, control = projection_runs(census, observations(physical), tape, routes, scalar)
    prices, _, _, _ = transformations(census,tape,routes,scalar,parts)
    return parts,control,prices


def compare_archive(identity, price, *, sp_tail=True):
    parts, control, shapes = read_identity(identity)
    out = {}
    through = {}
    for policy in ("alternating","alternating_fold","persistent","hybrid"):
        totals, by_width = Counter(), {k:Counter() for k in WORDS}
        priced = {}
        for step in STEPS:
            priced[step] = []
            for call in parts[step]:
                m = shapes.get(call.index)
                if m is not None:
                    cols = m["terms"]//m["output_dots"]
                    args = m["band_rows"],m["jobs"],cols,price
                    if policy == "hybrid":
                        data = min((compare_band(*args,p,sp_tail=sp_tail)
                                    for p in ("alternating_fold","persistent")),
                                   key=lambda c: c["wall"])
                    else:
                        data = compare_band(*args,policy,sp_tail=sp_tail)
                    totals.update(data)
                    by_width[cols].update(data)
                    call = replace(call,slots=data["wall"]*2)
                priced[step].append(call)
        transport = {k:calendar(priced,control,scope,depth,**opts)["exposed_s"]
                     for k,(scope,depth,opts) in PLANS.items()}
        serial = totals["wall"]/HZ
        through[policy] = {k: serial+v for k,v in transport.items()}
        out[policy] = dict(totals=totals, by_width=by_width, work_s=serial,
                           exposed_transport_s=transport,
                           paired_work_plus_transport_s=through[policy])
    return out


def study(price, identity=None):
    policies = ("alternating","alternating_fold","persistent")
    result = dict(evidence="SIM-UNVALIDATED", price=asdict(price), layouts={}, bands=[])
    for cols, tile in ((512,4),(768,2)):
        result["layouts"][cols] = dict(
            pairs=enumerate_pairs(cols), compact=layout(cols,(tile,tile)),
            descriptor=layout(cols,(tile,tile),32))
        for rows in (3,5,64,241,362):
            for jobs in (1,2,4,23):
                result["bands"].append(dict(cols=cols,rows=rows,jobs=jobs,
                     **{p:compare_band(rows,jobs,cols,price,p) for p in policies},
                     no_rsp_dma_overlap=compare_band(rows,jobs,cols,
                           replace(price,sp_overlap=False),"persistent"),
                     scalar_remainder=compare_band(rows,jobs,cols,price,
                                                   "persistent",sp_tail=False)))
    result["mixed_768_4_1"] = layout(768,(4,1))
    result["shared_imem_donor_B"] = IMEM
    if identity:
        result["archive"] = compare_archive(identity,price)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--identity",type=Path,help="archived .346 tracking identity")
    p.add_argument("--no-sp-overlap",action="store_true")
    p.add_argument("--price",type=Path,help="JSON overrides for named Count assumptions")
    args=p.parse_args()
    overrides=json.loads(args.price.read_text()) if args.price else {}
    if args.no_sp_overlap:
        overrides["sp_overlap"]=False
    print(json.dumps(study(Price(**overrides),args.identity),indent=2))


if __name__ == "__main__":
    main()
