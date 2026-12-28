"""Bound stale weight tags using the reordered V and Q/K read windows."""
from collections import defaultdict
import json

from check_receipt import base_checker

LINE=16
LINES=512
Q4_META=tuple(1184*tile+1152+off for tile in range(24) for off in (0,16))
LAND=(0x28ab80,0x64ff00,0x27df00,0x477f00,0x641f00)


def check(reader_evicts=True, clear_o=(4,8), stale_seed=None):
    plan=base_checker().__globals__["qkv_expected"]()
    meta=lambda base: tuple((base+off)//LINE for off in Q4_META)
    # Charge actual first-use maintenance, then seed surviving clean V0
    # lines and old Q/K trailers conservatively. Old O tags have the same
    # physical addresses as the three V fills and are displaced on V reads.
    tags={line%LINES:(line,0) for line in range(LAND[4]//LINE,LAND[4]//LINE+LINES)}
    tags.update({line%LINES:(line,0) for line in meta(LAND[0])})
    if stale_seed is not None:
        tags.update({line%LINES:(line,0) for line in stale_seed})
    live=defaultdict(int)

    def invalidate(lines):
        for line in lines:
            if tags.get(line%LINES,(-1,0))[0]==line:
                del tags[line%LINES]

    def dma(base,size):
        for line in range(base//LINE,(base+size)//LINE):
            live[line]+=1

    def consume(lines):
        for line in lines:
            tag,version=tags.get(line%LINES,(-1,0))
            if tag==line and version!=live[line]:
                return line*LINE
            tags[line%LINES]=(line,live[line])
        return None

    def vread(base,first,groups):
        lo=base+first*1088  # 32 rows of 34 B per group, including scales
        return consume(range(lo//LINE,(lo+groups*1088)//LINE))

    invalidate(meta(LAND[0]))
    invalidate(range(LAND[4]//LINE,LAND[4]//LINE+LINES))
    dma(LAND[0],28416)
    dma(LAND[4],52224)
    received=defaultdict(int)
    pending=0
    for seg,(band,_,_,dst,size,slot) in enumerate(plan):
        conflict=pending is not None and slot==0
        chunk=2 if conflict else 8
        vbase=LAND[seg//6 or 4]
        group=seg%6*8
        if not conflict:
            dma(dst,size)
        bad=vread(vbase,group,chunk)
        if bad is not None:
            return "V",seg,bad
        if pending is not None:
            bad=consume(meta(LAND[0]))
            if bad is not None:
                return "QK",pending,bad
        if conflict:
            dma(dst,size)
            bad=vread(vbase,group+chunk,8-chunk)
            if bad is not None:
                return "V",seg,bad
        received[band]+=size
        pending=band if band<16 and received[band]==28416 else None
    if reader_evicts:
        # Head 0 alone visits 34 adjacent 256 B K rows in the expanded
        # low block before O starts. This already replaces every index.
        lo=0x15d3e0//LINE
        assert consume(range(lo,lo+34*256//LINE)) is None
    for b in range(12):
        base=LAND[b%4]
        if b:
            if b in clear_o:
                invalidate(meta(base))
            dma(base,28416)
        bad=consume(meta(base))
        if bad is not None:
            return "O",b,bad
    return None


if __name__=="__main__":
    assert check() is None
    seeds=[]
    for base,size in zip(LAND,(28416,52224,52224,52224,52224)):
        end=(base+size)//LINE
        seeds.extend(range(lo,min(lo+LINES,end)) for lo in range(base//LINE,end,LINES))
    for seed in seeds:
        assert check(stale_seed=seed) is None
    without_reader=check(reader_evicts=False)
    without_o4=check(clear_o=(8,))
    without_o8=check(clear_o=(4,))
    assert without_reader and without_reader[:2]==("O",0)
    assert without_o4 and without_o4[:2]==("O",4)
    assert without_o8 and without_o8[:2]==("O",8)
    print(json.dumps(dict(stale=None,single_slice_seeds=len(seeds),without_reader=without_reader,
                          without_o4=without_o4,without_o8=without_o8)))
