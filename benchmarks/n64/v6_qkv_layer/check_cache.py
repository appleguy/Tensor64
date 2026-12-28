"""Check clean-tag reuse through the complete O strip, without physical clocks."""
import json
import importlib.util
import sys

from emit import HERE, OWNED, pinned

LINE=16
N=512


def check(o_clear):
    pinned(OWNED,"v6_qkv_owned","check_cache.py")
    folder=HERE.parent/"v6_qkv_owned"
    pinned(OWNED,"v6_qkv_owned","emit.py")
    spec=importlib.util.spec_from_file_location("owned_emit",folder/"emit.py")
    donor=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(donor)
    shared={}
    with_name=sys.modules["emit"]
    try:
        sys.modules["emit"]=donor
        exec(compile((folder/"check_cache.py").read_text(),str(folder/"check_cache.py"),"exec"),shared)
    finally:
        sys.modules["emit"]=with_name
    land=shared["geometry"]()[0]
    meta=shared["Q4_META"]
    tags=shared["initial_tags"]("first")
    live={}

    def invalidate(base, offsets):
        for off in offsets:
            line=(base+off)//LINE
            if tags.get(line%N,(-1,0))[0]==line:
                del tags[line%N]

    def dma(base,size):
        for line in range(base//LINE,(base+size)//LINE):
            live[line]=live.get(line,0)+1

    def consume(lines):
        for line in lines:
            tag,version=tags.get(line%N,(-1,0))
            if tag==line and version!=live.get(line,0):
                return line*LINE
            tags[line%N]=(line,live.get(line,0))
        return None

    invalidate(land[0],meta)
    invalidate(land[4],range(0,8192,LINE))
    for kind,base,arg in shared["events"]():
        if kind=="dma":
            dma(base,arg)
        elif consume(shared["lines_read"](kind,base,arg)) is not None:
            raise ValueError("stale QKV before O")
    for b in range(1,12):
        base=land[b%4]
        if b in o_clear:
            invalidate(base,meta)
        dma(base,28416)
        bad=consume((base+off)//LINE for off in meta)
        if bad is not None:
            return b,bad
    return None


if __name__=="__main__":
    assert check({4,8}) is None
    missing4=check({8})
    missing8=check({4})
    assert missing4 and missing4[0]==4 and missing8 and missing8[0]==8
    print(json.dumps({"reduced_o_visits":96,"without_o4_mask":missing4,"without_o8_mask":missing8},indent=2))
