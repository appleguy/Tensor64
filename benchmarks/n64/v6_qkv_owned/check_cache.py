"""Conservative direct-map model over the fixture's scheduled cache accesses."""
from collections import defaultdict
from functools import lru_cache
import json

from emit import HERE, TRAIN_PIN, pinned


LINE = 16
LINES = 512
Q4_META = tuple(1184 * tile + 1152 + off
                for tile in range(24) for off in (0,16))


@lru_cache(maxsize=1)
def geometry():
    donor = HERE.parent / "v6_qkv_train"
    source = pinned("check_receipt.py",donor,TRAIN_PIN)
    scope = {}
    exec(compile(source,str(donor / "check_receipt.py"),"exec"),scope)
    return scope["LANDINGS"], scope["LENGTHS"], tuple(scope["expected"]("t"))


def weight_touches(base, window):
    """V6X32 loads the two code streams, then reads both scales of the pair."""
    for off in range(window*8704,(window+1)*8704,68):
        for col in range(32):
            yield base+off+2+col
            yield base+off+36+col
        yield base+off
        yield base+off+34


def events():
    land, lengths, train = geometry()
    yield "dma", land[0], lengths[0]
    yield "dma", land[4], lengths[16]
    received = defaultdict(int)
    for i,(band,_,_,dst,size,_) in enumerate(train):
        yield "read", land[(i//6 or 4)], i%6
        yield "dma", dst, size
        received[band]+=size
        qk = 0 if i==0 else band if band<16 and received[band]==lengths[band] else None
        if qk is not None:
            yield "q4", land[0], qk
    yield "q4", land[0], 20


def lines_read(kind, bank, window):
    addrs = weight_touches(bank,window) if kind=="read" else (bank+off for off in Q4_META)
    return (address//LINE for address in addrs)


def initial_tags(seed):
    land,_,_ = geometry()
    state = {}
    if seed=="first":
        for kind,bank,window in events():
            if kind!="dma":
                for line in lines_read(kind,bank,window):
                    state.setdefault(line%LINES,(line,0))
    else:
        for offset in range(LINES):
            tag = land[4]//LINE+offset
            state[tag%LINES] = (tag,0)
        if seed=="mixed":
            for off in Q4_META:
                tag = (land[0]+off)//LINE
                state[tag%LINES] = (tag,0)
    return state


def simulate(seed, q_pre=True, v_pre=True):
    land,_,_ = geometry()
    tags=initial_tags(seed)
    generation=defaultdict(int)

    def invalidate(line):
        index=line%LINES
        if tags.get(index,(-1,0))[0]==line:
            del tags[index]

    if q_pre:
        for off in Q4_META:
            invalidate((land[0]+off)//LINE)
    if v_pre:
        for line in range(land[4]//LINE,land[4]//LINE+LINES):
            invalidate(line)
    for kind,base,arg in events():
        if kind=="dma":
            for line in range(base//LINE,(base+arg)//LINE):
                generation[line]+=1
        else:
            for line in lines_read(kind,base,arg):
                tag, version = tags.get(line%LINES,(-1,0))
                if tag==line and version!=generation[line]:
                    return dict(stale_address=line*LINE, reader=kind, work=arg)
                tags[line%LINES]=(line,generation[line])
    return None


def check():
    assert {line%LINES for line in lines_read("read",0,0)}==set(range(LINES))
    assert all(simulate(seed) is None for seed in ("v0","mixed","first"))
    # Q0's mask is conservative in the isolated train: V0 touches all indices
    # before Q0, but V0's own first-read mask is necessary under clean stale tags.
    without_v=simulate("mixed",v_pre=False)
    assert without_v and without_v["reader"]=="read"
    assert simulate("first",q_pre=False) is None
    return dict(clean_seed_cases=3,first_window_indices=LINES,
                v0_no_invalidate_negative=without_v,q0_mask_conservative=True)


if __name__=="__main__":
    print(json.dumps(check(),indent=2))
