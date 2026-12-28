"""Check Q6 signed-scale cases including simultaneous PI and matched controls."""
from collections import deque

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import fields, uint
from v6_bank_pi_log import Q4 as BOTH_BANKS
from v6_consumer_pi_log import check_pi


END = "V6X,END,mode=image_c,cases=48,errors=0,restored=1"
FALLBACK = END.replace("image_c","fallback")
DUAL = ["d"+a for a in "iaaiaiia"]
ORDERS = (("dn6","signed",BOTH_BANKS), ("head6","signed",BOTH_BANKS),
          ("head6","fixedpos",DUAL), ("head6","legacypos",DUAL))
POINTS = "start work_start prime_end tail_start sp_end work_end end".split()


def read(rows, tag, keys):
    row = rows.popleft().split(",") if rows else []
    data = fields(row[2:])
    if row[:2] != ["V6X",tag] or set(data) != set(keys.split()):
        raise ValueError(f"missing or malformed V6X {tag}")
    return {k:v if k in ("mode","build","shape","scale","bank","arm") else uint(v,32)
            for k,v in data.items()}


def sample(rows, i, shape, scale, bank, arm, warm, tiles, size):
    c = read(rows,"CASE","id shape scale bank arm warm tiles bytes setup issue work tail total")
    expected = dict(id=i,shape=shape,scale=scale,bank=bank,arm=arm,warm=warm,tiles=tiles,
                    bytes=size if arm=="a" else 0)
    if not expected.items() <= c.items() or not 0 < c["setup"] < 2**31:
        raise ValueError(f"wrong V6X identity, setup or geometry at {i}")
    s = read(rows,"STAMP","id "+" ".join(POINTS))
    t = [(s[k]-s["start"]) % 2**32 for k in POINTS]
    if s["id"] != i or t[-1] >= 2**31 or any(a>=b for a,b in zip(t,t[1:])):
        raise ValueError(f"bad V6X Count ordering at {i}")
    _,start,prime,tail,sp,done,end = t
    if (c["issue"],c["work"],c["tail"],c["total"]) != (start,done-start,end-done,end):
        raise ValueError(f"V6X raw endpoints disagree at {i}")
    c.update(stamp=s, prime=prime-start, body=tail-prime, drain=sp-tail, epilogue=done-sp)
    pi = read(rows,"PI","id wr_len len len_end first last final busy busy_lo idle_hi")
    check_pi(c,pi,end,len_end="len_end")
    if pi["wr_len"] != max(0,c["bytes"]-1) or (not pi["last"]&3 and pi["last"] != pi["final"]):
        raise ValueError(f"wrong V6X LEN or terminal status at {i}")
    q = read(rows,"CHECK","id raw logits raw_bad logit_bad guard_bad dmem_bad input_bad pi_bad ok")
    if q != dict(id=i,raw=tiles*8,logits=64 if shape=="dn6" else 104,raw_bad=0,logit_bad=0,
                 guard_bad=0,dmem_bad=0,input_bad=0,pi_bad=0,ok=1):
        raise ValueError(f"V6X oracle, input, transfer or guards failed at {i}")
    return dict(c,check=q,pi=pi)


def verify(lines):
    rows = deque(lines)
    image,mode,supported = image_profile(rows,"V6X")
    boot = read(rows,"BOOT","build memory schema cases")
    if boot != dict(build="v6signedpi27",memory=8388608,schema=1,cases=48):
        raise ValueError("wrong V6X build or plan")
    preparation,profiles,cases = {},[],[]
    for shape,scale,order in ORDERS:
        tiles = 16 if shape=="dn6" else 39
        size = tiles*1680
        p = read(rows,"PREP","shape scale bytes repack act setup")
        if ((p["shape"],p["scale"],p["bytes"]) != (shape,scale,size)
                or not all(0 < p[k] < 2**31 for k in ("repack","act","setup"))):
            raise ValueError("wrong V6X preparation")
        preparation[shape+"/"+scale] = p
        for j,(bank,arm) in enumerate(order):
            i = len(cases)
            profile = read(rows,"PROFILE","id mode boot data restored fast_on fast_end fast_off window ok")
            check_profile(dict(profile,**{"pass":i}),image,i)
            c = sample(rows,i,shape,scale,bank,arm,int(j>0),tiles,size)
            if profile["id"] != i or not c["total"] < profile["window"] < 2**31:
                raise ValueError(f"wrong V6X profile or window at {i}")
            profiles.append(profile)
            cases.append(c)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra V6X results")
    return dict(boot=boot,mode=mode,image=image,preparation=preparation,profiles=profiles,cases=cases,
                terminal=terminal,timing_usable=supported,units="Count")


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.38
