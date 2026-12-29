"""Same-image-size dual issue for TBDL Q4S. No changes to the reader build.

microcode() emits RSP assembly via the pinned Q4S donor. Only the
104-word affine_group loop is permuted, including its original branch.
"""
import re

import run_q4_strip as qs

START = 0x180
END = 0x320
CONTROL = "929282fec91d0be9bde4177e20d97d8c99c9eafdd797a388fc16afbc24151860"


def permutation():
    # Offsets in words from affine_group. Keep *all* VU ops in order.
    # Hide the packed/activation loads and address bumps under independent
    # vector work. The first 4 loads get 3 intervening cycles before use.
    order = [0, 1, 10, 11, 12, 6, 13, 7, 14, 18, 15, 19, 16, 20, 17, 21,
             8, 22, 9, 23, 2, 24, 3, 25, 4, 26, 5, 27]
    # Last first-half read of packed lane i is at 26+2*i. Only then
    # refill that same vector with the next half's LPV. No masks while
    # the accumulator is live. Reload a16/a17 alongside the two VSARs.
    for i in range(7):
        order += [46+i, 28+2*i, 29+2*i]
    order += [44, 42, 45, 43, 53]
    order += list(range(54, 104))
    assert sorted(order) == list(range(104))
    return order


def loop():
    """Expand just the donor's two macros, retaining operands and offsets."""
    src = re.sub(r"/\*.*?\*/", "", qs.microcode(), flags=re.S)
    def expand(text):
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            op = line.split()[0]
            if op not in ("half", "pair_products"):
                yield line
                continue
            match = re.search(r"\.macro "+op+r" (.*?)\n(.*?)\.endm", src, re.S)
            body = match[2]
            for key, value in zip(match[1].split(","), line.split(None, 1)[1].split(","), strict=True):
                body = body.replace("\\"+key.strip(), value.strip())
            yield from expand(body)
    return list(expand(src.split("affine_group:\n")[1].split("    nop\n    sqv")[0]))


def microcode():
    src = qs.microcode()
    start = src.index("affine_group:\n") + len("affine_group:\n")
    ops = loop()
    if len(ops) != (END-START)//4:
        raise ValueError("changed Q4S loop")
    return src[:start] + "".join("    "+ops[i]+"\n" for i in permutation()) + src[src.index("    nop\n    sqv",start):]


def analyze(order=None):
    from codesign.rsp_superopt.search import model
    ops = model.parse_listing("\n".join(loop()))
    order = permutation() if order is None else order
    if sorted(order)!=list(range(len(ops))) or order[-2:]!=[102,103]:
        raise ValueError("not the original loop with branch and delay slot")
    # No stores or control changes in the moving region. No speculative
    # loads. Whole-register WAR edges are protected, even for lane uses.
    edges = 0
    for i,x in enumerate(ops):
        if x.store or x.branch != (i==102):
            raise ValueError("unexpected control or store")
        for j in range(i+1,len(ops)):
            y=ops[j]
            if (x.writes & (y.reads|y.writes) or x.reads & y.writes
                    or x.unit==y.unit=="VU"):
                edges += 1
                if order.index(i)>=order.index(j):
                    raise ValueError(f"dependency {i} -> {j}")
    info = dict(edges=edges, order=order)
    for name,seq in (("control",ops),("paired",[ops[i] for i in order])):
        info[name]={}
        for conservative in [False,True]:
            sim=model.simulate(seq,8,conservative)
            pairs=sim.pop("pairs")
            sim.pop("issue_cycles")
            for a,b in pairs:
                if seq[a%104].reads & seq[b%104].writes:
                    raise ValueError("ambiguous simultaneous reuse")
            info[name]["conservative" if conservative else "in_order"]=sim
    return info
