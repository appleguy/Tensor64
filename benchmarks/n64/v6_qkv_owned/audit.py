"""Emit a Mac-side linked boundary and scheduled-dot audit."""
from emit import HERE, NAME, TRAIN_PIN, once, pinned


def linked():
    src = pinned("audit.py",HERE.parent / "v6_qkv_train",TRAIN_PIN)
    src = once(src,'NAME = "v6_qkv_train"',f'NAME = "{NAME}"')
    start=src.index('    hot=(')
    stop=src.index('    colors=',start)
    src=src[:start]+'''    hot=("sweep","reduce4","reduce_exact","reduce.isra.0","run_qk","open_piece","close_piece",
         "grouped_train","run_case","project_scheduled","project_groups_scheduled","weight_invalidate")
'''+src[stop:]
    start=src.index('    raw,size=symbol("raw_bands")')
    stop=src.index('if __name__',start)
    return src[:start]+'''    assert not re.search(r"\\b(raw_bands|qk_out|vmap|value_out)$",nm,re.M)
    assert carrier==Path("../v6-qkv-train-20261228/obj/carrier.bin").read_bytes()
    print("carrier_bytes_identical_to_v6qt=1 no_diagnostic_raw_array=1")
    def label(name):
        hit=re.search(rf"^([0-9a-f]+) [a-zA-Z] {name}$",nm,re.M)
        return int(hit[1],16)
    lo,hi=(label("v6qts_dot_"+key) for key in ("begin","end"))
    body=[dis[pc] for pc in range(lo,hi,4)]
    mul=[i for i,(_,op,_) in enumerate(body) if op=="mul.s"]
    chain=[i for i,(_,op,_) in enumerate(body) if op=="add.s"]
    assert len(body)==421 and len(mul)==len(chain)==64
    assert min(b-a for a,b in zip(mul,mul[1:]))>=3
    assert not any("(sp)" in args for _,_,args in body)
    products={}
    dep=[]
    chains={}
    for i,(_,op,args) in enumerate(body):
        regs=args.split(",")
        if op=="mul.s":
            assert regs[0]==regs[2]
            products[regs[0]]=i
        if op=="add.s":
            assert regs[0]==regs[1]
            dep.append(i-products[regs[2]])
            chains[regs[0]]=chains.get(regs[0],0)+1
    assert min(dep)>=5 and sorted(chains.values())==[8]*8
    for tag,addr in (("x",0x805efd00),("qk",0x805f0a00),("v",0x805f2200),("raw",0x805f2d60)):
        lo16=addr&0xffff
        assert any(f"{lo16:x}" in args or str(lo16-65536 if lo16>=32768 else lo16) in args
                   for _,_,args in dis.values()),tag
        print(f"{tag}_base={addr:#x} start_dindex={addr%8192:#x}")
    print(f"dot_words={len(body)} minimum_multiply_spacing={min(b-a for a,b in zip(mul,mul[1:]))} "
          f"minimum_multiply_to_add={min(dep)}")


'''+src[stop:]


if __name__=="__main__":
    print(linked(),end="")
