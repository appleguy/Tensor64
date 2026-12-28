"""Emit a Mac-side audit of both matched value kernels in the full image."""
from pathlib import Path

from emit import NAME, TRAIN, TRAIN_PIN, once, pinned


def linked():
    src = pinned(TRAIN, TRAIN_PIN, "audit.py")
    src = once(src, 'NAME = "v6_qkv_train"', f'NAME = "{NAME}"')
    src = once(src, '"open_piece","close_piece","run_qk","control","grouped_train")',
               '"open_piece","close_piece","run_qk","control","grouped_train","run_case",\n'
               '         "project_scheduled","project_stripe_scheduled","project_groups_scheduled",'
               '"store_v.constprop.0","reduce.isra.0")')
    needle = '    audit_timing("main")'
    extension = """
    from collections import Counter

    def label(name):
        hit = re.search(rf"^([0-9a-f]+) [a-zA-Z] {name}$", nm, re.MULTILINE)
        return int(hit[1], 16)

    func = "project_scheduled"
    lo, hi = (label(f"v6qts_dot_{key}") for key in ("begin", "end"))
    body = [dis[pc] for pc in range(lo, hi, 4)]
    counts = Counter(op for _,op,_ in body)
    assert counts == dict(lbu=64, lwc1=96, sll=64, addu=64,
                          **{"mul.s":64, "add.s":64}, nop=5)
    assert not any("(sp)" in args for _,_,args in body)
    byte_offsets = [int(args.split(",")[1].split("(")[0])
                    for _,op,args in body if op=="lbu"]
    assert byte_offsets == [off for k in range(32) for off in (2+k,36+k)]
    fp_offsets = [int(args.split(",")[1].split("(")[0])
                  for _,op,args in body if op=="lwc1"]
    assert fp_offsets == [off for k in range(32) for off in (4*k,0,0)]
    mul = []
    product = {}
    chains = Counter()
    waits = []
    for i, (_,op,args) in enumerate(body):
        fields = args.split(",")
        if op=="mul.s":
            assert fields[0]==fields[2]
            mul.append(i)
            product[fields[0]]=i
        if op=="add.s":
            assert fields[0]==fields[1]
            waits.append(i-product[fields[2]])
            chains[fields[0]]+=1
    gap = min(b-a for a,b in zip(mul,mul[1:]))
    assert gap>=3 and min(waits)>=5 and sorted(chains.values())==[8]*8
    at,size = symbol(func)
    assert at <= lo < hi <= at+size
    multiply = [pc for pc in range(at,at+size,4) if dis[pc][1]=="mul.s"]
    whole_gap = min((b-a)//4 for a,b in zip(multiply,multiply[1:]))
    assert whole_gap>=2
    print(f"{func} dot=[{lo:#x},{hi:#x}) words={len(body)} min_mul_gap={gap} "
          f"mul_to_add={min(waits)} whole_static_mul_gap={whole_gap} dot_stack_accesses=0")
    assert carrier == Path("../v6-qkv-train-20261228/obj/carrier.bin").read_bytes()
    print("carrier_bytes_identical_to_v6qt=1")
"""
    return once(src, needle, needle + "\n" + extension)


if __name__ == "__main__":
    print(linked(), end="")
