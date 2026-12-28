"""Audit the candidate's linked CPU code and unchanged RSP image on Mac."""
import subprocess
import sys

from emit import MAC_PIN, NAME, donor, once, pinned


def script():
    source=once(pinned("audit.py"),
                "from emit import MAC_PIN, NAME, layer, once, pinned_layer",
                "from concurrent_emit import MAC_PIN, NAME, layer, once, pinned_layer")
    sys.modules["concurrent_emit"]=donor
    scope={"__name__":"concurrent_audit"}
    exec(source,scope)
    code=once(scope["script"](),'NAME = "v6_qkv_concurrent"',f'NAME = "{NAME}"')
    return once(code,'\nif __name__=="__main__":',r'''
    assert ucode==Path("../v6-qkv-concurrent-20261228/obj/q4.bin").read_bytes()
    assert carrier==Path("../v6-qkv-concurrent-20261228/obj/carrier.bin").read_bytes()
    fast=re.search(r"^\w+ \w+ [tT] (reduce_normal_strip(?:\.[\w.]+)?)$",nm,re.M)[1]
    active=audit_timing(fast)
    addr,size=symbol(fast)
    body=[dis[pc] for pc in range(addr,addr+size,4)]
    collisions={name:len(indices&active) for name,indices in colors.items() if indices&active}
    assert set(collisions)=={"sweep"},collisions
    caches=[args for _,op,args in body if op=="cache"]
    assert caches and all(args.startswith("0x11,") for args in caches),caches
    assert not any(op in ("div","divu","jal","jalr") for _,op,_ in body)
    stack_fp=sum(op in ("lwc1","swc1","ldc1","sdc1") and "(sp)" in args for _,op,args in body)
    print(f"imem_equal=1 carrier_equal=1 strip_instructions={len(body)} "
          f"static_hit_inv={len(caches)} stack_fp_sites={stack_fp} "
          f"strip_hot_aliases={collisions} calls=0 divides=0")


if __name__=="__main__":''')


if __name__=="__main__":
    subprocess.run(["fleet-ssh","-C",f"/Volumes/NVM/T64-build/{MAC_PIN}","mac.local","python3 -B -"],
                   input=script(),text=True,check=True)
