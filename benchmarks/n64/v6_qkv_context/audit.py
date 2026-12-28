"""Audit the linked N64 binary and compare fixed dispatch to the original V6QL."""
import subprocess
import sys

from emit import MAC_PIN,NAME,layer,module,once


def linked():
    donor=module("audit",layer)
    saved=sys.modules["emit"]
    try:
        sys.modules["emit"]=layer
        audit=donor.audit_script()
    finally:
        sys.modules["emit"]=saved
    audit=once(audit,'NAME = "v6_qkv_layer"',f'NAME = "{NAME}"')
    audit=once(audit,'"paired_av.constprop.0","paired_qk.constprop.0","reader_t.constprop.0","softmax.constprop.0",',
               '"paired_av","paired_qk","reader_t.constprop.0","softmax","reader_live","append_live",\n'
               '         "paired_qk34.constprop.0","paired_av34.constprop.0","softmax34",')
    # Verify the exact fixed trip count survives compilation in the presence
    # of the variable reader. Show target changes separately from operations.
    return once(audit,'    audit_timing("main")',r'''    audit_timing("main")
    other=Path("../v6-qkv-layer-20261228/obj")
    assert carrier==(other/"carrier.bin").read_bytes()
    end=int(re.search(r"^([0-9a-f]+) B __bss_end$",nm,re.M)[1],16)
    print(f"carrier_equal_to_v6ql=1 bss_end={end:#x}")
    assert end < 0x800b93e0
    def instructions(binary,label):
        text=subprocess.check_output([SDK/"mips64-elf-objdump","-dz","--disassemble="+label,binary],
                                     text=True)
        result=[]
        for line in text.splitlines():
            match=re.match(r"\s*[0-9a-f]+:\s+([0-9a-f]{8})\s+(\S+)",line)
            if match:
                result.append((match[1],match[2]))
        assert result,label
        return result
    for target,source in [("paired_qk34.constprop.0","paired_qk.constprop.0"),
                          ("paired_av34.constprop.0","paired_av.constprop.0"),
                          ("softmax34","softmax.constprop.0"),
                          ("reader_t.constprop.0","reader_t.constprop.0")]:
        original=instructions(other/"v6_qkv_layer.elf",source)
        fresh=instructions(elf,target)
        diff=sum(x!=y for x,y in zip(original,fresh))+abs(len(original)-len(fresh))
        different_ops=sum(x[1]!=y[1] for x,y in zip(original,fresh))+abs(len(original)-len(fresh))
        print(f"{target} fixed_words={len(fresh)} v6ql_words={len(original)} "
              f"word_changes={diff} op_changes={different_ops}")
        for i,(a,b) in enumerate(zip(original,fresh)):
            if a!=b:
                print(f"  word[{i}] {a} -> {b}")
                if a[1]=="jal" and target.startswith("reader_t."):
                    continue
                assert target.startswith("paired_qk34.") and i==1 and a[1]=="lwc1"
                assert a[0][:4]==b[0][:4]=="c78d"
                for binary,instr in [(other/"v6_qkv_layer.elf",a),(elf,b)]:
                    names=subprocess.check_output([SDK/"mips64-elf-nm","-n",binary],text=True)
                    gp=int(re.search(r"^([0-9a-f]+) D _gp$",names,re.M)[1],16)
                    addr=gp+int.from_bytes(bytes.fromhex(instr[0][4:]),"big",signed=True)
                    value=subprocess.check_output([SDK/"mips64-elf-objdump","-s",
                        f"--start-address={addr:#x}",f"--stop-address={addr+4:#x}",binary],text=True)
                    assert f"{addr:x} 3e000000" in value
                    print(f"  qk_mul_1_over_8={addr:#x} word=3e000000")
        assert not different_ops,target''')


if __name__=="__main__":
    subprocess.run(["fleet-ssh","-C",f"/Volumes/NVM/T64-build/{MAC_PIN}","mac.local","python3 -B -"],
                   input=linked(),text=True,check=True)
