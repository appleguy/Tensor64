"""Read-only linked audit against the ordered context control."""
import subprocess
from emit import MAC_PIN,NAME,ctx,donor,once


def linked():
    audit=donor("audit").linked()
    audit=once(audit,'NAME = "'+ctx.NAME+'"','NAME = "'+NAME+'"')
    at=audit.index('if __name__=="__main__"')
    return audit[:at]+r'''
    ref=Path("../v6-qkv-context-20261228/obj")
    assert carrier==(ref/"carrier.bin").read_bytes()
    assert Path("obj/q4.bin").read_bytes()==(ref/"q4.bin").read_bytes()
    print("v6qx_carrier=identical v6qx_q4=identical")
    sealed=("paired_qk","paired_av","reader_live","append_live","softmax","reduce4")
    prior_nm=subprocess.check_output([SDK/"mips64-elf-nm","-n",ref/"v6_qkv_context.elf"],text=True)
    current_nm=subprocess.check_output([SDK/"mips64-elf-nm","-n",elf],text=True)
    def pc(symbols,part):
        return int(re.search("^([0-9a-f]+) [tT] "+re.escape(part)+"$",symbols,re.M)[1],16)
    for part in (*sealed,"expf","__ieee754_expf","sweep","run_case","grouped_train",
                 "prepare_from.constprop.0.isra.0","run_o","output_progress"):
        a=instructions(ref/"v6_qkv_context.elf",part)
        b=instructions(elf,part)
        changed=sum(x!=y for x,y in zip(a,b))+abs(len(a)-len(b))
        ops=sum(x[1]!=y[1] for x,y in zip(a,b))+abs(len(a)-len(b))
        qa,da=pc(prior_nm,part),pc(current_nm,part)
        if part in sealed:
            assert a==b and qa==da,part
        print(f"{part} v6qx={len(a)} v6qd={len(b)} words_changed={changed} opcodes_changed={ops}"
              f" qx_at={qa:#x} qd_at={da:#x}")
'''+audit[at:]


if __name__=="__main__":
    subprocess.run(["fleet-ssh","-C",f"/Volumes/NVM/T64-build/{MAC_PIN}","mac.local","python3 -B -"],
                   input=linked(),text=True,check=True)
