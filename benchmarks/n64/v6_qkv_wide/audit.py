"""Verify the pinned image, matched cache indices and both machine dot paths."""
import subprocess
import sys

from emit import HERE, MAC_PIN, donor, donor_source, for_wide, module, once


def script():
    old = sys.modules["emit"]
    try:
        sys.modules["emit"] = donor
        audit = module("concurrent_audit", HERE / "audit.py", donor_source("audit.py"))
        code = for_wide(audit.script())
    finally:
        sys.modules["emit"] = old
    code = once(code, '    assert ucode in elf.read_bytes()', '''    fixture=Path("../v6-qkv-concurrent-20261228/obj")
    assert ucode==(fixture/"q4.bin").read_bytes()
    assert carrier==(fixture/"carrier.bin").read_bytes()
    assert ucode in elf.read_bytes()''')
    code = once(code, '"sweep","reduce4","reduce.isra.0","run_qk","open_piece","close_piece",',
                '"reduce4","reduce.isra.0","open_piece","close_piece",')
    code = once(code, '"grouped_train","run_case","project_scheduled","project_groups_scheduled",',
                '"run_case","project_scheduled","project_wide",')
    code = once(code, '    assert not collisions, collisions', '''    assert set(collisions)=={("project_scheduled","project_wide")},collisions
    c,_=symbol("project_scheduled")
    w,_=symbol("project_wide")
    assert w-c==0x4000 and c%32==0
    print(f"V matched I-cache color={c%0x4000:#x} shared_lines={collisions[('project_scheduled','project_wide')]}")''')
    code = once(code, "aliases=0", "unintended_aliases=0")
    code = once(code, '    mul=[i for i,(_,op,_) in enumerate(body) if op=="mul.s"]', '''
    control=fixture/"v6_qkv_concurrent.elf"
    control_nm=subprocess.check_output([SDK/"mips64-elf-nm","-n",control],text=True)
    cbegin=int(re.search(r"^([0-9a-f]+) [a-zA-Z] v6qts_dot_begin$",control_nm,re.M)[1],16)
    cend=int(re.search(r"^([0-9a-f]+) [a-zA-Z] v6qts_dot_end$",control_nm,re.M)[1],16)
    cdis=subprocess.check_output([SDK/"mips64-elf-objdump","-dz",
                                  f"--start-address={cbegin}",f"--stop-address={cend}",control],text=True)
    cwords=[int(word,16) for word in re.findall(r"^\\s*[0-9a-f]+:\\s+([0-9a-f]{8})\\s",cdis,re.M)]
    assert len(cwords)==len(body)==421
    mapping={}
    for original,(current,op,_) in zip(cwords,body):
        positions={"lbu":(21,16),"lwc1":(21,),"sll":(16,11),"addu":(21,16,11)}.get(op,())
        register_mask=sum(31<<shift for shift in positions)
        assert original&~register_mask==current&~register_mask
        for shift in positions:
            before=(original>>shift)&31
            after=(current>>shift)&31
            assert mapping.setdefault(before,after)==after
    assert len(set(mapping.values()))==len(mapping)
    print(f"incumbent_dot={lo:#x}..{hi:#x} donor_dot={cbegin:#x}..{cend:#x} matched_words={len(cwords)} gpr_map={mapping}")
    mul=[i for i,(_,op,_) in enumerate(body) if op=="mul.s"]''')
    return once(code, '    for tag,addr in (', '''    wide_lo,wide_hi=(label("v6qw_dot_"+key) for key in ("begin","end"))
    wide=[dis[pc] for pc in range(wide_lo,wide_hi,4)]
    from collections import Counter
    ops=Counter(op for _,op,_ in wide)
    assert len(wide)==800 and ops==dict(lbu=128,sll=128,addu=128,lwc1=160,**{"mul.s":128,"add.s":128})
    assert not any("(sp)" in args for _,_,args in wide)
    multiply=[]
    produces={}
    wide_dep=[]
    recurrence=Counter()
    for i,(_,op,args) in enumerate(wide):
        regs=args.split(",")
        if op=="mul.s":
            assert regs[0]==regs[2]
            multiply.append(i)
            produces[regs[0]]=i
        if op=="add.s":
            assert regs[0]==regs[1]
            recurrence[regs[0]]+=1
            wide_dep.append(i-produces[regs[2]])
    spacing=min(b-a for a,b in zip(multiply,multiply[1:]))
    assert spacing>=3 and min(wide_dep)>=2 and sorted(recurrence.values())==[8]*16, (spacing,min(wide_dep),recurrence)
    print(f"wide_dot={wide_lo:#x}..{wide_hi:#x} words=800 multiply_spacing={spacing} multiply_to_add={min(wide_dep)} spill_slots=0")
    for tag,addr in (''')


if __name__ == "__main__":
    subprocess.run(["fleet-ssh","-C",f"/Volumes/NVM/T64-build/{MAC_PIN}","mac.local","python3 -B -"],
                   input=script(),text=True,check=True)
