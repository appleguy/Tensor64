"""Generate an RSP scalar/vector interleaved schedule from V20 exact kernel."""
from pathlib import Path
import re
src=Path("rsp_fine_vec2.S").read_text()
start=src.index("    addiu t9,t2,-146\n")
end=src.index("    # Metadata: hi byte seed",start)
old=src[start:end]
offsets=[-146,-144,-142,-2,2,142,144,146]
assert len(re.findall(r"    veq \$v05,\$v04,\$v02",old))==8
assert [int(n) for n in re.findall(r"addiu t9,t2,(-?\d+)",old)]==offsets
lines=["    # Software-pipelined SU/VU: load next neighbor while the VU",
       "    # compares/merges/accumulates the previous neighbor.",
       f"    addiu t9,t2,{offsets[0]}",
       "    lqv $v04,0,0,t9",
       "    lrv $v04,0,16,t9"]
for off in offsets[1:]:
    lines+=["    veq $v05,$v04,$v02",
            f"    addiu t9,t2,{off}",
            "    vmrg $v06,$v20,$v00",
            "    lqv $v04,0,0,t9",
            "    vadd $v03,$v03,$v06",
            "    lrv $v04,0,16,t9"]
lines+=["    veq $v05,$v04,$v02",
        "    addiu t2,t2,16", "    vmrg $v06,$v20,$v00",
        "    addiu s2,s2,-1","    vadd $v03,$v03,$v06"]
src=src[:start]+"\n".join(lines)+"\n"+src[end:]
# Center pointer increment already hoisted once per group.
needle="    addiu t2,t2,16\n    addiu t3,t3,16\n"
assert needle in src
src=src.replace(needle,"    addiu t3,t3,16\n")
Path("rsp_fine_vec2_dual.S").write_text(src)
print("Dual-issue schedule generated; original overlay preserved")
