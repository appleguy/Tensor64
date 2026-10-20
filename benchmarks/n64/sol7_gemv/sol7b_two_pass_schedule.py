#!/usr/bin/env python3
"""SOL7-B independent analytic issue schedule. NOT assembled or measured.
Emits one cycle per row for one eight-row x 64-column tile.
The VU epilogue is explicitly RESERVED/UNPROVEN, not real instructions.
Source anchors: SGI/Nintendo RSP Guide rev1.0 pp39,43,48,188,194,270,281.
"""
import csv
import sys

rows = {}
def put(cycle, phase, su="", vu="", assumption=""):
    if cycle in rows:
        old = rows[cycle]
        assert old["phase"] == phase or not (su and old["SU"] or vu and old["VU"]), (cycle, old, phase)
        old["SU"] = su or old["SU"]
        old["VU"] = vu or old["VU"]
        old["assumption"] = assumption or old["assumption"]
        return
    rows[cycle] = {"cycle": cycle, "phase": phase, "SU": su,
                   "VU": vu, "assumption": assumption}

def half(start, label, mask, activate):
    # Four-vector lead for group 0 (four 8-row packed bytes = eight weights/byte).
    for j in range(4):
        put(start+j, label+"_preload", su=f"LPV raw{j}, pair={j}",
            assumption="SU LPV, 3-load-delay slots")
    for k in range(8):
        b=start+4+8*k
        for j in range(4):
            reg=(k&1)*4+j
            put(b+j,label+"_and",vu=f"VAND v{8+j}, v{reg}, {mask}; pair={4*k+j}",
                assumption="at least 4 issue cycles since LPV")
            if k<7:
                nextreg=((k+1)&1)*4+j
                put(b+j,label+"_and",su=f"LPV v{nextreg}, pair={4*(k+1)+j}",
                    assumption="SU/VU dual issue candidate; raw banks alternate")
        for j in range(4):
            op="VMUDN" if k==0 and j==0 else "VMADN"
            put(b+4+j,label+"_mac",vu=f"{op} v28,v{8+j},{activate}[{4*k+j}]",
                assumption="four cycles after VAND; scalar signed int16")
    assert (start+4+8*7+4+3)==start+67

half(0,"high","0xF000","act_even")
for j,sel in enumerate(("LO","MD","HI")):
    put(71+j,"high_extract",vu=f"VSAR high_acc_{sel},ACC_{sel}",
        assumption="first VSAR four cycles after last MAC; preserve all 48 bits")
half(74,"low","0x0F00","act_odd")
for j,sel in enumerate(("LO","MD","HI")):
    put(145+j,"low_extract",vu=f"VSAR low_acc_{sel},ACC_{sel}",
        assumption="first VSAR four cycles after last MAC")
for c in range(148,168):
    put(c,"reconstruct_RESV",vu=f"RESERVED reconstruct budget {c-148+1}/20",
        assumption="NOT IMPLEMENTED: synthesize signed exact hi/4096 + lo/256 - 8*sums")
for c in range(168,184):
    put(c,"scale_RESV",vu=f"RESERVED scale budget {c-168+1}/16",
        assumption="NOT IMPLEMENTED: exact floor(D*S/512) per tile; int64 equivalent")
for c in range(184,188):
    put(c,"store_RESV",vu=f"RESERVED output budget {c-184+1}/4",
        assumption="NOT IMPLEMENTED: output add/carry and SQV")

# c68..70 and c142..144 are explicit three-cycle vector result gaps;
# loads/control could run on SU, but counted as issue-wall until proved.
for c in range(188):
    if c not in rows:
        put(c,"VU_latency_gap",assumption="VU result latency gap; SU may do control")
    assert rows[c]["cycle"]==c

fields=["cycle","phase","SU","VU","assumption"]
writer=csv.DictWriter(sys.stdout,fieldnames=fields,lineterminator="\n")
writer.writeheader()
writer.writerows(rows[c] for c in sorted(rows))
if sys.stderr.isatty():
    print("ANALYTIC: ideal tile schedule 188 cycles with 40 UNPROVEN epilogue slots, "
          "excludes DMA/command/control residual; no guest code timed",file=sys.stderr)
