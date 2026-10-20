#!/usr/bin/env python3
"""SOL7 preregistered ISSUE HYPOTHESIS. This is not a hardware trace.

One 8-row x 64-column tile, 4 x 16-col blocks.
SU vector loads may issue alongside VU multiply.
Conservative spacing for LPV/LUV loads (3 delay slots; ready at issue+4),
VMUDL extracted nibble read and VSAR/VADD dependencies.
Direct consecutive VMAD* use of ACC assumes the documented accumulator forwarding.
Not a proof of optimality; guest assembly and hazard ROM must test it.
"""
import csv
from pathlib import Path
rows=[]
for block in range(4):
    origin=block*44
    for i in range(44):
        su="";vu="";note=""
        if i<8: su=f"luv byte[{i}], (weight+{i*8})"
        if 8<=i<=10:su=["lqv even_acts","lqv correction_hi","lqv correction_lo"][i-8]
        if 4<=i<=11:
            j=i-4
            vu=f"vmudl hi[{j}], byte[{j}], #32"
            note="byte load age 4; extracted nibble ready 4 later"
        if 12<=i<=35:
            pair=(i-12)//3;phase=(i-12)%3
            if phase==0:vu=("vmudn" if pair==0 else "vmadn")+f" ACC,byte[{pair}],a_even.e{pair}"
            elif phase==1:vu=f"vmadh ACC,hi[{pair}],t_hi.e{pair}"
            else:vu=f"vmadn ACC,hi[{pair}],t_lo.e{pair}"
            note="three signed/unsigned products per 2 input columns"
        if i==36:vu="vsar part_lo,ACC_LO"
        if i==37:vu="vsar part_hi,ACC_MD"
        if 38<=i<=40:su=["advance packed pointer","advance activation triple","prepare next block"][i-38]
        if i==41:vu="vaddc running_lo,running_lo,part_lo"
        if i==42:vu="vadd running_hi,running_hi,part_hi"
        if i==43:su="loop/branch block"
        if not (su or vu):note="conservative bubble"
        rows.append((origin+i,su,vu,note))
tail={
 0:("","vsubc d_lo,running_lo,zero_correction_lo","remove -8*sum, scaled x128"),
 1:("","vsub d_hi,running_hi,zero_correction_hi","carry propagation"),
 5:("","vmudl Q,d_lo,S","unsigned low product >>16"),
 6:("","vmadm Q,d_hi,S","signed high product + low floor"),
 10:("","vsar q_lo,ACC_LO","Q6 low"),
 11:("","vsar q_hi,ACC_MD","Q6 high"),
 15:("","vaddc out_lo,out_lo,q_lo","modular low output sum"),
 16:("","vadd carry,vzero,vzero","materialize low-word carry from VCO"),
 17:("","vaddc out_hi,out_hi,q_hi","modular high-word addition"),
 18:("","vaddc out_hi,out_hi,carry","add the carry without saturation"),
 22:("sqv out_lo","", "output DMEM store"),
 23:("sqv out_hi","", "output DMEM store"),
}
for i in range(24):
    su,vu,note=tail.get(i,("","","conservative latency reservation"))
    rows.append((176+i,su,vu,note))
assert len(rows)==200
with open(Path(__file__).with_name('sol7_issue_schedule.csv'),'w',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['cycle','SU_issue','VU_issue','assumption_or_hazard']);w.writerows(rows)
print('ANALYTIC schedule=200 issue cycles per 8x64 tile before non-overlapped DMA/control')
for label,residual in [('512x512',37),('1024x512',35),('512x1024',41),('8192x128',32)]:
    cycles=200+residual
    print(f'ANALYTIC {label}: {cycles} RSP-equivalent cycles/tile, {62.5*512/cycles:.1f} MMAC/s')
