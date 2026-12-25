import sys
sys.path.insert(0, "/Volumes/sNVM/workspaces/Tensor64/repo/codesign/event_sim")
import rsp_pipe

# Candidate meta 2-group body, written as program order pairs (SU then VU)
seq = []
def add(*ops):
    seq.extend(ops)

# constants are assumed initialized outside the loop.
# SU/VU interleaving: one SU per VU slot where useful.
add("luv $v15,0,0,t2", "vxor $v16,$v11,$v04.e0")          # c0: eA load | xA
add("luv $v22,0,8,t2", "vxor $v23,$v12,$v04.e0")          # c1: eB load | xB
add("lbu a0,0(t4)",      "vadd $v11,$v11,$v08.e0")        # c2: limit    | hA += step2
add("addiu t2,t2,16",    "vadd $v12,$v12,$v08.e0")        # c3: eptr     | hB += step2
add("addiu t4,t4,1",     "vmudm $v15,$v15,$v01")          # c4: limptr   | eA = byte
add("mtc2 a0,$v13.e0",   "vmudm $v22,$v22,$v01")          # c5: lim0     | eB = byte
add("addiu s2,s2,-1",    "vand $v17,$v16,$v05.e0")        # c6: cnt      | gA
add("vand $v18,$v16,$v06.e0")                             # c7: sA
add("vand $v24,$v23,$v05.e0")                             # c8: gB
add("vand $v25,$v23,$v06.e0")                             # c9: sB
add("vlt $v17,$v17,$v03.e0")                              # c10
add("vmrg $v19,$v01,$v00")                                # c11 gateA
add("vlt $v24,$v24,$v03.e0")                              # c12
add("vmrg $v26,$v01,$v00")                                # c13 gateB
add("vlt $v18,$v18,$v13.e0")                              # c14
add("vmrg $v20,$v02,$v00")                                # c15 seedA
add("vlt $v25,$v25,$v13.e0")                              # c16
add("vmrg $v27,$v02,$v00")                                # c17 seedB
add("vor $v21,$v15,$v19")                                 # c18 mA=eA|gateA
add("vor $v28,$v22,$v26")                                 # c19 mB=eB|gateB
add("vor $v21,$v21,$v20")                                 # c20 mA|=seedA
add("vor $v28,$v28,$v27")                                 # c21 mB|=seedB
add("sqv $v21,0,0,t3")                                    # store A
add("sqv $v28,0,16,t3")                                   # store B
add("bnez s2,LF2_M_Macro")
add("addiu t3,t3,32")

ins = rsp_pipe.parse_listing("\n".join(seq))
res = rsp_pipe.simulate(ins, repeat=4, branch_target_aligned=True)
print(res.as_dict())
print("cycles per iteration", res.cycles/4, "per group", res.cycles/8)
for issue in res.issues[:80]:
    ops = " | ".join(ins[i].original for i in issue.indices)
    print(f"{issue.cycle:3d} {issue.ops}: {ops}")
