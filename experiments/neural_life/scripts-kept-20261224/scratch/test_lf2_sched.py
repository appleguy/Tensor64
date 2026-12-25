import sys
sys.path.insert(0, "/Volumes/sNVM/workspaces/Tensor64/repo/codesign/event_sim")
import rsp_pipe

seq = []
def S(op): seq.append(op)
def P(su, vu):
    seq.append(su); seq.append(vu)

# cycles 0..4 loads only
S("lqv $v01,0,0,t2")
S("lrv $v01,0,16,t2")
S("lqv $v11,0,0,t3")
S("lqv $v03,0,-144,a0")
S("lqv $v05,0,-144,a1")

# cycles 5..15: load paired with VU
P("lrv $v05,0,-128,a1", "vadd $v02,$v01,$v20.e0")        # c5 C1
P("lqv $v08,0,144,a0", "vand $v14,$v11,$v31.e0")         # c6 M3
P("lqv $v10,0,144,a1", "vand $v13,$v11,$v23.e0")         # c7 M2
P("lrv $v10,0,160,a1", "vand $v12,$v11,$v22.e0")         # c8 M1
P("lqv $v04,0,-144,t2", "vand $v02,$v02,$v21.e0")        # c9 C2
P("lrv $v04,0,-128,t2", "vlt $v14,$v20.e0,$v14")         # c10 G1
P("lqv $v06,0,0,a0", "vlt $v15,$v20.e0,$v13")            # c11 S1
P("lqv $v07,0,0,a1", "vmrg $v15,$v28.e0,$v00")           # c12 S2
P("lrv $v07,0,16,a1", "veq $v05,$v05,$v02")              # c13 N05_1
P("lqv $v09,0,144,t2", "vmrg $v05,$v20.e0,$v00")         # c14 N05_2
P("lrv $v09,0,160,t2", "veq $v03,$v03,$v02")             # c15 N03_1

# cycles 16..22: scalar increments paired with VU
P("addiu t4,t4,8", "vmrg $v03,$v20.e0,$v00")             # c16 N03_2
P("addiu t5,t5,8", "veq $v10,$v10,$v02")                 # c17 N10_1
P("addiu t3,t3,16", "vmrg $v10,$v20.e0,$v00")            # c18 N10_2
P("addiu a0,a0,16", "veq $v08,$v08,$v02")                # c19 N08_1
P("addiu a1,a1,16", "vmrg $v08,$v20.e0,$v00")            # c20 N08_2
P("addiu t2,t2,16", "vadd $v03,$v03,$v05")               # c21 D1
P("addiu s2,s2,-1", "veq $v06,$v06,$v02")                # c22 N06_1
S("vmrg $v06,$v20.e0,$v00")                               # c23 N06_2
S("vadd $v08,$v08,$v10")                                  # c24 D2
S("veq $v07,$v07,$v02")                                   # c25 N07_1
S("vmrg $v07,$v20.e0,$v00")                               # c26 N07_2
S("veq $v04,$v04,$v02")                                   # c27 N04_1
S("vmrg $v04,$v20.e0,$v00")                               # c28 N04_2
S("veq $v09,$v09,$v02")                                   # c29 N09_1
S("vmrg $v09,$v20.e0,$v00")                               # c30 N09_2
S("vadd $v03,$v03,$v08")                                  # c31 D3
S("vadd $v04,$v04,$v06")                                  # c32 O1
S("vmudn $v16,$v12,$v24.e0")                              # c33 E0
S("vadd $v07,$v07,$v09")                                  # c34 O2
S("vmudn $v03,$v03,$v14")                                 # c35 G2
S("vadd $v16,$v16,$v29.e0")                               # c37 E1
S("vadd $v04,$v04,$v07")                                  # c38 O3
S("vadd $v04,$v04,$v03")                                  # c42 T
S("vmudn $v17,$v04,$v26.e0")                              # c46 B1
S("vadd $v14,$v04,$v13")                                  # c47 P1
S("vadd $v17,$v17,$v27.e0")                               # c50 B2
S("vlt $v13,$v00,$v14")                                   # c51 PP1
S("vmrg $v19,$v02,$v01")                                  # c52 PP2
S("vlt $v14,$v00,$v04")                                   # c54 CS1
S("vmrg $v18,$v17,$v00")                                  # c55 CS2
S("vmudn $v19,$v19,$v23.e0")                              # c56 F1
S("vge $v18,$v18,$v15")                                   # c59 NMAX
S("spv $v19,0,0,t4")                                      # c60 store phase
S("vmudn $v17,$v18,$v25.e0")                              # c63 E2
S("vadd $v16,$v16,$v17")                                  # c67 E3
S("bnez s2,LF2_Group")
S("suv $v16,0,0,t5")

text = "\n".join(seq)
ins = rsp_pipe.parse_listing(text)
res = rsp_pipe.simulate(ins, repeat=8, branch_target_aligned=True)
print(res.as_dict())
print("cycles/group taken average:", res.cycles/8)
# print first iteration issue trace
for issue in res.issues[:120]:
    ops = " | ".join(ins[i].original for i in issue.indices)
    print(f"{issue.cycle:3d} {issue.ops}: {ops}")
