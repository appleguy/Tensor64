import sys
sys.path.insert(0, '/Volumes/sNVM/workspaces/Tensor64/repo/codesign/event_sim')
import rsp_pipe

def V(s): return s
# candidate VU-only order starting cycle 5 (we'll prepend placeholder nops? we track base)
vu_early = [
 "vadd $v02,$v01,$v20.e0", # 5? actual cycle 5
 "vand $v12,$v11,$v22.e0", # M1 energy
 "vand $v13,$v11,$v23.e0", # M2 seedbit
 "vand $v14,$v11,$v31.e0", # M3 gatebit
 "vand $v02,$v02,$v21.e0", # C2 phase
 "vmudn $v16,$v12,$v24.e0", # E0 e*104
 "vlt $v15,$v20.e0,$v13",   # S1 1<seedbit
 "vmrg $v15,$v28.e0,$v00",  # S2 S140
]
# diag indicators
diag = [
 ("veq $v03,$v03,$v02","vmrg $v03,$v20.e0,$v00"),
 ("veq $v05,$v05,$v02","vmrg $v05,$v20.e0,$v00"),
 ("veq $v08,$v08,$v02","vmrg $v08,$v20.e0,$v00"),
 ("veq $v10,$v10,$v02","vmrg $v10,$v20.e0,$v00"),
]
orth = [
 ("veq $v04,$v04,$v02","vmrg $v04,$v20.e0,$v00"),
 ("veq $v06,$v06,$v02","vmrg $v06,$v20.e0,$v00"),
 ("veq $v07,$v07,$v02","vmrg $v07,$v20.e0,$v00"),
 ("veq $v09,$v09,$v02","vmrg $v09,$v20.e0,$v00"),
]
# Build rest sequence: manually interleave starting from cycle13 (index 8 after early)
seq = list(vu_early)
# cycles13-20 diag pairs
for q,m in diag:
    seq += [q,m]
# remaining after cycle20: 29 ops
# Let's create candidate list:
rest = []
# helper ops
D1="vadd $v03,$v03,$v05"
D2="vadd $v08,$v08,$v10"
D3="vadd $v03,$v03,$v08"
O1="vadd $v04,$v04,$v06"
O2="vadd $v07,$v07,$v09"
O3="vadd $v04,$v04,$v07"
G1="vlt $v14,$v20.e0,$v14"
G2="vmrg $v03,$v03,$v00"
T ="vadd $v04,$v04,$v03"
P1="vadd $v14,$v04,$v13"
P2="vlt $v13,$v00,$v14"
P3="vmrg $v19,$v02,$v01"
B1="vmudn $v17,$v04,$v26.e0"
B2="vadd $v17,$v17,$v27.e0"
Cc="vlt $v14,$v00,$v04"
Cs="vmrg $v18,$v17,$v00"
N ="vge $v18,$v18,$v15"
E1="vadd $v16,$v16,$v29.e0"
E2="vmudn $v17,$v18,$v25.e0"
E3="vadd $v16,$v16,$v17"
F1="vmudn $v19,$v19,$v23.e0"
# orth pairs
qu,mu=orth[0]; ql,ml=orth[1]; qr,mr=orth[2]; qb,mb=orth[3]

# initial hand attempt rest cycles21..:
rest = [
 D1, qu, mu, D2, ql, ml, qr, D3, mr, qb, mb, # through cycle31
 O1, # 32
 Cc, # try ordering later; let's just place all and inspect
 O2, G1, O3, G2, T,
 P1, B1, P2, P3, G1 if False else B2, E1, Cc, F1, Cs, N, E2, E3,
]
seq += rest
ins = rsp_pipe.parse_listing("\n".join(seq))
res = rsp_pipe.simulate(ins, repeat=1)
print(res.as_dict())
print(res.stalls)
# simulate with base offset? issue cycles start at 0 here; add 5? We'll print actual trace with stalls
i=0; cycle=0
# reuse rsp_pipe internal trace? just print res.issues with offsets
for it in res.issues:
    print(it.cycle, it.ops)
