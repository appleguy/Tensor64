"""Find a low-cycle VU schedule for the direct-scatter LF2 group loop.

Model rules are those in codesign/event_sim/rsp_pipe.py (SIM-PIPE-UNVALIDATED):
VU result ready +4; VCC ready +1; one VU issue per cycle; SU pairs independently.
We model compare->vmrg pairs as atomic two-cycle blocks so no compare can
clobber VCC between the pair.
"""
from __future__ import annotations
import random, math, json, sys

# Actions: name -> (duration, deps(list of action names), reads_regs, writes_regs)
# deps are completed-action readiness with latency 4 in VU cycles.
# For blocks, second op cycle is start+1 and writes final reg ready start+1+4.
CONST = {20,21,22,23,24,25,26,27,28,29,31}  # always ready
LOAD_READY = {
    'v01':5,   # center lrv at cycle1 -> ready5
    'v11':6,   # meta lqv at cycle2 -> ready6
    'v03':7,   # TL lqv c3 ->7
    'v05':9,   # TR lrv c5 ->9
    'v08':10,  # BL lqv c6 ->10
    'v10':12,  # BR lrv c8 ->12
    'v04':14,  # U lrv c10 ->14
    'v06':15,  # L lqv c11 ->15
    'v07':17,  # R lrv c13 ->17
    'v09':19,  # B lrv c15 ->19
}

# action definitions: name, dur, deps (names), fixed_ready (load ready lower bounds)
ACTIONS = {}
def add(name, ops, deps=(), fixed=0):
    ACTIONS[name] = dict(name=name, ops=ops, dur=len(ops), deps=list(deps), fixed=fixed)

# singles (dur1)
add('C1', ["vadd $v02,$v01,$v20.e0"], fixed=5)
add('C2', ["vand $v02,$v02,$v21.e0"], deps=['C1'])
add('M1', ["vand $v12,$v11,$v22.e0"], fixed=6)
add('M2', ["vand $v13,$v11,$v23.e0"], fixed=6)
add('M3', ["vand $v14,$v11,$v31.e0"], fixed=6)
add('G1', ["vlt $v14,$v20.e0,$v14"], deps=['M3'])
add('E0', ["vmudn $v16,$v12,$v24.e0"], deps=['M1'])
add('E1', ["vadd $v16,$v16,$v29.e0"], deps=['E0'])
# atomic blocks dur2
add('S', ["vlt $v15,$v20.e0,$v13", "vmrg $v15,$v28.e0,$v00"], deps=['M2'])
# neighbor pairs (all depend C2; fixed load ready)
# regs: v03 TL, v05 TR, v08 BL, v10 BR ; v04 U, v06 L, v07 R, v09 B
for reg, loadready in [('v03',7),('v05',9),('v08',10),('v10',12),('v04',14),('v06',15),('v07',17),('v09',19)]:
    name = 'N'+reg[1:]
    add(name, [f"veq ${reg},${reg},$v02", f"vmrg ${reg},$v20.e0,$v00"], deps=['C2'], fixed=loadready)
# diag tree
add('D1', ["vadd $v03,$v03,$v05"], deps=['N03','N05'])
add('D2', ["vadd $v08,$v08,$v10"], deps=['N08','N10'])
add('D3', ["vadd $v03,$v03,$v08"], deps=['D1','D2'])
add('G2', ["vmudn $v03,$v03,$v14"], deps=['D3','G1'])
# orth tree
add('O1', ["vadd $v04,$v04,$v06"], deps=['N04','N06'])
add('O2', ["vadd $v07,$v07,$v09"], deps=['N07','N09'])
add('O3', ["vadd $v04,$v04,$v07"], deps=['O1','O2'])
add('T', ["vadd $v04,$v04,$v03"], deps=['O3','G2'])
# phase chain
add('P1', ["vadd $v14,$v04,$v13"], deps=['T'])  # uses v13 raw seedbit 0/256; total + seed>0
add('PP', ["vlt $v13,$v00,$v14", "vmrg $v19,$v02,$v01"], deps=['P1'])
add('F1', ["vmudn $v19,$v19,$v23.e0"], deps=['PP'])
# base/energy chain
add('B1', ["vmudn $v17,$v04,$v26.e0"], deps=['T'])
add('B2', ["vadd $v17,$v17,$v27.e0"], deps=['B1'])
add('CS', ["vlt $v14,$v00,$v04", "vmrg $18,$v17,$v00"], deps=['T','B2'])
# note typo guard: fix operands later
ACTIONS['CS']['ops'] = ["vlt $v14,$v00,$v04", "vmrg $v18,$v17,$v00"]
add('NMAX', ["vge $v18,$v18,$v15"], deps=['CS','S'])
add('E2', ["vmudn $v17,$v18,$v25.e0"], deps=['NMAX'])
add('E3', ["vadd $v16,$v16,$v17"], deps=['E1','E2'])

# ---- critical path weight to final E3 ----
# weight ~ longest downstream chain length (ops) to E3 or F1
children = {k: [] for k in ACTIONS}
for k,a in ACTIONS.items():
    for d in a['deps']:
        children[d].append(k)

def downstream_depth(name):
    if not children[name]:
        return 1
    return 1 + max(downstream_depth(c) for c in children[name])

weight = {k: downstream_depth(k) for k in ACTIONS}
# emphasize E3 path; F1 earlier not needed
print('downstream depths:', {k:weight[k] for k in sorted(weight, key=lambda x:-weight[x])[:15]})

def simulate(order_fn, seed=0):
    rng = random.Random(seed)
    A = ACTIONS
    # completed readiness time per action
    ready_at = {k:0 for k in A}
    start_time = {}
    cycle = 5
    done = set()
    # We continuously schedule VU cycles; but dependencies may create idle slots
    while len(done) < len(A):
        # actions whose first op can start at this cycle (duration fits)
        ready = []
        for k,a in A.items():
            if k in done: continue
            ok = True
            st = a['fixed']
            for d in a['deps']:
                if d not in done:
                    ok = False; break
                st = max(st, ready_at[d])
            if ok and st <= cycle:
                ready.append(k)
        if not ready:
            # jump to earliest next readiness
            nxt = None
            for k,a in A.items():
                if k in done: continue
                ok=True; st=a['fixed']
                for d in a['deps']:
                    if d not in done: ok=False; break
                    st=max(st,ready_at[d])
                if ok:
                    nxt = st if nxt is None else min(nxt, st)
            if nxt is None:
                raise RuntimeError('deadlock')
            cycle = max(cycle+1, nxt)
            continue
        # pick action by priority
        choice = order_fn(ready, cycle, rng, weight, start_time)
        a = A[choice]
        start_time[choice] = cycle
        end_cycle = cycle + a['dur'] - 1
        ready_at[choice] = end_cycle + 4
        done.add(choice)
        cycle += a['dur']
    return start_time, ready_at

def greedy(ready, cycle, rng, weight, start_time):
    # prioritize by weight, then by fixed ready/earliest; random tiebreak
    scored = [(weight[k], rng.random(), k) for k in ready]
    scored.sort(reverse=True)
    return scored[0][2]

def make_random_fn(temp):
    def fn(ready, cycle, rng, weight, start_time):
        # score weight + noise
        scored = []
        for k in ready:
            s = weight[k]*1.0 + rng.gauss(0, temp)
            scored.append((s, k))
        scored.sort(reverse=True)
        return scored[0][1]
    return fn

if __name__ == '__main__':
    best = None
    best_starts = None
    for seed in range(20000):
        if seed == 0:
            fn = greedy
        else:
            fn = make_random_fn(1.5 + (seed % 7)*0.3)
        starts, ready = simulate(fn, seed)
        makespan = max(ready[k] - 4 for k in ready)  # last issue cycle
        score = (starts['E3'], starts['F1'], makespan, sum(starts.values()))
        if best is None or score < best:
            best = score
            best_starts = starts
            print('best', seed, best, 'E3', starts['E3'], 'NMAX', starts['NMAX'], 'T', starts['T'], 'F1', starts['F1'])
    print('FINAL', best)
    for k in sorted(best_starts, key=lambda x:(best_starts[x], x)):
        a=ACTIONS[k]
        print(f"{best_starts[k]:3d} {k:4s} dur{a['dur']} deps={a['deps']} {a['ops'][0]}")
