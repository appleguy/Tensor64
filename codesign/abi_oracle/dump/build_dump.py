#!/usr/bin/env python3
"""Build the host C decoder with opt-in dump hooks from an archived build snapshot (the source the SFT-A ROM was built from).
The snapshot is copied to <out>/src and text-patched there; the snapshot, repo and ROM bytes are never touched.
Usage: build_dump.py --build <.../g5l2> --out <private dir>
Produces <out>/abi_dump_probe (-DT64_ABI_DUMP) and <out>/abi_nodump_probe (flag off), and checks the patched
e2e_core.c compiles to an object identical to the unpatched one without the flag."""
import argparse, hashlib, shutil, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
FLAGS = ['-O2', '-std=c11', '-fno-fast-math', '-ffp-contract=off', '-DE_F_CFG=704', '-DE_LOOPS_CFG=4', '-DX5V6_G=5', '-DX5V6_R=2',
         '-DX5V6_MOE_E=10', '-DX5V6_MOE_EXPERT=640', '-DX5V6_MOE_ROUTER_GEMV=0', '-DX5V6_A2=1', '-DX5V6_VOCAB=16384', '-DX5V6_CTX=256']
INC = '#include "abi_dump.h"\n'
PATCHES = {
 'e2e_core.c': [
  ('#include "e2e_core.h"\n', '#include "e2e_core.h"\n' + INC),
  ('            TICK(s, S_ACT, for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + s->o[d]);\n',
   '            TICK(s, S_ACT, for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + s->o[d]);\n'
   '            ABI_REC(0, g, r, l, 0, E_D, s->x);\n'),
  ('            if (!linear(s, be, &EX[2], s->ff, s->down)) return -1;\n',
   '            if (!linear(s, be, &EX[2], s->ff, s->down)) return -1;\n'
   '            ABI_REC(3, g, r, l, 0, E_D, s->g3_shared); ABI_REC(4, g, r, l, 0, E_D, s->down);\n'
   '            { uint32_t rt[2] = {s->moe_current[layer], 0}; memcpy(&rt[1], &s->g3_gate_current[layer], 4); ABI_REC(5, g, r, l, 1, 2, rt); }\n'),
  ('            } else TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));\n        }\n        step_base +=',
   '            } else TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));\n            ABI_REC(1, g, r, l, 0, E_D, s->x);\n        }\n        step_base +='),
 ],
 'g3_trained_router.h': [
  ('#include', INC + '#include'),   # first include only
  ('        ids[l]=(uint8_t)arg; gates[l]=1.0f/denom;\n',
   '        ids[l]=(uint8_t)arg; gates[l]=1.0f/denom;\n'
   '        { float rec[256]; for (unsigned e=0;e<experts;++e) rec[e]=logits[e]; rec[experts]=gates[l]; ABI_REC(8, initial?1:0, arg, l, 0, experts+1, rec); }\n'),
 ],
 'host_engram_replay.c': [
  ('    x5r_epilogue(g_state->x, q6, q.scale, g_norms, g_norms + X5E_VEC, xo);\n    memcpy(g_state->x, xo, sizeof xo);\n',
   '    ABI_REC(6, 0, 0, 0, 0, E_D, g_state->x); ABI_REC(9, 0, 0, 0, 0, X5E_VEC, x); ABI_REC(7, 0, 0, 0, 1, 2 * X5E_VEC, q6);\n'
   '    x5r_epilogue(g_state->x, q6, q.scale, g_norms, g_norms + X5E_VEC, xo);\n    memcpy(g_state->x, xo, sizeof xo);\n'
   '    ABI_REC(2, 0, 0, 0, 0, E_D, g_state->x);\n'),
  ('#include "e2e_core.h"\n', '#include "e2e_core.h"\n' + INC),
 ],
}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--build', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    src = a.out / 'src'
    if src.exists(): sys.exit('refusing to overwrite ' + str(src))
    shutil.copytree(a.build / 'source' / 'benchmarks' / 'n64', src)
    core = src / 'e2e_decoder_v1'
    orig = {n: (core / n).read_bytes() for n in PATCHES}
    for name, reps in PATCHES.items():
        t = (core / name).read_text()
        for old, new in reps:
            if t.count(old) < 1 or (old != '#include' and t.count(old) != 1): sys.exit(f'anchor not unique/found in {name}: {old[:50]!r}')
            t = t.replace(old, new, 1)
        (core / name).write_text(t)
    shutil.copy(HERE / 'abi_dump.h', core); shutil.copy(HERE / 'abi_dump_probe.c', core)
    (a.out / 'orig').mkdir()
    for n, b in orig.items(): (a.out / 'orig' / n).write_bytes(b)
    cc = ['cc', *FLAGS]
    # byte-identity of the flag-off build: unpatched vs patched e2e_core.c objects
    ref = a.out / 'orig_e2e_core.o'; new = a.out / 'patched_e2e_core.o'
    shutil.copy(a.out / 'orig' / 'e2e_core.c', core / 'orig_e2e_core.c')
    subprocess.run([*cc, '-I' + str(core), '-c', str(core / 'orig_e2e_core.c'), '-o', str(ref)], check=True)
    subprocess.run([*cc, '-I' + str(core), '-c', str(core / 'e2e_core.c'), '-o', str(new)], check=True)
    same = ref.read_bytes() == new.read_bytes()
    print('nodump e2e_core.o identical to unpatched:', same)
    for exe, extra in (('abi_dump_probe', ['-DT64_ABI_DUMP']), ('abi_nodump_probe', [])):
        subprocess.run([*cc, *extra, '-I' + str(core), str(core / 'abi_dump_probe.c'), str(core / 'e2e_core.c'), '-lm', '-o', str(a.out / exe)], check=True)
    (a.out / 'MANIFEST.build.txt').write_text('\n'.join([f'build_snapshot={a.build}', f'flags={" ".join(FLAGS)}', f'nodump_object_identical={same}'] +
        [f'orig_sha256 {n}={hashlib.sha256(b).hexdigest()}' for n, b in orig.items()] + [f'patched_sha256 {n}={sha(core / n)}' for n in PATCHES] +
        [f'abi_dump.h={sha(HERE / "abi_dump.h")}', f'abi_dump_probe.c={sha(HERE / "abi_dump_probe.c")}', f'build_dump.py={sha(__file__)}']) + '\n')
    if not same: sys.exit(3)
main()
