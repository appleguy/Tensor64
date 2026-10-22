#!/usr/bin/env python3
"""Draft unbuilt A2 source patch against origin/main. Writes scratch only."""
import difflib, hashlib, json, subprocess
from pathlib import Path
ROOT=Path("/Volumes/NVM/AI Coding Projects/Tensor64")
OUT=Path(__file__).resolve().parent
BASE=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","origin/main"],text=True).strip()
def original(rel):
    return subprocess.check_output(["git","-C",str(ROOT),"show",f"{BASE}:{rel}"]).decode()
def replace(s,b,a,rel):
    n=s.count(b)
    if n!=1: raise AssertionError(f"{rel} substitution count={n} for {b[:80]!r}")
    return s.replace(b,a)
def sub(rel,edits):
    a=original(rel);b=a
    for before,after in edits:b=replace(b,before,after,rel)
    return a,b
changed={}
r="scripts/x5v6_moe.py"
new_aligned='''def synth_experts_aligned(seed: int, layers: int, count: int, width: int) -> list[list[dict[str, bytes]]]:
    """Exact full 64-column RSP tiles, no legacy F672 compaction/tail."""
    if count < 1 or count > 32 or width < 64 or width % 64:
        raise ValueError("expert count or width")
    rng = np.random.default_rng(seed + 3001)
    result = []
    for _ in range(layers):
        bank = []
        for _ in range(count):
            mats = {}
            for name in FFN_MATS:
                rows, cols = (width, 512) if name != "wd" else (512, width)
                codes, scales = base.rand_mat(rng, rows, cols, 0.5 / np.sqrt(cols))
                mats[name + ".codes"] = codes
                mats[name + ".scales"] = scales
            bank.append(mats)
        result.append(bank)
    return result


'''
changed[r]=sub(r,[
('def pack_expert(mats: Mapping[str, bytes]) -> bytes:',new_aligned+'def pack_expert(mats: Mapping[str, bytes]) -> bytes:'),
('def expert_size() -> int:','def expert_size(width: int = F) -> int:'),
('rows, cols = (F, 512) if name != "wd" else (512, F)','rows, cols = (width, 512) if name != "wd" else (512, width)'),
('def make_group(shared_group: bytes, bank: list[list[dict[str, bytes]]], count: int) -> bytes:',
 'def make_group(shared_group: bytes, bank: list[list[dict[str, bytes]]], count: int, width: int = F) -> bytes:'),
('exp_size = expert_size()','exp_size = expert_size(width)'),
('validate_group(bytes(result), count)','validate_group(bytes(result), count, width)'),
('def validate_group(blob: bytes, count: int) -> list[dict[str, int]]:',
 'def validate_group(blob: bytes, count: int, width: int = F) -> list[dict[str, int]]:'),
('en != expert_size()','en != expert_size(width)'),
('def make_oracle_bank(experts: list[list[dict[str, bytes]]], count: int) -> bytes:',
 'def make_oracle_bank(experts: list[list[dict[str, bytes]]], count: int, width: int = F) -> bytes:'),
('out.extend(pack_expert(expert))','out.extend(pack_expert(expert))\n    if expert_size(width) != len(pack_expert(experts[0][0])):\n        raise ValueError("expert oracle width mismatch")'),
])
r="scripts/build_heldout_x5_v6.py"
changed[r]=sub(r,[
('def generate_inputs(seed: int, prompts_path: Path, groups: int, loops: int, moe_e: int = 0) -> dict[str, Any]:\n    if moe_e:\n        set_ffn_width(704)  # generate complete source tiles before lossless 32-column compaction',
 'def generate_inputs(seed: int, prompts_path: Path, groups: int, loops: int, moe_e: int = 0,\n                    moe_shared: int = 672, moe_expert: int = 672) -> dict[str, Any]:\n    legacy_moe = bool(moe_e and moe_shared == 672 and moe_expert == 672)\n    if moe_e:\n        set_ffn_width(704 if legacy_moe else moe_shared)'),
('        x5 = moe.compact_shared(x5, layers)\n        set_ffn_width(672)\n        experts = moe.synth_experts(seed, layers, moe_e)',
 '        if legacy_moe:\n            x5 = moe.compact_shared(x5, layers)\n            set_ffn_width(672)\n            experts = moe.synth_experts(seed, layers, moe_e)\n        else:\n            experts = moe.synth_experts_aligned(seed, layers, moe_e, moe_expert)'),
('moe.make_group(blob, experts[2*g:2*g+2], moe_e)','moe.make_group(blob, experts[2*g:2*g+2], moe_e, moe_expert)'),
('moe.make_oracle_bank(experts, moe_e)','moe.make_oracle_bank(experts, moe_e, moe_expert)'),
('def compile_oracle(source: Path, work: Path, f: int, groups: int, loops: int, moe_e: int = 0) -> Path:',
 'def compile_oracle(source: Path, work: Path, f: int, groups: int, loops: int, moe_e: int = 0,\n                   moe_expert: int = 672, moe_router_gemv: bool = False) -> Path:'),
('f"-DX5V6_MOE_E={moe_e}",\n                    "-I"',
 'f"-DX5V6_MOE_E={moe_e}", f"-DX5V6_MOE_EXPERT={moe_expert}", f"-DX5V6_MOE_ROUTER_GEMV={int(moe_router_gemv)}",\n                    "-I"'),
('def layer_geometry(assets: dict[str, bytes], groups: int, loops: int, moe_e: int = 0) -> dict[str, Any]:',
 'def layer_geometry(assets: dict[str, bytes], groups: int, loops: int, moe_e: int = 0, moe_expert: int = 672) -> dict[str, Any]:'),
('moe.validate_group(blob, moe_e)','moe.validate_group(blob, moe_e, moe_expert)'),
('inst: Path, seed: int, engram: str = "standin", moe_e: int = 0, sd_bram: bool = False, opt: str = "") -> dict[str, Any]:\n    groups, loops = BUILDS[build]; f = 672 if moe_e else FFN',
 'inst: Path, seed: int, engram: str = "standin", moe_e: int = 0, sd_bram: bool = False, opt: str = "",\n              moe_shared: int = 672, moe_expert: int = 672, moe_router_gemv: bool = False) -> dict[str, Any]:\n    groups, loops = BUILDS[build]; f = moe_shared if moe_e else FFN'),
('compile_oracle(source, work, f, groups, loops, moe_e)',
 'compile_oracle(source, work, f, groups, loops, moe_e, moe_expert, moe_router_gemv)'),
('f"X5V6_MOE_E={moe_e}", f"X5V6_SD_BRAM={int(sd_bram)}"',
 'f"X5V6_MOE_E={moe_e}", f"X5V6_MOE_EXPERT={moe_expert}", f"X5V6_MOE_ROUTER_GEMV={int(moe_router_gemv)}", f"X5V6_SD_BRAM={int(sd_bram)}"'),
('geometry = layer_geometry(assets, groups, loops, moe_e)',
 'geometry = layer_geometry(assets, groups, loops, moe_e, moe_expert)'),
('"moe_top_k": 1 if moe_e else 0,',
 '"moe_top_k": 1 if moe_e else 0, "moe_shared": moe_shared if moe_e else 0,\n        "moe_expert": moe_expert if moe_e else 0, "moe_router_gemv": bool(moe_router_gemv),'),
('ap.add_argument("--moe-e", type=int, choices=(0, 8, 14), default=0, help="0=dense byte-identical expected; 8 or 14=synthetic top-1 MoE")',
 'ap.add_argument("--moe-e", type=int, choices=(0, 8, 10, 14), default=0, help="0=dense; 8/14 legacy, 10=A2")\n    ap.add_argument("--moe-shared", type=int, default=672)\n    ap.add_argument("--moe-expert", type=int, default=672)\n    ap.add_argument("--moe-router-gemv", action="store_true")'),
('    if not a.allow_dirty:\n',
 '    if a.moe_e and (a.moe_shared % 64 or a.moe_expert % 64 or a.moe_shared < 64 or a.moe_expert < 64):\n        raise ValueError("MoE FFN widths must be positive multiples of 64")\n    if a.moe_e == 10 and (a.moe_shared, a.moe_expert, a.builds) != (704, 640, ["g5l2"]):\n        raise ValueError("A2 frozen ROM shape requires g5l2, S704/F640/E10")\n    if a.moe_e in (8,14) and (a.moe_shared, a.moe_expert) != (672,672):\n        raise ValueError("legacy MoE-8/14 widths frozen at F672")\n    if not a.allow_dirty:\n'),
('set_ffn_width(FFN if not a.moe_e else 704)',
 'set_ffn_width(FFN if not a.moe_e else (704 if a.moe_e in (8,14) else a.moe_shared))'),
('inputs = generate_inputs(a.seed, a.prompts, groups, loops, a.moe_e)',
 'inputs = generate_inputs(a.seed, a.prompts, groups, loops, a.moe_e, a.moe_shared, a.moe_expert)'),
('a.seed, a.engram, a.moe_e, a.sd_bram, a.opt)',
 'a.seed, a.engram, a.moe_e, a.sd_bram, a.opt, a.moe_shared, a.moe_expert, a.moe_router_gemv)'),
])
r="scripts/x5v6_moe_core_patch.py"
changed[r]=sub(r,[('TICK(s, S_ACT, t64_swiglu(s->gate, s->up, E_F, s->ff));',
'TICK(s, S_ACT, t64_swiglu(s->gate, s->up, X5V6_MOE_EXPERT, s->ff));')])
r="benchmarks/n64/heldout_x5_v6/x5v6_main.c"
changed[r]=sub(r,[('w->rows = i < 2 ? E_F : E_D; w->cols = i < 2 ? E_D : E_F;',
'w->rows = i < 2 ? X5V6_MOE_EXPERT : E_D; w->cols = i < 2 ? E_D : X5V6_MOE_EXPERT;')])
r="benchmarks/n64/heldout_x5_v6/host_oracle.c"
# Two occurrences of the same declaration, each is an independent host-oracle parser.
a=original(r)
b=a.replace('unsigned rows = i < 2 ? E_F : E_D, cols = i < 2 ? E_D : E_F;',
            'unsigned rows = i < 2 ? X5V6_MOE_EXPERT : E_D, cols = i < 2 ? E_D : X5V6_MOE_EXPERT;')
if b==a or a.count('unsigned rows = i < 2 ? E_F : E_D, cols = i < 2 ? E_D : E_F;')!=2:raise AssertionError(r)
changed[r]=(a,b)
r="benchmarks/n64/heldout_x5_v6/Makefile"
changed[r]=sub(r,[('X5V6_MOE_E ?= 0\n',
 'X5V6_MOE_E ?= 0\nX5V6_MOE_EXPERT ?= 672\nX5V6_MOE_ROUTER_GEMV ?= 0\n'),
('-DX5V6_MOE_E=$(X5V6_MOE_E) -DX5V6_SD_BRAM',
 '-DX5V6_MOE_E=$(X5V6_MOE_E) -DX5V6_MOE_EXPERT=$(X5V6_MOE_EXPERT) -DX5V6_MOE_ROUTER_GEMV=$(X5V6_MOE_ROUTER_GEMV) -DX5V6_SD_BRAM')])
r="benchmarks/n64/heldout_x5_v6/x5v6_moe.h"
a=original(r)
b=replace(a,'#if X5V6_MOE_E != 0 && X5V6_MOE_E != 8 && X5V6_MOE_E != 14',
          '#if X5V6_MOE_E != 0 && X5V6_MOE_E != 8 && X5V6_MOE_E != 10 && X5V6_MOE_E != 14',r)
b=replace(b,'#error "X5V6_MOE_E must be 0, 8, or 14"',
          '#error "X5V6_MOE_E must be 0, 8, 10, or 14"',r)
b=replace(b,'static inline void x5v6_moe_routes(','''#ifndef X5V6_MOE_EXPERT
#define X5V6_MOE_EXPERT E_F
#endif
#ifndef X5V6_MOE_ROUTER_GEMV
#define X5V6_MOE_ROUTER_GEMV 0
#endif
#ifndef X5V6_G
#define X5V6_G 3
#endif
#if X5V6_MOE_ROUTER_GEMV && X5V6_MOE_E
/* Real FP32 512xE GEMV, synthetic deterministic weights. No quality claim.
 * Resident .bss = 2G x E x 512 x sizeof(float), NOT INT8 router storage. */
static float x5v6_router_weight[2 * X5V6_G][X5V6_MOE_E][512];
static int x5v6_router_initialized;
static void x5v6_router_init(void) {
    if (x5v6_router_initialized) return;
    for (unsigned l=0; l<2*X5V6_G; ++l)
        for (unsigned e=0; e<X5V6_MOE_E; ++e)
            for (unsigned d=0; d<512; ++d) {
                uint32_t z=(l+1u)*0x9e3779b9u^(e+1u)*0x7feb352du^(d+1u)*0x846ca68bu;
                z^=z>>16; z*=0x7feb352du; z^=z>>15;
                x5v6_router_weight[l][e][d]=(float)((int)(z&1023u)-512) / 16384.0f;
            }
    x5v6_router_initialized=1;
}
#endif
static inline void x5v6_moe_routes(''',r)
b=replace(b,'    /* Integer quantization of a sparse source-state projection deliberately',
'''#if X5V6_MOE_ROUTER_GEMV && X5V6_MOE_E
    x5v6_router_init();
    if (layers > 2*X5V6_G || experts > X5V6_MOE_E) return;
    for (unsigned l=0; l<layers; ++l) {
        float best=-3.402823466e38f; unsigned arg=0;
        for (unsigned e=0; e<experts; ++e) {
            float sum=0.0f;
            for (unsigned d=0; d<512; ++d) sum+=x5v6_router_weight[l][e][d]*x[d];
            if (sum > best) { best=sum; arg=e; }
        }
        routes[l]=(uint8_t)arg;
    }
    return;
#endif
    /* Integer quantization of a sparse source-state projection deliberately''',r)
changed[r]=(a,b)
patch=[]
for rel,(old,new) in changed.items():
    if old==new:raise AssertionError("no change "+rel)
    patch.extend(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),
           fromfile="a/"+rel,tofile="b/"+rel))
(OUT/"a2_cdb3moe_streaming_origin_main.patch").write_text("".join(patch))
(OUT/"patch_manifest.json").write_text(json.dumps({"base_sha":BASE,"changed_files":list(changed),
   "status":"UNBUILT/UNTESTED; phase2 host oracle and legacy byte-identical gates mandatory",
   "router_note":"FP32 weights add 204800 B to RDRAM, not the 51200 B INT8 router estimate"},indent=2)+"\n")
print("origin_main",BASE,"files",len(changed),"patch_lines",len(patch))
for x in changed:print(x)
