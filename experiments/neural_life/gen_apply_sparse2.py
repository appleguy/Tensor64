#!/usr/bin/env python3
"""Generate an exact sparse/threshold Neural Life second-layer apply kernel.

The 40 ReLU decisions are monotone in the signed int32 accumulator. A small
host C program using single-precision, non-contracted arithmetic finds the
first active integer for each hidden unit and verifies the predicate over
random/extreme int32 values. The generated header is then checked again by
``test_apply_sparse2.py`` against the dense apply, and by the checked Ares ROM.

The JSON operation-count model is SIM-UNVALIDATED. Its scale comes only from
Neural Life's physical 77-A apply ticks and Ares active-density diagnostic;
no LLM-token Tick constants are used.
"""
from __future__ import annotations

import argparse
import heapq
import json
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "life_apply_sparse2.h"

# 77-A physical CPU split, apply ticks per 256-cell macro step.
PHYS_APPLY_TICKS = 589_600
# Ares applystat: active hidden evaluations per macro step, 16-step means.
ACTIVE_PER_STEP = (93_816 + 93_932 + 94_003 + 94_058) / 4 / 16
CELLS = 256
HIDDEN = 40


def parse_w2() -> list[list[int]]:
    text = (HERE / "weights.h").read_text()
    match = re.search(r"life_w2\[40\]\[8\]\s*=\s*\{(.*?)\n\};", text, re.S)
    if not match:
        raise ValueError("life_w2 not found")
    rows = re.findall(r"\{([^{}]+)\}", match.group(1))
    if len(rows) != 40:
        raise ValueError(f"expected 40 rows, got {len(rows)}")
    w2 = [[int(x) for x in re.findall(r"-?\d+", row)] for row in rows]
    if any(len(row) != 8 for row in w2):
        raise ValueError("each life_w2 row must have 8 entries")
    return w2


THRESHOLD_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <limits.h>
#include "weights.h"
static uint32_t rng=0x19ab3c7du;
static uint32_t next(void){rng=rng*1664525u+1013904223u;return rng;}
static float value(int32_t a,int h){
    return (float)a*(LIFE_S1/128.f)+life_b1[h];
}
int main(void){
    int32_t thresholds[LIFE_H];
    for(int h=0;h<LIFE_H;h++){
        int32_t lo=INT32_MIN,hi=INT32_MAX;
        if(value(lo,h)>0.f){fprintf(stderr,"all-active h=%d\n",h);return 1;}
        if(!(value(hi,h)>0.f)){fprintf(stderr,"none-active h=%d\n",h);return 1;}
        while((int64_t)hi-(int64_t)lo>1){
            int32_t mid=(int32_t)((int64_t)lo+((int64_t)hi-(int64_t)lo)/2);
            if(value(mid,h)>0.f)hi=mid;else lo=mid;
        }
        thresholds[h]=hi;
        if(value(hi,h)<=0.f || value(hi-1,h)>0.f){
            fprintf(stderr,"bad threshold h=%d t=%d\n",h,hi);return 1;
        }
    }
    const int32_t edge[]={INT32_MIN,INT32_MIN+1,-1000000,-1000,-100,-10,
        -2,-1,0,1,2,10,100,1000,1000000,INT32_MAX-1,INT32_MAX};
    for(int h=0;h<LIFE_H;h++){
        for(unsigned e=0;e<sizeof(edge)/sizeof(edge[0]);e++){
            int32_t a=edge[e];
            if((a>=thresholds[h])!=(value(a,h)>0.f)){
                fprintf(stderr,"edge mismatch h=%d a=%d t=%d\n",h,a,thresholds[h]);
                return 1;
            }
        }
        for(int n=0;n<20000;n++){
            int32_t a=(int32_t)next();
            if((a>=thresholds[h])!=(value(a,h)>0.f)){
                fprintf(stderr,"random mismatch h=%d a=%d t=%d\n",h,a,thresholds[h]);
                return 1;
            }
        }
        printf("%d%s",thresholds[h],h==LIFE_H-1?"\n":",");
    }
    return 0;
}
"""


def find_thresholds() -> list[int]:
    compiler = shutil.which("clang") or shutil.which("cc")
    if not compiler:
        raise RuntimeError("host C compiler missing")
    with tempfile.TemporaryDirectory(prefix="life-relu-threshold-") as td:
        src = Path(td) / "threshold.c"
        exe = Path(td) / "threshold"
        src.write_text(THRESHOLD_C)
        build = subprocess.run([
            compiler, "-std=c11", "-O2", "-fno-fast-math",
            "-ffp-contract=off", "-fno-vectorize", "-fno-slp-vectorize",
            "-I", str(HERE), str(src), "-o", str(exe),
        ], capture_output=True, text=True, timeout=30)
        if build.returncode:
            raise RuntimeError(build.stderr)
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        if run.returncode:
            raise RuntimeError(run.stderr)
        thresholds = [int(x) for x in run.stdout.strip().split(",")]
        if len(thresholds) != HIDDEN:
            raise ValueError("threshold count mismatch")
        return thresholds


def _scheduled_row(chans: list[int]) -> list[tuple[str, int]]:
    k = len(chans)
    if k == 1:
        return [("load", 0), ("mul", 0), ("add", 0)]
    if k == 2:
        return [("load", 0), ("load", 1), ("mul", 0), ("add", 0),
                ("mul", 1), ("add", 1)]
    order = [("load", 0), ("load", 1), ("mul", 0)]
    for i in range(1, k - 1):
        order.append(("load", i + 1))
        order.append(("mul", i))
    order.append(("add", 0))
    order.append(("mul", k - 1))
    for i in range(1, k):
        order.append(("add", i))
    return order


def _scheduled_row_dup(chans: list[int], row: list[int]) -> tuple[list[tuple[str, int, int]], list[int], list[int]]:
    """Schedule a sparse row reusing equal products within the row.

    Returns (ops, group_rep_chans, group_channels). Each op is
    (kind, group_index, channel) where kind is load/mul/add. Equal-weight
    channels share one mul.s product so every accumulator still receives the
    exact same bit product in h order, with fewer FP multiplies. No two mul.s
    instructions are adjacent (VR4300 rev 1.x erratum).
    """
    groups: dict[int, list[int]] = {}
    order: list[int] = []
    for c in chans:
        w = row[c]
        if w not in groups:
            groups[w] = []
            order.append(w)
        groups[w].append(c)
    reps = [groups[w][0] for w in order]
    ops: list[tuple[str, int, int]] = []
    g = len(order)
    if g == 0:
        return ops, reps, [c for w in order for c in groups[w]]
    ops.append(("load", 0, reps[0]))
    if g > 1:
        ops.append(("load", 1, reps[1]))
    for k in range(g):
        if k > 0:
            if k + 1 < g:
                ops.append(("load", k + 1, reps[k + 1]))
        elif k == 0 and g == 2:
            pass
        ops.append(("mul", k, reps[k]))
        for c in groups[order[k]]:
            ops.append(("add", k, c))
    # Above loop for k=0 emitted load/mul/add after initial two loads. For
    # k>=1 the next load was emitted before mul, keeping loads ahead and mul
    # separated by the previous group's add.s.
    return ops, reps, [c for w in order for c in groups[w]]


def _emit_row_asm(lines: list[str], h: int, row: list[int],
                  fused: bool) -> None:
    chans = [c for c, weight in enumerate(row) if weight]
    if not fused:
        temps = [f"t{i}" for i in range(len(chans))]
        lines += [
            "#ifdef __mips__",
            "    {",
            f"        int32_t acc_=hb[{h}];",
            f"        if(acc_>=life_relu_threshold[{h}]){{",
            "            float v_=(float)acc_*scale_+b_all[" + str(h) + "];",
            "            float " + ",".join(f"{t}_" for t in temps) + ";",
            "            __asm__ __volatile__(",
        ]
        for op, i in _scheduled_row(chans):
            c = chans[i]
            if op == "load":
                insn = f'"lwc1 %[{temps[i]}],{32*h + 4*c}(%[w_])\\n\\t"'
            elif op == "mul":
                insn = f'"mul.s %[{temps[i]}],%[v_],%[{temps[i]}]\\n\\t"'
            else:
                insn = f'"add.s %[a{c}],%[a{c}],%[{temps[i]}]\\n\\t"'
            lines.append("                " + insn)
        outputs = [f'[a{c}] "+f"(a{c})' for c in chans] + [
            f'[{t}] "=&f"({t}_)' for t in temps]
    else:
        ops, reps, _ = _scheduled_row_dup(chans, row)
        temps = [f"t{i}" for i in range(len(reps))]
        lines += [
            "#ifdef __mips__",
            "    {",
            f"        int32_t acc_=hb[{h}];",
            f"        if(acc_>=life_relu_threshold[{h}]){{",
            "            float v_=(float)acc_*scale_+b_all[" + str(h) + "];",
            "            float " + ",".join(f"{t}_" for t in temps) + ";",
            "            __asm__ __volatile__(",
        ]
        for op, gi, c in ops:
            if op == "load":
                insn = f'"lwc1 %[t{gi}],{32 * h + 4 * c}(%[w_])\\n\\t"'
            elif op == "mul":
                insn = f'"mul.s %[t{gi}],%[v_],%[t{gi}]\\n\\t"'
            else:
                insn = f'"add.s %[a{c}],%[a{c}],%[t{gi}]\\n\\t"'
            lines.append("                " + insn)
        outputs = [f'[a{c}] "+f"(a{c})' for c in chans] + [
            f'[t{i}] "=&f"({t}_)' for i, t in enumerate(temps)]
    inputs = ['[v_] "f"(v_)', '[w_] "r"(w_all)']
    lines += [
        "                : " + ", ".join(outputs),
        "                : " + ", ".join(inputs),
        "            );",
        "        }",
        "    }",
        "#else",
        "    {",
        f"        int32_t acc_=hb[{h}];",
        f"        if(acc_>=life_relu_threshold[{h}]){{",
        f"            float v_=(float)acc_*scale_+b_all[{h}];",
    ]
    if not fused:
        for c in chans:
            lines.append(f"            a{c} += v_ * w_all[{8*h+c}];")
    else:
        # Group equal weights in the host fallback too, matching the MIPS
        # product reuse (the host test checks exact IEEE bits).
        groups: dict[int, list[int]] = {}
        order: list[int] = []
        for c in chans:
            w = row[c]
            if w not in groups:
                groups[w] = []
                order.append(w)
            groups[w].append(c)
        for gi, w in enumerate(order):
            rep = groups[w][0]
            lines.append(f"            float p{gi}_ = v_ * w_all[{8*h+rep}];")
            for c in groups[w]:
                lines.append(f"            a{c} += p{gi}_;")
    lines += ["        }", "    }", "#endif"]


def generate(w2: list[list[int]], thresholds: list[int]) -> str:
    lines = [
        "/* Generated by gen_apply_sparse2.py; do not hand-edit.",
        " * Exact h=0..39 float accumulation, omitting only +0.0 weight terms.",
        " * Integer ReLU thresholds were binary-searched and verified with",
        " * non-contracted host IEEE-single arithmetic; Ares validates the ROM.",
        " * MIPS path hand-schedules each active row so no two FP multiplies",
        " * are adjacent (VR4300 rev 1.x erratum), preserving exact h order.",
        " */",
        "#ifndef T64_LIFE_APPLY_SPARSE2_H",
        "#define T64_LIFE_APPLY_SPARSE2_H",
        "#include <stdint.h>",
        "#ifndef LIFE_APPLY_FUSED_BLEND",
        "#define LIFE_APPLY_FUSED_BLEND 0",
        "#endif",
        "#if !LIFE_APPLY_FAST",
        "#error \"life_apply_sparse2 requires LIFE_APPLY_FAST scaled weights\"",
        "#endif",
        "#include \"life_apply_thresh.h\"",
        "#if !LIFE_APPLY_FUSED_BLEND",
        "static inline void life_apply_sparse2(const int32_t *hb,float neural[LIFE_C]){",
        "    float a0=life_b2[0],a1=life_b2[1],a2=life_b2[2],a3=life_b2[3];",
        "    float a4=life_b2[4],a5=life_b2[5],a6=life_b2[6],a7=life_b2[7];",
        "    const float *w_all=&life_w2_scaled[0][0];",
        "    const float *b_all=&life_b1[0];",
        "    float scale_=LIFE_S1/128.f;",
        "#ifdef __mips__",
        "    __asm__ __volatile__(\"\" : \"+r\"(w_all), \"+r\"(b_all), \"+f\"(scale_));",
        "#endif",
    ]
    for h, row in enumerate(w2):
        _emit_row_asm(lines, h, row, fused=False)
    lines += [
        "    neural[0]=a0*.2f;neural[1]=a1*.2f;neural[2]=a2*.2f;neural[3]=a3*.2f;",
        "    neural[4]=a4*.2f;neural[5]=a5*.2f;neural[6]=a6*.2f;neural[7]=a7*.2f;",
        "}",
        "#else",
        "/* Fused apply+bound+blend: writes final dst[0..7] directly. Exact",
        " * expression order and float bits match the separate sparse apply plus",
        " * blend loop; equal-weight products within each row are reused. */",
        "static inline void life_apply_sparse2_blend(const int32_t *hb,",
        "        const float *s,float *dst,float mix,float keep){",
        "    float a0=life_b2[0],a1=life_b2[1],a2=life_b2[2],a3=life_b2[3];",
        "    float a4=life_b2[4],a5=life_b2[5],a6=life_b2[6],a7=life_b2[7];",
        "    const float *w_all=&life_w2_scaled[0][0];",
        "    const float *b_all=&life_b1[0];",
        "    float scale_=LIFE_S1/128.f;",
        "#ifdef __mips__",
        "    __asm__ __volatile__(\"\" : \"+r\"(w_all), \"+r\"(b_all), \"+f\"(scale_));",
        "#endif",
    ]
    for h, row in enumerate(w2):
        _emit_row_asm(lines, h, row, fused=True)
    for c in range(8):
        lines += [
            "    {",
            f"        float n_=a{c}*.2f;",
            "        float m_=(n_!=0.f)?mix:0.f;",
            f"        dst[{c}]=bound(s[{c}]+m_*n_+keep*dst[{c}]);",
            "    }",
        ]
    lines += [
        "}",
        "#endif",
        "#endif",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Standalone MIPS batch apply generator (opt-in LIFE_APPLY_ASM / V31_APPLY_ASM)
# ---------------------------------------------------------------------------
# The C path above is the host/fallback oracle.  The generated kernel below
# executes all 256 neural cells in one call, keeps the 19 most frequent scaled
# weights in caller-saved/callee-saved FPRs across the batch, and writes the
# fused blend plus the snapshot bytes in the same pass.  It preserves the
# checked build's exact float operation order and VR4300 multiply-erratum
# adjacency rule.  Timing models are SIM-UNVALIDATED until physical A/B.

ASM_HOT_COUNT = 19
ASM_TEMPS = [9, 10, 12]
ASM_F_V = 8
ASM_F_SCALE = 11
ASM_CELLS = 256


def _f32(x: float) -> float:
    return struct.unpack(">f", struct.pack(">f", x))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack(">I", struct.pack(">f", x))[0]


def _float_nums(text: str) -> list[float]:
    pat = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    return [float(x) for x in re.findall(pat, text)]


def load_asm_tables_legacy(w2: list[list[int]]) -> dict:
    weights_text = (HERE / "weights.h").read_text()
    b1m = re.search(r"life_b1\[40\]\s*=\s*\{(.*?)\};", weights_text, re.S)
    b2m = re.search(r"life_b2\[8\]\s*=\s*\{(.*?)\};", weights_text, re.S)
    if not b1m or not b2m:
        raise ValueError("life_b1/life_b2 not found")
    b1 = _float_nums(b1m.group(1))
    b2 = _float_nums(b2m.group(1))
    if len(b1) != 40 or len(b2) != 8:
        raise ValueError("unexpected bias lengths")
    scaled_text = (HERE / "life_w2_scaled.h").read_text()
    sm = re.search(r"life_w2_scaled\[LIFE_H\]\[LIFE_C\]\s*=\s*\{(.*?)\n\};", scaled_text, re.S)
    if not sm:
        raise ValueError("life_w2_scaled not found")
    w2s = []
    for rowtxt in re.findall(r"\{([^{}]+)\}", sm.group(1)):
        vals = _float_nums(rowtxt)
        if len(vals) != 8:
            raise ValueError("scaled row length")
        w2s.append(vals)
    if len(w2s) != 40:
        raise ValueError("scaled row count")
    s1m = re.search(r"#define\s+LIFE_S1\s+([-+0-9.eE]+)f", weights_text)
    if not s1m:
        raise ValueError("LIFE_S1 missing")
    scale = _f32(_f32(float(s1m.group(1))) / _f32(128.0))

    # Map each integer weight used by life_w2 to its exact scaled float bits.
    weight_bits: dict[int, int] = {}
    for h, row in enumerate(w2):
        for c, w in enumerate(row):
            if not w:
                continue
            bits = _f32_bits(w2s[h][c])
            if w in weight_bits and weight_bits[w] != bits:
                raise ValueError(f"scaled bits differ for integer weight {w}")
            weight_bits[w] = bits
    if len(weight_bits) != 58:
        raise ValueError(f"expected 58 unique nonzero weights, got {len(weight_bits)}")

    freq: dict[int, int] = {}
    for row in w2:
        for w in set(x for x in row if x):
            freq[w] = freq.get(w, 0) + 1
    ordered = [w for w, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))]
    hot_weights = ordered[:ASM_HOT_COUNT]
    woff = {w: 4 * i for i, w in enumerate(ordered)}

    constants = {
        "dot2": _f32_bits(0.2),
        "one25": _f32_bits(1.25),
        "scale": _f32_bits(scale),
        "c255": _f32_bits(255.0),
        "c168": _f32_bits(168.0),
        "c60": _f32_bits(60.0),
        "c32": _f32_bits(32.0),
        "c28": _f32_bits(28.0),
        "one": _f32_bits(1.0),
    }
    off_b2 = 0
    off_b1 = 32
    off_w = off_b1 + 160
    off_const = off_w + 4 * len(ordered)
    const_order = ["dot2", "one25", "scale", "c255", "c168", "c60", "c32", "c28", "one"]
    coff = {name: off_const + 4 * i for i, name in enumerate(const_order)}
    # Available FPRs for hot weights: all registers not used by accumulators,
    # v, scale or the three row temps.
    used = set(range(0, 8)) | {ASM_F_V, ASM_F_SCALE} | set(ASM_TEMPS)
    free_fprs = [i for i in range(32) if i not in used]
    if len(free_fprs) < ASM_HOT_COUNT:
        raise ValueError("not enough FPRs for hot weights")
    hot_reg = {w: free_fprs[i] for i, w in enumerate(hot_weights)}
    return {
        "b1_bits": [_f32_bits(x) for x in b1],
        "b2_bits": [_f32_bits(x) for x in b2],
        "weight_bits": weight_bits,
        "ordered_weights": ordered,
        "woff": woff,
        "hot_weights": hot_weights,
        "hot_reg": hot_reg,
        "constants": constants,
        "offsets": {
            "b2": off_b2, "b1": off_b1, "w": off_w,
            "const": coff,
        },
        "table_bytes": off_const + 4 * len(const_order),
    }


def _emit_word(lines: list[str], bits: int) -> None:
    lines.append(f"    .word 0x{bits:08x}")


def _schedule_row_asm_standalone(h: int, row: list[int], tables: dict,
                                 acc_reg: str = "t1") -> list[str]:
    """Greedy exact-hazard scheduler for one active hidden row (standalone)."""
    woff = tables["woff"]
    hot_reg = tables["hot_reg"]
    offs = tables["offsets"]
    b1_off = offs["b1"]

    groups: dict[int, list[int]] = {}
    order: list[int] = []
    for c, w in enumerate(row):
        if w:
            if w not in groups:
                groups[w] = []
                order.append(w)
            groups[w].append(c)
    gs = []
    for w in order:
        gs.append({"w": w, "chans": list(groups[w]), "hot": w in hot_reg,
                   "state": "new", "temp": None, "adds": list(groups[w])})
    free_temps = list(ASM_TEMPS)
    bias_state = "need"
    bias_temp = None
    v_state = "mtc1"
    prev_fp_dest = None
    prev_load_f = None
    prev_mul = False
    out: list[str] = []

    def f(r: int) -> str:
        return f"$f{r}"

    while True:
        if (v_state == "done" and bias_state == "done"
                and all(g["state"] == "done" for g in gs)):
            break
        cands = []
        if v_state == "mtc1":
            cands.append(("mtc1",))
        elif v_state == "cvt":
            cands.append(("cvt",))
        elif v_state == "mul_scale":
            cands.append(("mul_scale",))
        elif v_state == "add_bias" and bias_state == "loaded":
            cands.append(("add_bias",))
        if bias_state == "need" and free_temps:
            cands.append(("load_bias",))
        for gi, g in enumerate(gs):
            if g["state"] == "new":
                if g["hot"]:
                    if v_state == "done" and free_temps:
                        cands.append(("mul_hot", gi))
                else:
                    if free_temps:
                        cands.append(("load_w", gi))
            elif g["state"] == "wloaded":
                if v_state == "done":
                    cands.append(("mul_mem", gi))
            elif g["state"] == "mulpending":
                for ci in range(len(g["adds"])):
                    cands.append(("add", gi, ci))
        if not cands:
            raise RuntimeError(f"row {h} scheduler stalled")
        best = None
        bestkey = None
        bestinfo = None
        for cand in cands:
            kind = cand[0]
            reads: set[int] = set()
            writes = None
            is_mul = False
            is_fp = False
            is_load = False
            base = 1
            alloc_temp = None
            text = ""
            if kind == "mtc1":
                text = f"    mtc1 ${acc_reg},{f(ASM_F_V)}"
                writes = ASM_F_V
            elif kind == "cvt":
                base = 5
                reads = {ASM_F_V}
                writes = ASM_F_V
                is_fp = True
                text = f"    cvt.s.w {f(ASM_F_V)},{f(ASM_F_V)}"
            elif kind == "mul_scale":
                base = 5
                reads = {ASM_F_V, ASM_F_SCALE}
                writes = ASM_F_V
                is_fp = True
                is_mul = True
                text = f"    mul.s {f(ASM_F_V)},{f(ASM_F_V)},{f(ASM_F_SCALE)}"
            elif kind == "add_bias":
                base = 3
                reads = {ASM_F_V, bias_temp}
                writes = ASM_F_V
                is_fp = True
                text = f"    add.s {f(ASM_F_V)},{f(ASM_F_V)},{f(bias_temp)}"
            elif kind == "load_bias":
                is_load = True
                alloc_temp = free_temps[0]
                writes = alloc_temp
                text = f"    lwc1 {f(alloc_temp)},{b1_off + 4 * h}($s6)"
            elif kind == "load_w":
                g = gs[cand[1]]
                is_load = True
                alloc_temp = free_temps[0]
                writes = alloc_temp
                text = f"    lwc1 {f(alloc_temp)},{offs['w'] + woff[g['w']]}($s6)"
            elif kind == "mul_hot":
                g = gs[cand[1]]
                base = 5
                alloc_temp = free_temps[0]
                writes = alloc_temp
                reads = {ASM_F_V, hot_reg[g["w"]]}
                is_fp = True
                is_mul = True
                text = f"    mul.s {f(alloc_temp)},{f(ASM_F_V)},{f(hot_reg[g['w']])}"
            elif kind == "mul_mem":
                g = gs[cand[1]]
                t = g["temp"]
                base = 5
                writes = t
                reads = {ASM_F_V, t}
                is_fp = True
                is_mul = True
                text = f"    mul.s {f(t)},{f(ASM_F_V)},{f(t)}"
            elif kind == "add":
                g = gs[cand[1]]
                c = g["adds"][cand[2]]
                t = g["temp"]
                base = 3
                reads = {c, t}
                writes = c
                is_fp = True
                text = f"    add.s {f(c)},{f(c)},{f(t)}"
            else:
                raise AssertionError(kind)
            pen = 0
            if is_fp and prev_fp_dest is not None and prev_fp_dest in reads:
                pen += 1
            if prev_load_f is not None and prev_load_f in reads:
                pen += 1
            if is_mul and prev_mul:
                continue
            if kind in ("mtc1", "cvt", "mul_scale", "add_bias"):
                cat = 0
            elif kind in ("mul_hot", "mul_mem"):
                cat = 1
            elif kind == "add":
                cat = 2
            elif kind == "load_bias":
                cat = 3
            elif kind == "load_w":
                cat = 4
            else:
                cat = 5
            key = (pen, 0 if (is_fp or kind == "mtc1") else 1, cat)
            if bestkey is None or key < bestkey:
                bestkey = key
                best = cand
                bestinfo = (pen, base, is_fp, is_load, writes, is_mul,
                            alloc_temp, text)
        if best is None:
            raise RuntimeError(f"row {h} scheduler has no non-adjacent mul candidate")
        cand = best
        pen, base, is_fp, is_load, writes, is_mul, alloc_temp, text = bestinfo
        kind = cand[0]
        out.append(text)
        if is_fp:
            prev_fp_dest = writes
        else:
            prev_fp_dest = None
        if is_load:
            prev_load_f = writes
        else:
            prev_load_f = None
        prev_mul = is_mul
        if kind == "mtc1":
            v_state = "cvt"
        elif kind == "cvt":
            v_state = "mul_scale"
        elif kind == "mul_scale":
            v_state = "add_bias"
        elif kind == "add_bias":
            v_state = "done"
            free_temps.append(bias_temp)
            bias_temp = None
            bias_state = "done"
        elif kind == "load_bias":
            bias_temp = alloc_temp
            free_temps.remove(alloc_temp)
            bias_state = "loaded"
        elif kind == "load_w":
            g = gs[cand[1]]
            g["temp"] = alloc_temp
            g["state"] = "wloaded"
            free_temps.remove(alloc_temp)
        elif kind == "mul_hot":
            g = gs[cand[1]]
            g["temp"] = alloc_temp
            g["state"] = "mulpending"
            free_temps.remove(alloc_temp)
        elif kind == "mul_mem":
            gs[cand[1]]["state"] = "mulpending"
        elif kind == "add":
            g = gs[cand[1]]
            g["adds"].pop(cand[2])
            if not g["adds"]:
                g["state"] = "done"
                free_temps.append(g["temp"])
                g["temp"] = None
    return out


def generate_asm_legacy(w2: list[list[int]], thresholds: list[int]) -> str:
    tables = load_asm_tables(w2)
    offs = tables["offsets"]
    coff = offs["const"]
    lines: list[str] = [
        "/* Generated by gen_apply_sparse2.py; do not hand-edit.",
        " * Standalone MIPS VR4300 256-cell fused apply+blend+snapshot batch kernel.",
        " * Float tables are exact big-endian IEEE-754 single bits parsed from the",
        " * C source literals; no adjacent FP multiplies are emitted. */",
        "    .module fp=64",
        "    .module oddspreg",
        "    .module arch=vr4300",
        "    .set noreorder",
        "",
        '    .section .text.life_apply_sparse2_batch,"ax",@progbits',
        "    .balign 128",
        "    .type life_apply_asm_tables,@object",
        "life_apply_asm_tables:",
    ]
    # Fixed table layout: b2[8], b1[40], scaled weights ordered by frequency,
    # then all scalar constants.  Keep the exact float bit patterns.
    for bits in tables["b2_bits"]:
        _emit_word(lines, bits)
    for bits in tables["b1_bits"]:
        _emit_word(lines, bits)
    for w in tables["ordered_weights"]:
        _emit_word(lines, tables["weight_bits"][w])
    for name in ["dot2", "one25", "scale", "c255", "c168", "c60", "c32", "c28", "one"]:
        _emit_word(lines, tables["constants"][name])
    lines += [
        "    .size life_apply_asm_tables, .-life_apply_asm_tables",
        "",
        "    .balign 32",
        "    .globl life_apply_sparse2_batch",
        "    .type life_apply_sparse2_batch,@function",
        "life_apply_sparse2_batch:",
        "    addiu $sp,$sp,-160",
        "    sd $s0,0($sp)",
        "    sd $s1,8($sp)",
        "    sd $s2,16($sp)",
        "    sd $s3,24($sp)",
        "    sd $s4,32($sp)",
        "    sd $s5,40($sp)",
        "    sd $s6,48($sp)",
        "    sd $s7,56($sp)",
        "    sdc1 $f20,64($sp)",
        "    sdc1 $f21,72($sp)",
        "    sdc1 $f22,80($sp)",
        "    sdc1 $f23,88($sp)",
        "    sdc1 $f24,96($sp)",
        "    sdc1 $f25,104($sp)",
        "    sdc1 $f26,112($sp)",
        "    sdc1 $f27,120($sp)",
        "    sdc1 $f28,128($sp)",
        "    sdc1 $f29,136($sp)",
        "    sdc1 $f30,144($sp)",
        "    sdc1 $f31,152($sp)",
        "    or $s0,$a0,$zero",
        "    or $s1,$a1,$zero",
        "    or $s2,$a2,$zero",
        "    lw $s3,8($a3)",
        "    lw $s4,12($a3)",
        "    lw $s5,16($a3)",
        "    lui $s6,%hi(life_apply_asm_tables)",
        "    addiu $s6,$s6,%lo(life_apply_asm_tables)",
        "    addiu $s7,$zero,256",
    ]
    # Load the hot weights once per batch, in hot-register order.
    for w in tables["hot_weights"]:
        reg = tables["hot_reg"][w]
        off = offs["w"] + tables["woff"][w]
        lines.append(f"    lwc1 $f{reg},{off}($s6)")
    lines += ["Lcell_loop:"]
    # Load scale/accumulators, then preload row-0 high word.
    lines += [
        "    lw $t1,0($s0)",
        "    lw $t0,4($s0)",
        f"    lwc1 ${ASM_F_SCALE},{coff['scale']}($s6)",
        "    lwc1 $f0,0($s6)",
        "    lwc1 $f1,4($s6)",
        "    lwc1 $f2,8($s6)",
        "    lwc1 $f3,12($s6)",
        "    lwc1 $f4,16($s6)",
        "    lwc1 $f5,20($s6)",
        "    lwc1 $f6,24($s6)",
        "    lwc1 $f7,28($s6)",
    ]
    acc_regs = ("t1", "t0", "t2")
    for h, row in enumerate(w2):
        cur = acc_regs[h % 3]
        free = acc_regs[(h + 2) % 3]
        lines += [
            f"    slti $t3,${cur},{thresholds[h]}",
            f"    bne $t3,$zero,Lskip_{h}",
        ]
        if h + 2 < 40:
            lines.append(f"    lw ${free},{4 * (h + 2)}($s0)")
        else:
            lines.append("    nop")
        lines += _schedule_row_asm_standalone(h, row, tables, cur)
        lines.append(f"Lskip_{h}:")
    # Epilogue: constants, fused blend per channel, exact clamp semantics.
    lines += [
        f"    lwc1 $f8,{coff['dot2']}($s6)",
        "    lwc1 $f9,4($a3)",
        f"    lwc1 $f10,{coff['one25']}($s6)",
        "    lwc1 $f12,0($a3)",
    ]
    for c in range(8):
        lines += [
            "    mtc1 $zero,$f11",
            f"    mul.s $f{c},$f{c},$f8",
            f"    c.eq.s $f{c},$f11",
            f"    bc1fl Lmix_{c}",
            f"    mul.s $f{c},$f{c},$f12",
            f"Lmix_{c}:",
            f"    lwc1 $f11,{4 * c}($s1)",
            f"    add.s $f{c},$f{c},$f11",
            f"    lwc1 $f11,{4 * c}($s2)",
            "    mul.s $f11,$f9,$f11",
            f"    add.s $f{c},$f{c},$f11",
            "    mtc1 $zero,$f11",
            f"    c.le.s $f{c},$f10",
            f"    bc1fl Lhi_{c}",
            f"    mov.s $f{c},$f10",
            f"Lhi_{c}:",
            f"    c.le.s $f11,$f{c}",
            f"    bc1fl Llo_{c}",
            f"    mov.s $f{c},$f11",
            f"Llo_{c}:",
            f"    swc1 $f{c},{4 * c}($s2)",
        ]
    # Fused snapshot for this neural cell (matches b7 compiled sequence for
    # finite bound() outputs: if v1 > 1 then driver=255 else trunc(v1*255);
    # q = ((168*v1 + 28) + 60*v2) + 32*v6; if q > 255 then light=255 else trunc(q).
    lines += [
        f"    lwc1 $f3,{coff['c255']}($s6)",
        f"    lwc1 $f4,{coff['one']}($s6)",
        f"    lwc1 $f5,{coff['c168']}($s6)",
        f"    lwc1 $f7,{coff['c60']}($s6)",
        f"    lwc1 $f0,{coff['c32']}($s6)",
        f"    lwc1 $f8,{coff['c28']}($s6)",
        "    c.lt.s $f4,$f1",
        "    addiu $t0,$zero,255",
        "    bc1t Ldrv_done",
        "    swc1 $f1,0($s5)",
        "    mul.s $f4,$f1,$f3",
        "    trunc.w.s $f4,$f4",
        "    mfc1 $t0,$f4",
        "Ldrv_done:",
        "    sb $t0,0($s3)",
        "    mul.s $f9,$f1,$f5",
        "    add.s $f9,$f9,$f8",
        "    mul.s $f10,$f2,$f7",
        "    add.s $f9,$f9,$f10",
        "    mul.s $f0,$f6,$f0",
        "    add.s $f9,$f9,$f0",
        "    c.lt.s $f3,$f9",
        "    addiu $t1,$zero,255",
        "    bc1t Llt_done",
        "    nop",
        "    trunc.w.s $f9,$f9",
        "    mfc1 $t1,$f9",
        "Llt_done:",
        "    sb $t1,0($s4)",
        "    addiu $s0,$s0,160",
        "    addiu $s1,$s1,128",
        "    addiu $s2,$s2,128",
        "    addiu $s3,$s3,4",
        "    addiu $s4,$s4,4",
        "    addiu $s7,$s7,-1",
        "    bne $s7,$zero,Lcell_loop",
        "    addiu $s5,$s5,16",
        "    ld $s0,0($sp)",
        "    ld $s1,8($sp)",
        "    ld $s2,16($sp)",
        "    ld $s3,24($sp)",
        "    ld $s4,32($sp)",
        "    ld $s5,40($sp)",
        "    ld $s6,48($sp)",
        "    ld $s7,56($sp)",
        "    ldc1 $f20,64($sp)",
        "    ldc1 $f21,72($sp)",
        "    ldc1 $f22,80($sp)",
        "    ldc1 $f23,88($sp)",
        "    ldc1 $f24,96($sp)",
        "    ldc1 $f25,104($sp)",
        "    ldc1 $f26,112($sp)",
        "    ldc1 $f27,120($sp)",
        "    ldc1 $f28,128($sp)",
        "    ldc1 $f29,136($sp)",
        "    ldc1 $f30,144($sp)",
        "    ldc1 $f31,152($sp)",
        "    addiu $sp,$sp,160",
        "    jr $ra",
        "    nop",
        "    .size life_apply_sparse2_batch,.-life_apply_sparse2_batch",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Optimized standalone batch generator v2: exact-DP row schedules, persistent
# constants/params, branch-scheduled epilogue, straight-line snapshots.
# ---------------------------------------------------------------------------

ASM_V2_HOT = [-9, -6, -5, -3, -2, -1, 2, 3, 4, 5, 6, 7, 8, 9]
ASM_V2_ACC = [0, 1, 2, 3, 4, 5, 6, 7]
ASM_V2_F_V = 8
ASM_V2_F_TEMPS = [9, 10, 11]
ASM_V2_CONST_ORDER = ["dot2", "one25", "scale", "c255", "c168", "c60", "c32", "c28", "one"]


def load_asm_tables(w2: list[list[int]]) -> dict:
    weights_text = (HERE / "weights.h").read_text()
    b1m = re.search(r"life_b1\[40\]\s*=\s*\{(.*?)\};", weights_text, re.S)
    b2m = re.search(r"life_b2\[8\]\s*=\s*\{(.*?)\};", weights_text, re.S)
    if not b1m or not b2m:
        raise ValueError("life_b1/life_b2 not found")
    b1 = _float_nums(b1m.group(1))
    b2 = _float_nums(b2m.group(1))
    if len(b1) != 40 or len(b2) != 8:
        raise ValueError("unexpected bias lengths")
    scaled_text = (HERE / "life_w2_scaled.h").read_text()
    sm = re.search(r"life_w2_scaled\[LIFE_H\]\[LIFE_C\]\s*=\s*\{(.*?)\n\};", scaled_text, re.S)
    if not sm:
        raise ValueError("life_w2_scaled not found")
    w2s = []
    for rowtxt in re.findall(r"\{([^{}]+)\}", sm.group(1)):
        vals = _float_nums(rowtxt)
        if len(vals) != 8:
            raise ValueError("scaled row length")
        w2s.append(vals)
    if len(w2s) != 40:
        raise ValueError("scaled row count")
    s1m = re.search(r"#define\s+LIFE_S1\s+([-+0-9.eE]+)f", weights_text)
    if not s1m:
        raise ValueError("LIFE_S1 missing")
    scale = _f32(_f32(float(s1m.group(1))) / _f32(128.0))

    weight_bits: dict[int, int] = {}
    for h, row in enumerate(w2):
        for c, w in enumerate(row):
            if not w:
                continue
            bits = _f32_bits(w2s[h][c])
            if w in weight_bits and weight_bits[w] != bits:
                raise ValueError(f"scaled bits differ for integer weight {w}")
            weight_bits[w] = bits
    if len(weight_bits) != 58:
        raise ValueError(f"expected 58 unique nonzero weights, got {len(weight_bits)}")

    freq: dict[int, int] = {}
    for row in w2:
        for w in set(x for x in row if x):
            freq[w] = freq.get(w, 0) + 1
    ordered = [w for w, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))]
    hot_weights = list(ASM_V2_HOT)
    if any(w not in weight_bits for w in hot_weights):
        raise ValueError("hot weight not present in life_w2")
    hot_set = set(hot_weights)
    nonhot = [w for w in ordered if w not in hot_set]
    table_weights = nonhot + hot_weights

    constants = {
        "dot2": _f32_bits(0.2),
        "one25": _f32_bits(1.25),
        "scale": _f32_bits(scale),
        "c255": _f32_bits(255.0),
        "c168": _f32_bits(168.0),
        "c60": _f32_bits(60.0),
        "c32": _f32_bits(32.0),
        "c28": _f32_bits(28.0),
        "one": _f32_bits(1.0),
    }
    off_b2 = 0
    off_b1 = 32
    off_w = 192
    off_const = off_w + 4 * len(table_weights)
    woff = {w: 4 * i for i, w in enumerate(table_weights)}
    const_order = ["dot2", "one25", "scale", "c255", "c168", "c60", "c32", "c28", "one"]
    coff = {name: off_const + 4 * i for i, name in enumerate(const_order)}
    persist_order = ["scale", "dot2", "one25", "c255"]
    persist_reg = {name: 12 + i for i, name in enumerate(persist_order)}
    param_reg = {"mix": 16, "keep": 17}
    hot_reg = {w: 18 + i for i, w in enumerate(hot_weights)}
    return {
        "b1_bits": [_f32_bits(x) for x in b1],
        "b2_bits": [_f32_bits(x) for x in b2],
        "weight_bits": weight_bits,
        "ordered_weights": ordered,
        "table_weights": table_weights,
        "nonhot_weights": nonhot,
        "hot_weights": hot_weights,
        "woff": woff,
        "hot_reg": hot_reg,
        "persist_const_reg": persist_reg,
        "param_const_reg": param_reg,
        "gpr_const_reg": {"c168": "t4", "c60": "t5", "c32": "t6", "c28": "t7"},
        "constants": constants,
        "offsets": {"b2": off_b2, "b1": off_b1, "w": off_w, "const": coff},
        "table_bytes": off_const + 4 * len(const_order),
    }


def _row_groups(row: list[int]) -> list[tuple[int, tuple[int, ...]]]:
    groups: dict[int, list[int]] = {}
    order: list[int] = []
    for c, w in enumerate(row):
        if w:
            if w not in groups:
                groups[w] = []
                order.append(w)
            groups[w].append(c)
    return [(w, tuple(groups[w])) for w in order]


def _solve_row_ops(row: list[int], hot_set: set[int], T: int = 3) -> list[tuple]:
    """Exact-hazard row schedule (Dijkstra) matching the VR4300 timing model."""
    groups = _row_groups(row)
    k = len(groups)
    hot = [w in hot_set for w, _ in groups]
    chans = [ch for _, ch in groups]
    start = (0, 0, tuple((0, sum(1 << c for c in ch)) for ch in chans), 0, 0, -1, False)
    dist = {start: 0}
    parent: dict[tuple, tuple[tuple, tuple]] = {}
    heap = [(0, start)]
    goal = None
    while heap:
        pen, st = heapq.heappop(heap)
        if dist.get(st) != pen:
            continue
        v_state, bias_state, gstates, pk, pid, pl, pm = st
        if (v_state == 4 and bias_state == 2
                and all(gs == 3 and m == 0 for gs, m in gstates)):
            goal = st
            break
        active = (1 if bias_state == 1 else 0) + sum(
            1 for gs, _ in gstates if gs in (1, 2))

        def add(nst: tuple, op: tuple, addpen: int = 0) -> None:
            np = pen + addpen
            old = dist.get(nst)
            if old is None or np < old:
                dist[nst] = np
                parent[nst] = (st, op)
                heapq.heappush(heap, (np, nst))

        if v_state == 0:
            add((1, bias_state, gstates, 0, 0, -1, False), ("mtc1",))
        elif v_state == 1:
            add((2, bias_state, gstates, 1, 0, -1, False), ("cvt",),
                1 if pk == 1 else 0)
        elif v_state == 2:
            if not pm:
                add((3, bias_state, gstates, 1, 0, -1, True), ("mul_scale",),
                    1 if pk == 1 else 0)
        elif v_state == 3 and bias_state == 1:
            p = (1 if pk == 1 else 0) + (1 if pl == 1000 else 0)
            add((4, 2, gstates, 1, 0, -1, False), ("add_bias",), p)
        if bias_state == 0 and active < T:
            add((v_state, 1, gstates, 0, 0, 1000, False), ("load_bias",))
        for gi in range(k):
            gs, m = gstates[gi]
            if gs == 0:
                if hot[gi]:
                    if v_state == 4 and active < T and not pm:
                        ng = list(gstates)
                        ng[gi] = (2, m)
                        add((v_state, bias_state, tuple(ng), 2, gi, -1, True),
                            ("mul_hot", gi), 1 if pk == 1 else 0)
                else:
                    if active < T:
                        ng = list(gstates)
                        ng[gi] = (1, m)
                        add((v_state, bias_state, tuple(ng), 0, 0, gi, False),
                            ("load_w", gi))
            elif gs == 1:
                if v_state == 4 and not pm:
                    p = (1 if (pk == 1 or (pk == 2 and pid == gi)) else 0)
                    p += 1 if pl == gi else 0
                    ng = list(gstates)
                    ng[gi] = (2, m)
                    add((v_state, bias_state, tuple(ng), 2, gi, -1, True),
                        ("mul_mem", gi), p)
            elif gs == 2:
                mm = m
                while mm:
                    bit = mm & -mm
                    c = bit.bit_length() - 1
                    mm -= bit
                    p = 1 if ((pk == 2 and pid == gi)
                              or (pk == 4 and pid == c)) else 0
                    ng = list(gstates)
                    nm = m ^ bit
                    ng[gi] = (3 if nm == 0 else 2, nm)
                    add((v_state, bias_state, tuple(ng), 4, c, -1, False),
                        ("add", gi, c), p)
    if goal is None:
        raise RuntimeError("row scheduler failed")
    ops = []
    st = goal
    while st != start:
        pst, op = parent[st]
        ops.append(op)
        st = pst
    ops.reverse()
    return ops


def _emit_row_body_v2(h: int, row: list[int], tables: dict,
                      acc_reg: str = "t1") -> list[str]:
    woff = tables["woff"]
    offs = tables["offsets"]
    hot_reg = tables["hot_reg"]
    scale_reg = tables["persist_const_reg"]["scale"]
    groups = _row_groups(row)
    chans = [ch for _, ch in groups]
    rem = [len(ch) for ch in chans]
    gtemp: list[int | None] = [None] * len(groups)
    bias_temp = None
    free = list(ASM_V2_F_TEMPS)
    ops = _solve_row_ops(row, set(hot_reg), T=3)
    lines: list[str] = []

    def alloc() -> int:
        if not free:
            raise RuntimeError(f"row {h} temp overflow")
        return free.pop(0)

    for op in ops:
        kind = op[0]
        if kind == "mtc1":
            lines.append(f"    mtc1 ${acc_reg},$f{ASM_V2_F_V}")
        elif kind == "cvt":
            lines.append(f"    cvt.s.w $f{ASM_V2_F_V},$f{ASM_V2_F_V}")
        elif kind == "mul_scale":
            lines.append(f"    mul.s $f{ASM_V2_F_V},$f{ASM_V2_F_V},$f{scale_reg}")
        elif kind == "add_bias":
            lines.append(f"    add.s $f{ASM_V2_F_V},$f{ASM_V2_F_V},$f{bias_temp}")
            free.append(bias_temp)
            bias_temp = None
        elif kind == "load_bias":
            t = alloc()
            bias_temp = t
            lines.append(f"    lwc1 $f{t},{offs['b1'] + 4 * h}($s6)")
        elif kind == "load_w":
            gi = op[1]
            w = groups[gi][0]
            t = alloc()
            gtemp[gi] = t
            lines.append(f"    lwc1 $f{t},{offs['w'] + woff[w]}($s6)")
        elif kind == "mul_hot":
            gi = op[1]
            w = groups[gi][0]
            t = alloc()
            gtemp[gi] = t
            lines.append(f"    mul.s $f{t},$f{ASM_V2_F_V},$f{hot_reg[w]}")
        elif kind == "mul_mem":
            gi = op[1]
            t = gtemp[gi]
            lines.append(f"    mul.s $f{t},$f{ASM_V2_F_V},$f{t}")
        elif kind == "add":
            gi, c = op[1], op[2]
            t = gtemp[gi]
            lines.append(f"    add.s $f{c},$f{c},$f{t}")
            rem[gi] -= 1
            if rem[gi] == 0:
                free.append(t)
                gtemp[gi] = None
        else:
            raise AssertionError(kind)
    if sorted(free) != sorted(ASM_V2_F_TEMPS):
        raise RuntimeError(f"row {h} temp leak: {free}")
    return lines


def _emit_epilogue_v2(tables: dict) -> list[str]:
    consts = tables["persist_const_reg"]
    params = tables["param_const_reg"]
    dot_reg = consts["dot2"]
    one25_reg = consts["one25"]
    mix_reg = params["mix"]
    keep_reg = params["keep"]
    # f0..f7 are accumulators, f8/f9/f10 scratch, f11 holds +0.0.
    lines = ["    mtc1 $zero,$f11"]
    free_temps = [8, 9, 10]
    acc_stage = [0] * 8   # 0 dot2,1 mix,2 add_src,3 add_keep,4 upper,5 lower,6 store,7 done
    src_state = [0] * 8   # 0 not loaded,1 loaded,2 consumed
    dst_state = [0] * 8   # 0 not loaded,1 loaded,2 multiplied,3 consumed
    src_tmp: list[int | None] = [None] * 8
    dst_tmp: list[int | None] = [None] * 8
    prev_fp = None
    prev_load = None
    prev_mul = False

    def add_cand(cands: list, kind: str, c: int, reads: set[int],
                 priority: int, is_mul: bool = False) -> None:
        pen = 0
        if prev_fp is not None and prev_fp in reads:
            pen += 1
        if prev_load is not None and prev_load in reads:
            pen += 1
        if is_mul and prev_mul:
            return
        cands.append((pen, -priority, c, kind))

    while any(s != 7 for s in acc_stage):
        cands: list[tuple[int, int, int, str]] = []
        for c in range(8):
            st = acc_stage[c]
            basep = 10 * st
            if st == 0:
                add_cand(cands, "dot2", c, {c}, basep + 10, True)
            elif st == 1:
                add_cand(cands, "mix", c, {c}, basep + 10, True)
            elif st == 2:
                if src_state[c] == 1:
                    tmp = src_tmp[c]
                    add_cand(cands, "add_src", c, {c, tmp}, basep + 10)
            elif st == 3:
                if dst_state[c] == 1:
                    tmp = dst_tmp[c]
                    add_cand(cands, "mul_keep", c, {tmp}, basep + 10, True)
                elif dst_state[c] == 2:
                    tmp = dst_tmp[c]
                    add_cand(cands, "add_keep", c, {c, tmp}, basep + 10)
            elif st == 4:
                add_cand(cands, "upper", c, {c, one25_reg}, basep + 10)
            elif st == 5:
                add_cand(cands, "lower", c, {c, 11}, basep + 10)
            elif st == 6:
                # Keep stores pending as universal hazard fillers for the
                # tail of other channels; they only finish the cell.
                add_cand(cands, "store", c, {c}, 1)
            if src_state[c] == 0 and free_temps:
                add_cand(cands, "load_src", c, set(), basep + 7)
            if dst_state[c] == 0 and free_temps:
                add_cand(cands, "load_dst", c, set(), basep + 6)
        if not cands:
            # All available candidates were adjacent muls or blocked on temps.
            # A nop is erratum-safe and clears the hazard state.
            lines.append("    nop")
            prev_fp = None
            prev_load = None
            prev_mul = False
            continue
        cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        pen, _, c, kind = cands[0]
        if kind == "load_src":
            t = free_temps.pop(0)
            src_tmp[c] = t
            src_state[c] = 1
            lines.append(f"    lwc1 $f{t},{4 * c}($s1)")
            prev_fp = None
            prev_load = t
            prev_mul = False
        elif kind == "load_dst":
            t = free_temps.pop(0)
            dst_tmp[c] = t
            dst_state[c] = 1
            lines.append(f"    lwc1 $f{t},{4 * c}($s2)")
            prev_fp = None
            prev_load = t
            prev_mul = False
        elif kind == "dot2":
            lines.append(f"    mul.s $f{c},$f{c},$f{dot_reg}")
            acc_stage[c] = 1
            prev_fp = c
            prev_load = None
            prev_mul = True
        elif kind == "mix":
            lines.append(f"    mul.s $f{c},$f{c},$f{mix_reg}")
            acc_stage[c] = 2
            prev_fp = c
            prev_load = None
            prev_mul = True
        elif kind == "add_src":
            t = src_tmp[c]
            lines.append(f"    add.s $f{c},$f{c},$f{t}")
            free_temps.append(t)
            src_tmp[c] = None
            src_state[c] = 2
            acc_stage[c] = 3
            prev_fp = c
            prev_load = None
            prev_mul = False
        elif kind == "mul_keep":
            t = dst_tmp[c]
            lines.append(f"    mul.s $f{t},$f{t},$f{keep_reg}")
            dst_state[c] = 2
            prev_fp = t
            prev_load = None
            prev_mul = True
        elif kind == "add_keep":
            t = dst_tmp[c]
            lines.append(f"    add.s $f{c},$f{c},$f{t}")
            free_temps.append(t)
            dst_tmp[c] = None
            dst_state[c] = 3
            acc_stage[c] = 4
            prev_fp = c
            prev_load = None
            prev_mul = False
        elif kind in ("upper", "lower"):
            label = f"Lepi_{kind}_{c}"
            if kind == "upper":
                lines += [
                    f"    c.le.s $f{c},$f{one25_reg}",
                    f"    bc1fl {label}",
                    f"    mov.s $f{c},$f{one25_reg}",
                    f"{label}:",
                ]
                acc_stage[c] = 5
            else:
                lines += [
                    f"    c.le.s $f11,$f{c}",
                    f"    bc1fl {label}",
                    f"    mov.s $f{c},$f11",
                    f"{label}:",
                ]
                acc_stage[c] = 6
            prev_fp = c
            prev_load = None
            prev_mul = False
        elif kind == "store":
            lines.append(f"    swc1 $f{c},{4 * c}($s2)")
            acc_stage[c] = 7
            prev_fp = None
            prev_load = None
            prev_mul = False
        else:
            raise AssertionError(kind)
    if sorted(free_temps) != [8, 9, 10]:
        raise RuntimeError(f"epilogue temp leak: {free_temps}")
    return lines


def _emit_snapshot_v2(tables: dict, *, driver_only: bool = False) -> list[str]:
    consts = tables["persist_const_reg"]
    c255_reg = consts["c255"]
    # Scratch mapping after epilogue stores: f1=v1, f2=v2, f6=v6 are live.
    F_C168, F_C60, F_C32, F_C28 = 0, 3, 4, 5
    F_QD, F_L, F_P2, F_P3 = 7, 8, 9, 10
    tasks = [
        {"id": "c168", "deps": [], "reads": set(), "kind": "mtc1",
         "emit": [f"    mtc1 $t4,$f{F_C168}"], "priority": 30},
        {"id": "c60", "deps": [], "reads": set(), "kind": "mtc1",
         "emit": [f"    mtc1 $t5,$f{F_C60}"], "priority": 30},
        {"id": "c32", "deps": [], "reads": set(), "kind": "mtc1",
         "emit": [f"    mtc1 $t6,$f{F_C32}"], "priority": 30},
        {"id": "c28", "deps": [], "reads": set(), "kind": "mtc1",
         "emit": [f"    mtc1 $t7,$f{F_C28}"], "priority": 30},
        {"id": "d_mul", "deps": [], "reads": {1, c255_reg}, "kind": "fp",
         "write": F_QD, "is_mul": True,
         "emit": [f"    mul.s $f{F_QD},$f1,$f{c255_reg}"], "priority": 100},
        {"id": "d_clamp", "deps": ["d_mul"], "reads": {F_QD, c255_reg},
         "kind": "block", "reg": F_QD,
         "emit": [f"    c.le.s $f{F_QD},$f{c255_reg}",
                  "    bc1fl Lsnap_drv_hi",
                  f"    mov.s $f{F_QD},$f{c255_reg}",
                  "Lsnap_drv_hi:"], "priority": 96},
        {"id": "d_trunc", "deps": ["d_clamp"], "reads": {F_QD}, "kind": "fp",
         "write": F_QD, "is_mul": False,
         "emit": [f"    trunc.w.s $f{F_QD},$f{F_QD}"], "priority": 88},
        {"id": "d_mfc", "deps": ["d_trunc"], "reads": {F_QD}, "kind": "mfc1",
         "emit": [f"    mfc1 $t0,$f{F_QD}"], "priority": 78},
        {"id": "d_store", "deps": ["d_mfc"], "reads": set(), "kind": "store",
         "emit": ["    sb $t0,0($s3)"], "priority": 70},
        {"id": "l_mul1", "deps": ["c168"], "reads": {1, F_C168},
         "kind": "fp", "write": F_L, "is_mul": True,
         "emit": [f"    mul.s $f{F_L},$f1,$f{F_C168}"], "priority": 92},
        {"id": "l_add28", "deps": ["l_mul1", "c28"], "reads": {F_L, F_C28},
         "kind": "fp", "write": F_L, "is_mul": False,
         "emit": [f"    add.s $f{F_L},$f{F_L},$f{F_C28}"], "priority": 80},
        {"id": "l_mul2", "deps": ["c60"], "reads": {2, F_C60}, "kind": "fp",
         "write": F_P2, "is_mul": True,
         "emit": [f"    mul.s $f{F_P2},$f2,$f{F_C60}"], "priority": 86},
        {"id": "l_addp2", "deps": ["l_add28", "l_mul2"], "reads": {F_L, F_P2},
         "kind": "fp", "write": F_L, "is_mul": False,
         "emit": [f"    add.s $f{F_L},$f{F_L},$f{F_P2}"], "priority": 70},
        {"id": "l_mul3", "deps": ["c32"], "reads": {6, F_C32}, "kind": "fp",
         "write": F_P3, "is_mul": True,
         "emit": [f"    mul.s $f{F_P3},$f6,$f{F_C32}"], "priority": 74},
        {"id": "l_addp3", "deps": ["l_addp2", "l_mul3"], "reads": {F_L, F_P3},
         "kind": "fp", "write": F_L, "is_mul": False,
         "emit": [f"    add.s $f{F_L},$f{F_L},$f{F_P3}"], "priority": 60},
        {"id": "l_clamp", "deps": ["l_addp3"], "reads": {F_L, c255_reg},
         "kind": "block", "reg": F_L,
         "emit": [f"    c.le.s $f{F_L},$f{c255_reg}",
                  "    bc1fl Lsnap_light_hi",
                  f"    mov.s $f{F_L},$f{c255_reg}",
                  "Lsnap_light_hi:"], "priority": 54},
        {"id": "l_trunc", "deps": ["l_clamp"], "reads": {F_L}, "kind": "fp",
         "write": F_L, "is_mul": False,
         "emit": [f"    trunc.w.s $f{F_L},$f{F_L}"], "priority": 46},
        {"id": "l_mfc", "deps": ["l_trunc"], "reads": {F_L}, "kind": "mfc1",
         "emit": [f"    mfc1 $t1,$f{F_L}"], "priority": 40},
        {"id": "l_store", "deps": ["l_mfc"], "reads": set(), "kind": "store",
         "emit": ["    sb $t1,0($s4)"], "priority": 34},
        {"id": "act_store", "deps": [], "reads": {1}, "kind": "store",
         "emit": ["    swc1 $f1,0($s5)"], "priority": 12},
    ]
    if driver_only:
        # Planet consumes only the driver. Its dependent instructions
        # use the VR4300 interlocks once the other snapshot work is gone.
        return [line for t in tasks if t["id"].startswith("d_") for line in t["emit"]]

    ids = {t["id"]: i for i, t in enumerate(tasks)}
    full = (1 << len(tasks)) - 1
    dep_masks = []
    for t in tasks:
        dm = 0
        for d in t["deps"]:
            dm |= 1 << ids[d]
        dep_masks.append(dm)
    failed: set[tuple[int, int | None, int | None, bool]] = set()
    chosen: list[int] = []

    def next_state(t: dict, prev_fp, prev_load, prev_mul):
        if t["kind"] == "block":
            return t["reg"], None, False
        if t["kind"] == "fp":
            return t["write"], None, bool(t.get("is_mul"))
        if t["kind"] in ("mtc1", "mfc1", "store"):
            return None, None, False
        raise AssertionError(t["kind"])

    def search(mask: int, prev_fp, prev_load, prev_mul) -> bool:
        if mask == full:
            return True
        key = (mask, prev_fp, prev_load, prev_mul)
        if key in failed:
            return False
        order = []
        for i, t in enumerate(tasks):
            bit = 1 << i
            if mask & bit:
                continue
            if dep_masks[i] & ~mask:
                continue
            if t.get("is_mul") and prev_mul:
                continue
            if prev_fp is not None and prev_fp in t["reads"]:
                continue
            if prev_load is not None and prev_load in t["reads"]:
                continue
            order.append((-t["priority"], i))
        order.sort()
        for _, i in order:
            t = tasks[i]
            chosen.append(i)
            nf, nl, nm = next_state(t, prev_fp, prev_load, prev_mul)
            if search(mask | (1 << i), nf, nl, nm):
                return True
            chosen.pop()
        failed.add(key)
        return False

    if not search(0, None, None, False):
        raise RuntimeError("snapshot zero-stall schedule not found")
    lines: list[str] = []
    for idx in chosen:
        lines += tasks[idx]["emit"]
    return lines


def generate_asm_v2(w2: list[list[int]], thresholds: list[int]) -> str:
    tables = load_asm_tables(w2)
    offs = tables["offsets"]
    coff = offs["const"]
    consts = tables["persist_const_reg"]
    params = tables["param_const_reg"]
    lines: list[str] = [
        "/* Generated by gen_apply_sparse2.py; do not hand-edit.",
        " * Optimized standalone MIPS VR4300 256-cell fused apply+blend+snapshot.",
        " * hb layout: 40 exact big-endian int32 accumulators per cell (160 B).",
        " * Exact DP row schedules, persistent constants/hot weights, no adjacent",
        " * FP multiplies. Float table bits are exact source literals. */",
        "    .module fp=64",
        "    .module oddspreg",
        "    .module arch=vr4300",
        "    .set noreorder",
        "",
        '    .section .text.life_apply_sparse2_batch,"ax",@progbits',
        "    .balign 128",
        "    .type life_apply_asm_tables,@object",
        "life_apply_asm_tables:",
    ]
    for bits in tables["b2_bits"]:
        _emit_word(lines, bits)
    for bits in tables["b1_bits"]:
        _emit_word(lines, bits)
    for w in tables["table_weights"]:
        _emit_word(lines, tables["weight_bits"][w])
    for name in ASM_V2_CONST_ORDER:
        _emit_word(lines, tables["constants"][name])
    lines += [
        "    .size life_apply_asm_tables, .-life_apply_asm_tables",
        "",
        "    .balign 32",
        "    .globl life_apply_sparse2_batch",
        "    .type life_apply_sparse2_batch,@function",
        "life_apply_sparse2_batch:",
        "    addiu $sp,$sp,-160",
        "    sd $s0,0($sp)",
        "    sd $s1,8($sp)",
        "    sd $s2,16($sp)",
        "    sd $s3,24($sp)",
        "    sd $s4,32($sp)",
        "    sd $s5,40($sp)",
        "    sd $s6,48($sp)",
        "    sd $s7,56($sp)",
        "    sdc1 $f20,64($sp)",
        "    sdc1 $f21,72($sp)",
        "    sdc1 $f22,80($sp)",
        "    sdc1 $f23,88($sp)",
        "    sdc1 $f24,96($sp)",
        "    sdc1 $f25,104($sp)",
        "    sdc1 $f26,112($sp)",
        "    sdc1 $f27,120($sp)",
        "    sdc1 $f28,128($sp)",
        "    sdc1 $f29,136($sp)",
        "    sdc1 $f30,144($sp)",
        "    sdc1 $f31,152($sp)",
        "    or $s0,$a0,$zero",
        "    or $s1,$a1,$zero",
        "    or $s2,$a2,$zero",
        "    lw $s3,8($a3)",
        "    lw $s4,12($a3)",
        "    lw $s5,16($a3)",
        "    lui $s6,%hi(life_apply_asm_tables)",
        "    addiu $s6,$s6,%lo(life_apply_asm_tables)",
        "    addiu $s7,$zero,256",
        f"    lwc1 $f{params['mix']},0($a3)",
        f"    lwc1 $f{params['keep']},4($a3)",
    ]
    for name, reg in consts.items():
        lines.append(f"    lwc1 $f{reg},{coff[name]}($s6)")
    for name, gpr in tables["gpr_const_reg"].items():
        lines.append(f"    lw ${gpr},{coff[name]}($s6)")
    for w in tables["hot_weights"]:
        reg = tables["hot_reg"][w]
        lines.append(f"    lwc1 $f{reg},{offs['w'] + tables['woff'][w]}($s6)")
    lines.append("Lcell_loop:")
    lines.append("    lw $t1,0($s0)")
    lines.append("    lw $t0,4($s0)")
    for c in range(8):
        lines.append(f"    lwc1 $f{c},{offs['b2'] + 4 * c}($s6)")
    acc_regs = ("t1", "t0", "t2")
    for h, row in enumerate(w2):
        cur = acc_regs[h % 3]
        free = acc_regs[(h + 2) % 3]
        lines += [
            f"    slti $t3,${cur},{thresholds[h]}",
            f"    bne $t3,$zero,Lskip_{h}",
        ]
        if h + 2 < 40:
            lines.append(f"    lw ${free},{4 * (h + 2)}($s0)")
        else:
            lines.append("    nop")
        lines += _emit_row_body_v2(h, row, tables, cur)
        lines.append(f"Lskip_{h}:")
    lines += _emit_epilogue_v2(tables)
    lines += ["#if LIFE_PLANET"]
    lines += _emit_snapshot_v2(tables, driver_only=True)
    lines += ["#else"]
    lines += _emit_snapshot_v2(tables)
    lines += ["#endif"]
    lines += [
        "    addiu $s0,$s0,160",
        "    addiu $s1,$s1,128",
        "    addiu $s2,$s2,128",
        "    addiu $s3,$s3,4",
        "    addiu $s4,$s4,4",
        "    addiu $s7,$s7,-1",
        "    bne $s7,$zero,Lcell_loop",
        "    addiu $s5,$s5,16",
        "    ld $s0,0($sp)",
        "    ld $s1,8($sp)",
        "    ld $s2,16($sp)",
        "    ld $s3,24($sp)",
        "    ld $s4,32($sp)",
        "    ld $s5,40($sp)",
        "    ld $s6,48($sp)",
        "    ld $s7,56($sp)",
        "    ldc1 $f20,64($sp)",
        "    ldc1 $f21,72($sp)",
        "    ldc1 $f22,80($sp)",
        "    ldc1 $f23,88($sp)",
        "    ldc1 $f24,96($sp)",
        "    ldc1 $f25,104($sp)",
        "    ldc1 $f26,112($sp)",
        "    ldc1 $f27,120($sp)",
        "    ldc1 $f28,128($sp)",
        "    ldc1 $f29,136($sp)",
        "    ldc1 $f30,144($sp)",
        "    ldc1 $f31,152($sp)",
        "    addiu $sp,$sp,160",
        "    jr $ra",
        "    nop",
        "    .size life_apply_sparse2_batch,.-life_apply_sparse2_batch",
        "    /* Post-apply .text layout pad: restore pre-int32 helper addresses. */",
        "    .space 512",
        "",
    ]
    return "\n".join(lines)


def sim(w2: list[list[int]]) -> dict:
    hidden_total = CELLS * HIDDEN
    active = ACTIVE_PER_STEP
    nonzero = sum(weight != 0 for row in w2 for weight in row)
    dense_terms = active * 8
    sparse_terms = active * nonzero / HIDDEN
    # Baseline: mul+bias-add+FP compare per hidden, mul+add per dense term,
    # 8 output scales/cell, and the measured-order blend's 7 FP ops/channel.
    baseline_fp = hidden_total * 3 + dense_terms * 2 + CELLS * 8 + CELLS * 8 * 7
    # Threshold: no FP work for inactive hidden units and no FP compares.
    sparse_fp = active * 3 + sparse_terms * 2 + CELLS * 8 + CELLS * 8 * 7
    ticks_per_fp = PHYS_APPLY_TICKS / baseline_fp
    estimate = sparse_fp * ticks_per_fp
    return {
        "evidence": "SIM-UNVALIDATED",
        "calibration": {
            "apply_ticks_per_macro_step": PHYS_APPLY_TICKS,
            "source": "MEASURED-PHYS 77-A CPU split",
            "active_hidden_per_macro_step": active,
            "active_source": "ARES applystat diagnostic, four 16-step blocks",
            "nonzero_w2_terms": nonzero,
            "total_w2_terms": HIDDEN * 8,
        },
        "model": "apply_ticks * candidate_fp_ops / baseline_fp_ops; branch/cache effects excluded",
        "baseline_fp_ops_per_step": round(baseline_fp),
        "sparse_threshold_fp_ops_per_step": round(sparse_fp),
        "baseline_apply_ticks_per_step": PHYS_APPLY_TICKS,
        "estimated_sparse_threshold_apply_ticks_per_step": round(estimate),
        "estimated_saved_ticks_per_step": round(PHYS_APPLY_TICKS - estimate),
        "estimated_saved_ms_per_display_iteration_at_period3": round(
            (PHYS_APPLY_TICKS - estimate) / 46_875 / 3, 3),
        "estimated_apply_reduction_pct": round((1 - estimate / PHYS_APPLY_TICKS) * 100, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--asm-out", type=Path, default=HERE / "life_apply_sparse2.S")
    parser.add_argument("--sim-out", type=Path, default=HERE / "build/apply_sparse2_sim.json")
    args = parser.parse_args()
    w2 = parse_w2()
    thresholds = find_thresholds()
    args.out.write_text(generate(w2, thresholds))
    args.asm_out.write_text(generate_asm_v2(w2, thresholds))
    args.sim_out.parent.mkdir(parents=True, exist_ok=True)
    report = sim(w2)
    args.sim_out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"wrote {args.out}, {args.asm_out} and {args.sim_out}")


if __name__ == "__main__":
    main()
