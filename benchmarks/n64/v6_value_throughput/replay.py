"""Translate linked straight-line words to FP32 C and feed the .187 oracle."""
import inspect
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(sys.argv[1]).resolve()
HERE = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(ROOT / "benchmarks/n64/tinybrain"))
import verify_v8_value_stripe32 as v


def translated(label):
    text = (HERE / "linked.lst").read_text()
    start = "_ftext" if label == "one_control" else label
    body = text.split(f"<{start}>:\n", 1)[1].split(f"<{label}_end>:", 1)[0]
    words = [int(x,16) for x in re.findall(r"^\s*[0-9a-f]+:\s+([0-9a-f]{8})\s",body,re.M)]
    wanted = json.loads((HERE/"schedule.json").read_text())
    shape, kind = label.split("_")
    wide = shape == "wide"
    paired = kind == "pair" if wide else shape == "pair"
    rows = (2 if paired else 4) if wide else (1 if paired else 2)
    outputs = 4 if wide else 2
    expected = wanted[label]["candidate"] if wide else wanted[shape][kind]
    assert len(words) == expected["words"]
    mul, accum, code = [], [0]*(4*outputs), []
    for i, w in enumerate(words):
        op, rs, rt, rd, shift, fn = w>>26, w>>21&31, w>>16&31, w>>11&31, w>>6&31, w&63
        imm = w&65535
        if w == 0:
            continue
        if op == 36:
            assert rs == 4 and 2 <= imm < 34*rows and imm % 34 >= 2
            code.append(f"r[{rt}] = w[{imm}];")
        elif op == 49:
            assert rs != 29
            code.append(f"memcpy(f + {rt}, (const void *)(r[{rs}]+{imm}), 4);")
        elif op == 0 and fn == 0:
            code.append(f"r[{rd}] = r[{rt}] << {shift};")
        elif op == 0 and fn == 33:
            code.append(f"r[{rd}] = r[{rs}] + r[{rt}];")
        elif op == 17 and rs == 16 and fn in (0,2):
            if fn == 2:
                mul.append(i)
            else:
                assert shift == rd < 4*outputs
                accum[shift] += 1
            code.append(f"f[{shift}] = f[{rd}] {'*' if fn==2 else '+'} f[{rt}];")
        else:
            raise ValueError(f"unexpected word {w:08x} at {i}")
    assert accum == [8]*(4*outputs) and len(mul) == 32*outputs
    assert min(b-a for a,b in zip(mul,mul[1:])) >= 3
    print(f"{label}: words={len(words)}, minimum_mul_spacing={min(b-a for a,b in zip(mul,mul[1:]))}",
          file=sys.stderr)
    merges = "".join(f"sum[{i}]=(f[{j}]+f[{j+1}])+(f[{j+2}]+f[{j+3}]);"
                     for i,j in enumerate(range(0,4*outputs,4)))
    return f"""static void {label}(const uint8_t *w, const float *x0, const float *x1,
                                     const float *lut, float *sum) {{
    uintptr_t r[32] = {{0}};
    float f[32] = {{0}};
    r[4]=(uintptr_t)w; r[5]=(uintptr_t)x0; r[6]=(uintptr_t)x1; r[7]=(uintptr_t)lut;
    {''.join(code)}
    {merges}
}}"""


def main():
    here = Path(v.__file__).parent
    core = ("#define TB_V8\n" + v.source("tinybrain.c", v.READER)
            + "\n#define initialized vocab_initialized\n" + v.source("vocab.c",v.READER)
            + "\n#undef initialized\n" + (here/"v8_value_stripe32.h").read_text())
    core += "\n" + "\n".join(translated(f"{shape}_{kind}") for shape in ("one", "pair")
                                for kind in ("control","candidate"))
    core += "\n".join(translated(f"wide_{shape}") for shape in ("one", "pair"))
    core += r"""
#include <stdlib.h>
static void project_linked(const uint8_t *w, const float *lut,
                           const float *x0, const float *x1,
                           float *y0, float *y1, int control)
{
    memset(y0, 0, 64*sizeof(float));
    if (x1) memset(y1, 0, 64*sizeof(float));
    unsigned step = (x1 ? 1 : 2) * (control == 2 ? 2 : 1);
    for (unsigned s=0; s<64; s+=32)
        for (unsigned g=0; g<24; ++g)
            for (unsigned row=s; row<s+32; row+=step, w+=34*step) {
                float sum[4];
                const float *a=x0+32*g;
                if (control == 2) {
                    if (x1) wide_pair(w,a,x1+32*g,lut,sum);
                    else wide_one(w,a,NULL,lut,sum);
                    for (unsigned r=0; r<step; ++r) {
                        const float d=scale_of(w+34*r);
                        y0[row+r]+=sum[r]*d;
                        if (x1) y1[row+r]+=sum[step+r]*d;
                    }
                } else if (x1) {
                    (control ? pair_control : pair_candidate)(w,a,x1+32*g,lut,sum);
                    const float d=scale_of(w);
                    y0[row]+=sum[0]*d;
                    y1[row]+=sum[1]*d;
                } else {
                    (control ? one_control : one_candidate)(w,a,NULL,lut,sum);
                    y0[row]+=sum[0]*scale_of(w);
                    y0[row+1]+=sum[1]*scale_of(w+34);
                }
            }
}
static void replay_two(const uint8_t *w, const float *lut, const float *x0,
                       const float *x1, float *y0, float *y1)
{
    float a[64], b[64];
    project_linked(w,lut,x0,x1,a,b,1);
    project_linked(w,lut,x0,x1,y0,y1,0);
    if (memcmp(a,y0,sizeof a) || memcmp(b,y1,sizeof b)) abort();
    project_linked(w,lut,x0,x1,y0,y1,2);
    if (memcmp(a,y0,sizeof a) || memcmp(b,y1,sizeof b)) abort();
}
static void replay_one(const uint8_t *w, const float *lut, const float *x, float *y)
{
    float a[64];
    project_linked(w,lut,x,NULL,a,NULL,1);
    project_linked(w,lut,x,NULL,y,NULL,0);
    if (memcmp(a,y,sizeof a)) abort();
    project_linked(w,lut,x,NULL,y,NULL,2);
    if (memcmp(a,y,sizeof a)) abort();
}
#define tb_v8_value_one replay_one
#define tb_v8_value_two replay_two
"""
    core += (here/"test_v8_value_stripe32.c").read_text()
    constants = (f"LAYOUT_CODE={Path(v.layout.__file__).read_text()!r}\nMODEL=Path({str(v.MODEL)!r})\n"
                 f"BLOB={v.BLOB!r}\nQ4={v.Q4!r}\nREVISION={v.REVISION!r}\nREADER={v.READER!r}\n"
                 f"IMAGE_BYTES={v.IMAGE_BYTES}\nVALUES={v.VALUES!r}\n")
    wire = ("import json, os, struct, subprocess, sys\nfrom pathlib import Path\n" + constants
            + "\n".join(inspect.getsource(fn) for fn in (v.compile_probe, v.checked_geometry,
                        v.v8_metadata,v.run_probe,v.verify_real,v.remote))
            + f"\nremote({core!r}, [31899,4,25])\n")
    subprocess.run(["fleet-ssh","flux","/mnt/d/t64/lmeval-20261226/venv/bin/python","-B","-"],
                   input=wire,text=True,check=True)


if __name__ == "__main__":
    main()
