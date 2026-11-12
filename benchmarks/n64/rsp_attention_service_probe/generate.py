#!/usr/bin/env python3
"""Generate isolated RSP stopwatch variants from the production overlay."""
from pathlib import Path
from extract import SOURCE, extract

HERE = Path(__file__).resolve().parent
NAMES = ("control", "ka", "ko", "out256", "out512", "chunk")

def build(name, blocks):
    if name == "chunk":
        return """#include <rsp.inc>
#define KA 0x000
#define KW0 0x300
#define KO 0x900
.set noreorder
.set at
.data
.align 4
KV_CONST: .half 256,256,256,256,256,256,256,256
.text
.globl _start
_start:
 lw s1,0xf00(zero)
 lw s2,0xf04(zero)
 li t0,%lo(KV_CONST)
 lqv $v24,0,0,t0
 li t0,KA
 lqv $v16,0,0,t0
 lqv $v17,0,16,t0
 lqv $v18,0,32,t0
 lqv $v19,0,48,t0
 lqv $v20,0,64,t0
 lqv $v21,0,80,t0
 lqv $v22,0,96,t0
 lqv $v23,0,112,t0
 li t8,KW0
 li t9,KO
.Lloop:
""" + blocks["attention_chunk"] + """ addiu s1,-1
 bnez s1,.Lloop
 nop
 break
 nop
#include <rsp_dma.inc>
.data
.align 3
.word 0,0
"""

    op = {"control": "", "ka": blocks["ka_vector_load"], "ko": blocks["ko_result_init"],
          "out256": blocks["output_256"], "out512": blocks["output_512"]}[name]
    save = "".join(f" sqv $v{i},0,{(i-16)*16},t0\n" for i in range(16,24)) if name == "ka" else ""
    return """#include <rsp.inc>
#define KA 0x000
#define KO 0x200
.set noreorder
.set at
.text
.globl _start
_start:
 lw s1,0xf00(zero)
 lw s2,0xf04(zero)
.Lloop:
""" + op + """ addiu s1,-1
 bnez s1,.Lloop
 nop
""" + (" li t0,0x400\n" + save if save else "") + """ break
 nop
#include <rsp_dma.inc>
.data
.align 3
.word 0,0
"""

def main():
    blocks = extract(SOURCE.read_text())
    for name in NAMES:
        (HERE / f"rsp_attn_{name}.S").write_text(build(name, blocks))

if __name__ == "__main__":
    main()
