/* Six upper bits (a3=0) or full biased bytes (a3=1) in groups of eight rows. Caller supplies exact A12.
 * a0 = group-major 49152 or 65536 B codes, a1 = 1024 B activations,
 * a2 = 512 B result (8 low halves followed by 8 high halves per octet).
 * K16: four words of (a|b<<6|c.low4<<12), then two words of
 * (d | c.high2<<6) pairs. Each word is an 8-lane LQV over rows.
 * Caller forms (a3 ? 1 : 4) * result - 128 * sum(a) in signed 32 bits. */
#include "hvs.S"

    .data
    .align 4
H6_Constants:
    .half 63, 1024, 16, 16384, 64, 48, 256, 0
    .text

.macro H6_Half base x y
    lqv $v00, 0, (\base+0), t8
    lqv $v01, 0, (\base+16), t8
    lqv $v02, 0, (\base+32), t8
    lqv $v03, 0, (\base+48), t8
    lqv $v20, 0, (\base+64), t8
    vand $v04, $v00, $v31.e0
    lqv $v21, 0, (\base+80), t8
    vand $v05, $v01, $v31.e0
    vand $v06, $v02, $v31.e0
    vand $v07, $v03, $v31.e0
    vmudl $v08, $v00, $v31.e1
    vmudl $v09, $v01, $v31.e1
    vmudl $v10, $v02, $v31.e1
    vmudl $v11, $v03, $v31.e1
    vmudl $v12, $v20, $v31.e3
    vmudl $v13, $v20, $v31.e4
    vmudl $v14, $v21, $v31.e3
    vmudl $v15, $v21, $v31.e4
    vand $v08, $v08, $v31.e0
    vand $v09, $v09, $v31.e0
    vand $v10, $v10, $v31.e0
    vand $v11, $v11, $v31.e0
    vmudl $v00, $v00, $v31.e2
    vmudl $v01, $v01, $v31.e2
    vmudl $v02, $v02, $v31.e2
    vmudl $v03, $v03, $v31.e2
    vand $v12, $v12, $v31.e5
    vand $v13, $v13, $v31.e5
    vand $v14, $v14, $v31.e5
    vand $v15, $v15, $v31.e5
    vmudl $v17, $v20, $v31.e6
    vmudl $v19, $v21, $v31.e6
    vand $v16, $v20, $v31.e0
    vand $v18, $v21, $v31.e0
    vor $v12, $v12, $v00
    vor $v13, $v13, $v01
    vor $v14, $v14, $v02
    vor $v15, $v15, $v03
    vand $v17, $v17, $v31.e0
    vand $v19, $v19, $v31.e0
    HX_Dot \x,\y
.endm

# Identical activation broadcast, lane ownership and output in both loops.
.macro H8_Half base x y
    lpv $v04, 0, (\base+0), t8
    lpv $v08, 0, (\base+8), t8
    lpv $v12, 0, (\base+16), t8
    lpv $v16, 0, (\base+24), t8
    lpv $v05, 0, (\base+32), t8
    vmudl $v04, $v04, $v31.e6
    lpv $v09, 0, (\base+40), t8
    vmudl $v08, $v08, $v31.e6
    lpv $v13, 0, (\base+48), t8
    vmudl $v12, $v12, $v31.e6
    lpv $v17, 0, (\base+56), t8
    vmudl $v16, $v16, $v31.e6
    lpv $v06, 0, (\base+64), t8
    vmudl $v05, $v05, $v31.e6
    lpv $v10, 0, (\base+72), t8
    vmudl $v09, $v09, $v31.e6
    lpv $v14, 0, (\base+80), t8
    vmudl $v13, $v13, $v31.e6
    lpv $v18, 0, (\base+88), t8
    vmudl $v17, $v17, $v31.e6
    lpv $v07, 0, (\base+96), t8
    vmudl $v06, $v06, $v31.e6
    lpv $v11, 0, (\base+104), t8
    vmudl $v10, $v10, $v31.e6
    lpv $v15, 0, (\base+112), t8
    vmudl $v14, $v14, $v31.e6
    lpv $v19, 0, (\base+120), t8
    vmudl $v18, $v18, $v31.e6
    vmudl $v07, $v07, $v31.e6
    vmudl $v11, $v11, $v31.e6
    vmudl $v15, $v15, $v31.e6
    vmudl $v19, $v19, $v31.e6
    HX_Dot \x,\y
.endm

.macro HX_Dot x y
    vmudh $v30, $v04, \x\().e0
    vmadh $v30, $v08, \x\().e1
    vmadh $v30, $v12, \x\().e2
    vmadh $v30, $v16, \x\().e3
    vmadh $v30, $v05, \x\().e4
    vmadh $v30, $v09, \x\().e5
    vmadh $v30, $v13, \x\().e6
    vmadh $v30, $v17, \x\().e7
    vmadh $v30, $v06, \y\().e0
    vmadh $v30, $v10, \y\().e1
    vmadh $v30, $v14, \y\().e2
    vmadh $v30, $v18, \y\().e3
    vmadh $v30, $v07, \y\().e4
    vmadh $v30, $v11, \y\().e5
    vmadh $v30, $v15, \y\().e6
    vmadh $v30, $v19, \y\().e7
    vsar $v28, COP2_ACC_MD
    vsar $v29, COP2_ACC_HI
    vaddc $v26, $v26, $v28
    vadd $v27, $v27, $v29
    vsar $v27, COP2_ACC_LO
.endm

HX_Entry:
    bnez a3, H8_Total
    nop

.macro HX_Command name depth
\name\()_Total:
    move s7, ra
    move s5, a0
    move s2, a2
    li a2, 16
    li t0, %lo(H6_Constants)
    lqv $v31, 0, 0, t0
    li t0, HVS_SUM
    vxor $v00, $v00, $v00
    li t1, 32
.L\name\()_clear:
    sqv $v00, 0, 0, t0
    addiu t1, -1
    bnez t1, .L\name\()_clear
    addiu t0, 16
.L\name\()_group:
    move s0, a1
    li s4, W8_ACT
    li t0, 63
    jal DMAIn
    move t1, zero
    addiu a1, 64
    li t0, W8_ACT
\name\()_Acts:
    lqv $v22, 0, 0, t0
    lqv $v23, 0, 16, t0
    lqv $v24, 0, 32, t0
    lqv $v25, 0, 48, t0
    li s6, 4
    li a0, HVS_SUM
    move s0, s5
    li s4, W8_W0
    li t0, (128*\depth-1)
    jal DMAInAsync
    move t1, zero
    addiu s5, (128*\depth)
    li s3, W8_W0
    li s1, W8_W1
.L\name\()_chunk:
    jal DMAWaitIdle
    addiu s6, -1
    beqz s6, .L\name\()_loaded
    move s0, s5
    move s4, s1
    li t0, (128*\depth-1)
    jal DMAInAsync
    move t1, zero
    addiu s5, (128*\depth)
.L\name\()_loaded:
    move t8, s3
    li t6, 4
\name\()_Octet:
    lqv $v26, 0, 0, a0
    lqv $v27, 0, 16, a0
.if \depth == 6
    H6_Half 0,$v22,$v23
    H6_Half 96,$v24,$v25
.else
    H8_Half 0,$v22,$v23
    H8_Half 128,$v24,$v25
.endif
    addiu t8, (32*\depth)
    sqv $v26, 0, 0, a0
    addiu t6, -1
    sqv $v27, 0, 16, a0
    bnez t6, \name\()_Octet
    addiu a0, 32
\name\()_After:
    move t0, s3
    move s3, s1
    bnez s6, .L\name\()_chunk
    move s1, t0
    addiu a2, -1
    bnez a2, .L\name\()_group
    nop
    move s0, s2
    li s4, HVS_SUM
    li t0, 511
    jal DMAOut
    move t1, zero
    jal DMAWaitIdle
    nop
    jr s7
    move ra, s7
.endm

HX_Command H6,6
HX_Command H8,8

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.295
