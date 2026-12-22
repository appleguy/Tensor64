#include <rsp.inc>
#include "obj/options.inc"
.set noreorder
.set noat
.text
.globl _start

/* Requantizing variant of rsp_l1w4_real.S.
 * Command remains at 0xf00..0xf1f. args[4] at 0xf10 selects the output
 * mode before the published stripe count overwrites it:
 *   0 = legacy planar int32 (4 tiles x 32 B = 128 B per stripe, s2 += 128)
 *   1 = saturated int16 activations (4 tiles x 16 B = 64 B per stripe,
 *       s2 += 64), q = clamp(floor((y*M + B)/2^s), -limit, +limit),
 *       B = (s > 0) ? 1<<(s-1) : 0.
 * Extended configuration for mode 1 (32-bit little-endian DMEM words):
 *   0xf20 = M (signed 16-bit in a word, -32768..32767)
 *   0xf24 = s (0..31)
 *   0xf28 = limit (0..32767, 8191 for the decoder contract)
 *   0xf2c = reserved (0)
 * Host uploads at least 48 bytes (0xf00..0xf2f) with rsp_load_data; the
 * legacy 32-byte upload leaves mode 0 and ignores 0xf20..0xf2f.
 *
 * DMEM map unchanged up to 0xf20. Epilogue reads int32 pairs from the
 * existing stripe buffer [0xe40,0xec0) (LO at +0, MD at +16 per 32 B
 * tile) and writes packed int16 rows in place to [0xe40,0xe80), then
 * DMAs 64 bytes to RDRAM. No extra DMEM is needed.
 */
.macro waitdma
1:
    mfc0  t0, $4
    andi  t0, t0, 0x0c
    bnez  t0, 1b
    nop
.endm
.macro in dst, src, len
    mtc0  \dst, $0
    mtc0  \src, $1
    ori   t0, zero, \len
    mtc0  t0, $2
.endm
.macro wait3
    nop
    nop
    nop
.endm

_start:
    lw    s0, 0xf00(zero)
    lw    s1, 0xf04(zero)
    lw    s2, 0xf08(zero)
    lw    s3, 0xf0c(zero)
    lw    a1, 0xf10(zero)      /* output mode (legacy 0 / requant 1) */
    lw    s6, 0xf14(zero)
    move  s4, zero
    in zero, s0, 1567
    ori   t7, zero, 0x7800
    mtc2  t7, $v20.e0
    ctc2  zero, COP2_CTRL_VCO
    vxor  $v30, $v30, $v30
    ori   t7, zero, 0x4000
    mtc2  t7, $v20.e1
    ori   t7, zero, 0x0400
    mtc2  t7, $v20.e2
    nop
    nop
    vor   $v29, $v30, $v20.e1
    nop
    vor   $v31, $v30, $v20.e2
#if W4_RSP_GUARD
    lw    t7, 0xf18(zero)
    ori   t8, zero, 0xee0
    beqz  t7, .Lfresh
    nop
    lqv   $v30, 0, 0, t8
.Lfresh:
#endif
    waitdma
.Lstripe:
#if W4_RSP_GUARD
    vxor  $v25, $v25, $v25
#define STRIPE_ZERO $v25
#else
#define STRIPE_ZERO $v30
#endif
    ori   s5, zero, 0x620
    in s5, s1, 1031
    addiu s1, s1, 1032
    move  t1, zero
    ori   t3, zero, 0x600
#if W4_RSP_REFINE
    /* g=8 or g=2, set explicitly for every command including replay. */
    lw    s7, 0xf1c(zero)
#else
    ori   s7, zero, 8
#endif
    ori   t8, zero, 0xe40
    sqv   STRIPE_ZERO, 0, 0, t8
    sqv   STRIPE_ZERO, 0, 16, t8
    sqv   STRIPE_ZERO, 0, 32, t8
    sqv   STRIPE_ZERO, 0, 48, t8
    sqv   STRIPE_ZERO, 0, 64, t8
    sqv   STRIPE_ZERO, 0, 80, t8
    sqv   STRIPE_ZERO, 0, 96, t8
    sqv   STRIPE_ZERO, 0, 112, t8
.Lgroup:
    lqv   $v00, 0, 0, t1
    lqv   $v01, 0, 16, t1
    lqv   $v02, 0, 32, t1
    lqv   $v03, 0, 48, t1
    lqv   $v04, 0, 64, t1
    lqv   $v05, 0, 80, t1
    lqv   $v06, 0, 96, t1
    lqv   $v07, 0, 112, t1
    lqv   $v08, 0, 128, t1
    lqv   $v09, 0, 144, t1
    lqv   $v10, 0, 160, t1
    lqv   $v11, 0, 176, t1
    llv   $v21, 0, 0, t3
    addiu t1, t1, 192
    addiu t3, t3, 4
    move  t4, s5
    addiu t5, s5, 1024
    ori   t8, zero, 0xe40
    ori   t6, zero, 4
    xori  s5, s5, 0xc10
    addiu s7, s7, -1
    waitdma
    beqz  s7, .Ltile
    nop
    in s5, s1, 1031
    addiu s1, s1, 1032
.Ltile:
#if W4_RSP_GUARD
    luv   $v12, 0, 0, t5
#endif
    move  t2, t4
    move  t9, zero
    ori   a0, zero, 0xec0
#if W4_RSP_GUARD
    nop
    vxor  $v30, $v30, $v12
    nop
#endif
    luv   $v12, 0, 0, t4
    luv   $v13, 0, 8, t4
    luv   $v14, 0, 16, t4
    luv   $v15, 0, 24, t4
    vmudh $v25, $v29, $v21.e0
    vmadh $v25, $v31, $v21.e1
    vand  $v16, $v12, $v20.e0
    bnez  s6, .Lfold
    vand  $v17, $v13, $v20.e0
.balign 8
.Lexact:
    /* B = lo + 16*hi. V = 128*B, H = hi*2048.
     * V*x + H*(floor(y/16)-x) + H*((y&15)<<12)/65536
     * gives 128*(lo*x+hi*y) in ACC[47:16]. All VMADM terms
     * are multiples of 65536 before shifting. ACC_LO may be
     * clobbered by VAND without affecting the next carry.
     * Seed this sum with -1024*sum(x,y) split into 14+10 bit shifts.
     * Multiply the signed result by S using VMUDL + VMADM.
     */
#include "obj/exact.inc"
    j     .Lend
    nop
.balign 8
.Lfold:
#include "obj/fast.inc"
    nop
    nop
.Lend:
    nop
    sqv   $v27, 0, 0, a0
    bnez  s7, .Lgroup
    sqv   $v28, 0, 16, a0
    bnez  a1, .Lepi
    nop
    ori   t7, zero, 0xe40
    mtc0  t7, $0
    mtc0  s2, $1
    ori   t0, zero, 127
    mtc0  t0, $3
    waitdma
    addiu s2, s2, 128
    b     .Lnext
    nop

.Lepi:
    /* Build vector constants from scalar configuration. */
    lw    t0, 0xf20(zero)      /* M */
    lw    t1, 0xf24(zero)      /* s */
    lw    t2, 0xf28(zero)      /* limit */
    vxor  $v08, $v08, $v08     /* v8 = full zero vector */
    mtc2  t0, $v19.e0          /* lane 0: M */
    beqz  t1, .Ls0
    nop
    addiu t3, t1, -1
    ori   t4, zero, 1
    sllv  t4, t4, t3           /* B = 1 << (s-1), s<=31 */
    b     .Lsb
    nop
.Ls0:
    move  t4, zero
.Lsb:
    andi  t5, t4, 0xffff       /* bias_lo */
    srl   t7, t4, 16           /* bias_mid */
    mtc2  t5, $v19.e1
    mtc2  t7, $v19.e2
    andi  a2, t1, 15           /* r = s & 15 */
    srl   a3, t1, 4            /* a = s >> 4 (0 or 1) */
    beqz  a2, .Lrzero
    nop
    ori   t5, zero, 1
    sllv  t5, t5, a2
    addiu t5, t5, -1           /* mask = (1<<r)-1 */
    ori   t6, zero, 16
    subu  t6, t6, a2           /* 16-r */
    ori   t7, zero, 1
    sllv  t7, t7, t6           /* C = 1 << (16-r) */
    sllv  t8, t5, t6
    andi  t8, t8, 0xffff       /* topmask */
    b     .LcDone
    nop
.Lrzero:
    move  t5, zero
    move  t7, zero
    move  t8, zero
.LcDone:
    mtc2  t7, $v19.e3          /* C */
    mtc2  t5, $v19.e4          /* mask */
    mtc2  t8, $v19.e5          /* topmask */
    mtc2  t2, $v19.e6          /* limit */
    ori   t0, zero, 1
    mtc2  t0, $v19.e7          /* one */
    wait3
    vor   $v00, $v08, $v19.e0  /* M */
    vor   $v01, $v08, $v19.e1  /* bias_lo */
    vor   $v02, $v08, $v19.e2  /* bias_mid */
    vor   $v03, $v08, $v19.e3  /* C */
    vor   $v04, $v08, $v19.e4  /* mask */
    vor   $v05, $v08, $v19.e5  /* topmask */
    vor   $v06, $v08, $v19.e6  /* limit */
    vor   $v07, $v08, $v19.e7  /* one */
    wait3
    vsub  $v09, $v08, $v06     /* -limit */
    vsub  $v10, $v08, $v07     /* -1 */
    ori   t6, zero, 0xe40      /* input tile pointer */
    ori   t7, zero, 0xe40      /* output tile pointer */
    ori   t3, zero, 4
    wait3
.Ltile_epi:
    lqv   $v11, 0, 0, t6       /* low 16 bits of y */
    lqv   $v12, 0, 16, t6      /* signed high 16 bits of y */
    wait3
    vmudn $v13, $v11, $v00     /* ACC = unsigned(Lo)*signed(M) */
    vmadh $v13, $v12, $v00     /* ACC += signed(Md)*signed(M)<<16 */
    vmadm $v13, $v07, $v01     /* ACC += unsigned(bias_lo) */
    vmadh $v13, $v07, $v02     /* ACC += signed(bias_mid)<<16 */
    wait3
    vsar  $v13, COP2_ACC_HI    /* H = bits 47:32 */
    vsar  $v14, COP2_ACC_MD    /* D = bits 31:16 */
    vsar  $v15, COP2_ACC_LO    /* L = bits 15:0 */
    wait3
    beqz  a2, .Lr0
    nop
    vmudl $v19, $v15, $v03     /* L >> r */
    vand  $v21, $v14, $v04     /* D & mask */
    wait3
    vmudn $v22, $v21, $v03     /* (D&mask) << (16-r) */
    wait3
    vor   $v16, $v19, $v22     /* l0 */
    wait3
    vmudl $v19, $v14, $v03     /* D >> r */
    vand  $v21, $v13, $v04     /* H & mask */
    wait3
    vmudn $v22, $v21, $v03
    wait3
    vor   $v17, $v19, $v22     /* l1 */
    wait3
    vmudl $v19, $v13, $v03     /* logical H >> r */
    vlt   $v20, $v13, $v08     /* VCC = H < 0 */
    wait3
    vmrg  $v21, $v10, $v08     /* sign = H<0 ? -1 : 0 */
    wait3
    vand  $v21, $v21, $v05     /* sign & topmask */
    wait3
    vor   $v18, $v19, $v21     /* l2 (arithmetic) */
    wait3
    b     .Lshift_done
    nop
.Lr0:
    vor   $v16, $v15, $v08     /* l0 = L */
    vor   $v17, $v14, $v08     /* l1 = D */
    vor   $v18, $v13, $v08     /* l2 = H */
    wait3
.Lshift_done:
    bnez  a3, .Lsh16
    nop
    /* a = 0: 48-bit quotient (l2:l1:l0) */
    vch   $v24, $v16, $v06     /* clamp l0 to [-limit,+limit] */
    vlt   $v20, $v18, $v08     /* VCC = l2 < 0 */
    wait3
    vmrg  $v25, $v09, $v06     /* ovf = l2<0 ? -limit : +limit */
    vlt   $v20, $v16, $v08      /* VCC = l0 < 0 */
    wait3
    vmrg  $v26, $v10, $v08     /* sign = l0<0 ? -1 : 0 */
    wait3
    vxor  $v27, $v17, $v26
    vxor  $v28, $v18, $v26
    wait3
    vor   $v27, $v27, $v28     /* diff = (l1^s) | (l2^s) */
    wait3
    veq   $v20, $v27, $v08     /* VCC = diff == 0 */
    wait3
    vmrg  $v24, $v24, $v25     /* out = VCC ? clamped : ovf */
    wait3
    b     .Lpack_done
    nop
.Lsh16:
    /* a = 1: 32-bit quotient (l2:l1), l0 already shifted out */
    vch   $v24, $v17, $v06     /* clamp l1 to [-limit,+limit] */
    vlt   $v20, $v18, $v08     /* VCC = l2 < 0 */
    wait3
    vmrg  $v25, $v09, $v06     /* ovf */
    vlt   $v20, $v17, $v08     /* VCC = l1 < 0 */
    wait3
    vmrg  $v26, $v10, $v08     /* sign = l1<0 ? -1 : 0 */
    wait3
    vxor  $v27, $v18, $v26     /* l2 ^ sign */
    wait3
    veq   $v20, $v27, $v08     /* VCC = diff == 0 */
    wait3
    vmrg  $v24, $v24, $v25     /* out */
    wait3
.Lpack_done:
    sqv   $v24, 0, 0, t7       /* 8 int16 outputs for this tile */
    addiu t6, t6, 32
    addiu t7, t7, 16
    addiu t3, t3, -1
    bnez  t3, .Ltile_epi
    nop
    ori   t0, zero, 0xe40
    mtc0  t0, $0
    mtc0  s2, $1
    ori   t0, zero, 63
    mtc0  t0, $3
    waitdma
    addiu s2, s2, 64
.Lnext:
    /* restore constants the epilogue overwrote (v20 is a VLT dest there) */
    ori   t7, zero, 0x7800
    mtc2  t7, $v20.e0
    ctc2  zero, COP2_CTRL_VCO
    vxor  $v30, $v30, $v30
    ori   t7, zero, 0x4000
    mtc2  t7, $v20.e1
    ori   t7, zero, 0x0400
    mtc2  t7, $v20.e2
    nop
    nop
    vor   $v29, $v30, $v20.e1
    nop
    vor   $v31, $v30, $v20.e2
    lw    t3, 0xf18(zero)      /* bytes to skip between row blocks, for inputs wider than one launch */
    nop
    nop
    add   s1, s1, t3
    addiu s4, s4, 1
    sw    s4, 0xf10(zero)
    bne   s4, s3, .Lstripe
    nop
#if W4_RSP_GUARD
    ori   t7, zero, 0xee0
    sqv   $v30, 0, 0, t7
#endif
    break
    nop

.data
.balign 8
.word 0, 0
