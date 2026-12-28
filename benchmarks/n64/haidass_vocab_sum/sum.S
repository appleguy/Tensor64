/* Include #0 from the accepted HVP command. #1 returns all original raw
 * words. #2 returns the exact sum of the individually shifted words.
 * libdragon stores the main queue in the low part of both memories. */
#include "w8-control.S"
#define HVS_SUM (%lo(W8_STATE) + 0x8c0)

# Carry between halves. VADD saturates its destination, while ACC_LO
# retains the true low 16 bits of that addition. Keep modulo semantics
# even for full-range int16 input, including negative overflow.
.macro HVS_Merge element
    vaddc $v06, $v06, $v06.\element
    vadd  $v07, $v07, $v07.\element
    vsar  $v07, COP2_ACC_LO
    vaddc $v13, $v13, $v13.\element
    vadd  $v14, $v14, $v14.\element
    vsar  $v14, COP2_ACC_LO
.endm

# Compute two rows in parallel. Where available, interleave the scalar
# updates of the previous pair with this pair's vector work. No branch
# inside the vector chain. t9 is the current raw pair address. a0 is
# the previous pair's sum address, advanced only by the folding variant.
.macro HVS_Pair fold
    lpv $v01, 0, 0x00, t8
    lpv $v02, 0, 0x08, t8
    lpv $v03, 0, 0x10, t8
    lpv $v04, 0, 0x18, t8
    lpv $v08, 0, 0x20, t8
    lpv $v09, 0, 0x28, t8
    lpv $v10, 0, 0x30, t8
    lpv $v11, 0, 0x38, t8
    vmudh $v05, $v01, $v16
.if \fold
    lw t0, -8(t9)
.endif
    vmadh $v05, $v02, $v17
.if \fold
    lw t1, -4(t9)
.endif
    vmadh $v05, $v03, $v18
.if \fold
    lw t2, 0(a0)
.endif
    vmadh $v05, $v04, $v19
.if \fold
    lw t3, 4(a0)
.endif
    vsar $v06, COP2_ACC_MD
.if \fold
    sra t0, t0, 8
.endif
    vsar $v07, COP2_ACC_HI
.if \fold
    sra t1, t1, 8
.endif
    vmudh $v12, $v08, $v16
.if \fold
    addu t0, t0, t2
.endif
    vmadh $v12, $v09, $v17
.if \fold
    addu t1, t1, t3
.endif
    vmadh $v12, $v10, $v18
.if \fold
    sw t0, 0(a0)
.endif
    vmadh $v12, $v11, $v19
.if \fold
    sw t1, 4(a0)
.endif
    vsar $v13, COP2_ACC_MD
.if \fold
    addiu a0, 8
.endif
    vsar $v14, COP2_ACC_HI
    addiu t8, 64
    HVS_Merge q1
    HVS_Merge h2
    HVS_Merge e4
    addiu t6, -1
    ssv $v07, 0, 0, t9
    ssv $v06, 0, 2, t9
    ssv $v14, 0, 4, t9
    ssv $v13, 0, 6, t9
.endm

HVS_Raw:
    b .Lhvs_enter
    move a3, zero
HVS_Total:
    li a3, 1
.Lhvs_enter:
    move s7, ra
    move s5, a0                    # next group-major weight chunk
    move s2, a2                    # output plane in RDRAM
    li a2, 16                      # groups left
    beqz a3, .Lhvs_group
    li t0, HVS_SUM
    vxor $v00, $v00, $v00
    li t1, 32
.Lhvs_clear:
    sqv $v00, 0, 0, t0
    addiu t1, -1
    bnez t1, .Lhvs_clear
    addiu t0, 16
.Lhvs_group:
    move s0, a1
    li s4, W8_ACT
    li t0, 63
    jal DMAIn
    move t1, zero
    addiu a1, 64
    li t0, W8_ACT
    lqv $v16, 0, 0x00, t0
    lqv $v17, 0, 0x10, t0
    lqv $v18, 0, 0x20, t0
    lqv $v19, 0, 0x30, t0
    li s6, 4
    li a0, HVS_SUM
    move s0, s5
    li s4, W8_W0
    li t0, 1023
    jal DMAInAsync
    move t1, zero
    addiu s5, 1024
    li s3, W8_W0
    li s1, W8_W1
.Lhvs_chunk:
    jal DMAWaitIdle
    addiu s6, -1
    beqz s6, .Lhvs_loaded
    move s0, s5
    move s4, s1
    li t0, 1023
    jal DMAInAsync
    move t1, zero
    addiu s5, 1024
.Lhvs_loaded:
    move t8, s3
    li t9, W8_OUT
    beqz a3, .Lhvs_raw_pair
    li t6, 16
    HVS_Pair 0
    addiu t9, 8
.Lhvs_sum_pair:
    HVS_Pair 1
    bnez t6, .Lhvs_sum_pair
    addiu t9, 8
    # Drain precisely the last pair of this 32-row chunk.
    lw t0, -8(t9)
    lw t1, -4(t9)
    lw t2, 0(a0)
    lw t3, 4(a0)
    sra t0, t0, 8
    sra t1, t1, 8
    addu t0, t0, t2
    addu t1, t1, t3
    sw t0, 0(a0)
    sw t1, 4(a0)
    b .Lhvs_next
    addiu a0, 8
.Lhvs_raw_pair:
    HVS_Pair 0
    bnez t6, .Lhvs_raw_pair
    addiu t9, 8
    move s0, s2
    li s4, W8_OUT
    li t0, 127
    jal DMAOutAsync
    move t1, zero
    addiu s2, 128
.Lhvs_next:
    move t0, s3
    move s3, s1
    bnez s6, .Lhvs_chunk
    move s1, t0
    addiu a2, -1
    bnez a2, .Lhvs_group
    nop
    beqz a3, .Lhvs_drain
    move s0, s2
    li s4, HVS_SUM
    li t0, 511
    jal DMAOut
    move t1, zero
.Lhvs_drain:
    jal DMAWaitIdle
    nop
    jr s7
    move ra, s7

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.259
