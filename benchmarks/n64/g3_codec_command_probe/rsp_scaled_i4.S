/* Cached ACT paired Batch with experimental codec input slots.
 * Q6 per-tile floor is unchanged; the legacy Run command is retained. */
#include <rsp_queue.inc>
/* INT4 K64 full-width dots with Q0.15 tile scales and in-RSP Q6 accumulation.
 * Kernel contract: scalar signed dot D, S>0 signed Q15; tile=floor(D*S/512).
 * VMULF/VMACF + two VMADH reconstruct exact 48-bit 2*D*S, not a narrowed dot.
 * Output is BE planar low/high halves of signed32 Q6. Model startup checks an
 * absolute-sum bound so the signed high-word VADD can never saturate. */
/* Small commands cache <=512 activation columns. Wide commands reuse the
 * unused activation-cache tail for scales and group sums. The command-local
 * union is safe because its mode is fixed until the final DMA fence.
 * Legacy command 0 uses only the first 128 activation bytes. */
#define GV_ACT  (%lo(GV_STATE)+0x000)
#define GV_W0   (%lo(GV_STATE)+0x400)
#define GV_W1   (%lo(GV_STATE)+0x800)
#define GV_OUT  (%lo(GV_STATE)+0xC00)
#define GV_SUM  (%lo(GV_STATE)+0x0A0)
#define GV_M0   (%lo(GV_STATE)+0x080)
#define GV_M1   (%lo(GV_STATE)+0x090)
#define GV_CACHE_META (%lo(GV_STATE)+0xC80)
#define GV_CACHE_SUMS (%lo(GV_STATE)+0xCC0)
#define GV_PARAM (%lo(GV_STATE)+0xCE0)
#define GV_SUMS  (%lo(GV_STATE)+0x280)
#define GV_CONSTS (%lo(GV_CONST_DATA))
.set noreorder
.set at
.data
RSPQ_BeginOverlayHeader
 RSPQ_DefineCommand ScaledGemv_Run, 32
 RSPQ_DefineCommand ScaledGemv_Batch, 32
RSPQ_EndOverlayHeader
RSPQ_BeginSavedState
 .align 4
GV_STATE: .ds.b 0xD10
RSPQ_EndSavedState
.align 4
GV_CONST_DATA:
 .half 15,15,15,15,15,15,15,15
 .half 4096,4096,4096,4096,4096,4096,4096,4096
 .half 256,256,256,256,256,256,256,256
 .half 16,16,16,16,16,16,16,16
 .half 1,-1,16384,64,128,0,0,0
 .half 0,0x0f00,256,-512,8,0,0,0
.text
.macro unpack_4words off0, off1, off2, off3
    # Stage 4 vector loads to hide the 3-cycle load-use hazard
    lqv  $v03, 0, \off0, t8
    lqv  $v07, 0, \off1, t8
    lqv  $v11, 0, \off2, t8
    lqv  $v15, 0, \off3, t8

    # Nibble 0 (bits 0..3): $v03 is ready (4 cycles since load)
    vand  $v00, $v03, $v24
    vand  $v04, $v07, $v24
    vand  $v08, $v11, $v24
    vand  $v12, $v15, $v24

    # Nibble 1 (bits 4..7): issue multiply shifts
    vmudl $v01, $v03, $v25
    vmudl $v05, $v07, $v25
    vmudl $v09, $v11, $v25
    vmudl $v13, $v15, $v25

    # Mask Nibble 1: $v01 ready (4 cycles since vmudl)
    vand  $v01, $v01, $v24
    vand  $v05, $v05, $v24
    vand  $v09, $v09, $v24
    vand  $v13, $v13, $v24

    # Nibble 2 (bits 8..11): issue multiply shifts
    vmudl $v02, $v03, $v26
    vmudl $v06, $v07, $v26
    vmudl $v10, $v11, $v26
    vmudl $v14, $v15, $v26

    # Mask Nibble 2: $v02 ready (4 cycles since vmudl)
    vand  $v02, $v02, $v24
    vand  $v06, $v06, $v24
    vand  $v10, $v10, $v24
    vand  $v14, $v14, $v24

    # Nibble 3 (bits 12..15): final multiply shift
    vmudl $v03, $v03, $v27
    vmudl $v07, $v07, $v27
    vmudl $v11, $v11, $v27
    vmudl $v15, $v15, $v27
.endm

.macro unpack_preloaded
    # Nibble 0 (bits 0..3): $v03 is ready (4 cycles since load)
    vand  $v00, $v03, $v24
    vand  $v04, $v07, $v24
    vand  $v08, $v11, $v24
    vand  $v12, $v15, $v24

    # Nibble 1 (bits 4..7): issue multiply shifts
    vmudl $v01, $v03, $v25
    vmudl $v05, $v07, $v25
    vmudl $v09, $v11, $v25
    vmudl $v13, $v15, $v25

    # Mask Nibble 1: $v01 ready (4 cycles since vmudl)
    vand  $v01, $v01, $v24
    vand  $v05, $v05, $v24
    vand  $v09, $v09, $v24
    vand  $v13, $v13, $v24

    # Nibble 2 (bits 8..11): issue multiply shifts
    vmudl $v02, $v03, $v26
    vmudl $v06, $v07, $v26
    vmudl $v10, $v11, $v26
    vmudl $v14, $v15, $v26

    # Mask Nibble 2: $v02 ready (4 cycles since vmudl)
    vand  $v02, $v02, $v24
    vand  $v06, $v06, $v24
    vand  $v10, $v10, $v24
    vand  $v14, $v14, $v24

    # Nibble 3 (bits 12..15): final multiply shift
    vmudl $v03, $v03, $v27
    vmudl $v07, $v07, $v27
    vmudl $v11, $v11, $v27
    vmudl $v15, $v15, $v27
.endm

ScaledGemv_Run:
 # a0 weights,a1 int16 activation64,a2 running output,a3 rows(multiple32)
 # extra: Q15 scales, signed activation sum, add_to_output(0|1), reserved0
 move s5,a0
 move s2,a2
 move s7,ra
 srl s6,a3,5
 lw v0,CMD_ADDR(16,32)
 lw t2,CMD_ADDR(20,32)
 lw t0,CMD_ADDR(24,32)
 li t1,GV_PARAM
 sw t0,0(t1)
 sll t2,t2,3
 sw t2,4(t1)
 ctc2 zero,COP2_CTRL_VCO
 move s0,a1
 li s4,GV_ACT
 li t0,127
 move t1,zero
 jal DMAIn
 nop
 li t0,GV_CONSTS
 lqv $v24,0,0x00,t0
 lqv $v25,0,0x10,t0
 lqv $v26,0,0x20,t0
 lqv $v27,0,0x30,t0
 li t0,GV_ACT
 lqv $v16,0,0x00,t0
 lqv $v17,0,0x10,t0
 lqv $v18,0,0x20,t0
 lqv $v19,0,0x30,t0
 lqv $v20,0,0x40,t0
 lqv $v21,0,0x50,t0
 lqv $v22,0,0x60,t0
 lqv $v23,0,0x70,t0
 move s0,s5
 li s4,GV_W0
 li t0,1023
 move t1,zero
 jal DMAInAsync
 nop
 addiu s5,1024
 move s0,v0
 li s4,GV_M0
 li t0,7
 move t1,zero
 jal DMAInAsync
 nop
 addiu v0,8
 li s3,GV_W0
 li s1,GV_W1
 li v1,GV_M0
.Ls_chunk:
 jal DMAWaitIdle
 nop
 li t0,GV_PARAM
 lw t0,0(t0)
 beqz t0,.Ls_zero_sum
 nop
 move s0,s2
 li s4,GV_SUM
 li t0,127
 move t1,zero
 jal DMAIn
 nop
 b .Ls_sum_ready
 nop
.Ls_zero_sum:
 vxor $v00,$v00,$v00
 li t0,GV_SUM
 nop
 nop
 nop
 sqv $v00,0,0x00,t0
 sqv $v00,0,0x10,t0
 sqv $v00,0,0x20,t0
 sqv $v00,0,0x30,t0
 sqv $v00,0,0x40,t0
 sqv $v00,0,0x50,t0
 sqv $v00,0,0x60,t0
 sqv $v00,0,0x70,t0
.Ls_sum_ready:
 addiu t0,s6,-1
 beqz t0,.Ls_no_prefetch
 nop
 move s0,s5
 move s4,s1
 li t0,1023
 move t1,zero
 jal DMAInAsync
 nop
 addiu s5,1024
 move s0,v0
 li t0,GV_M0
 bne v1,t0,.Ls_prefetch_meta_ready
 li s4,GV_M0
 li s4,GV_M1
.Ls_prefetch_meta_ready:
 li t0,7
 move t1,zero
 jal DMAInAsync
 nop
 addiu v0,8
.Ls_no_prefetch:
 li t0,GV_PARAM
 lw t2,4(t0)
 sra t3,t2,16
 move t4,v1
 li t5,GV_SUM
 move t8,s3
 li t9,GV_OUT
 li t6,4
.Ls_block:
    unpack_4words 0x00, 0x10, 0x20, 0x30
    vmudh $v28, $v00, $v16.e0
    vmadh $v28, $v01, $v16.e1
    vmadh $v28, $v02, $v16.e2
    vmadh $v28, $v03, $v16.e3
    vmadh $v28, $v04, $v16.e4
    vmadh $v28, $v05, $v16.e5
    vmadh $v28, $v06, $v16.e6
    vmadh $v28, $v07, $v16.e7
    vmadh $v28, $v08, $v17.e0
    vmadh $v28, $v09, $v17.e1
    vmadh $v28, $v10, $v17.e2
    vmadh $v28, $v11, $v17.e3
    vmadh $v28, $v12, $v17.e4
    vmadh $v28, $v13, $v17.e5
    vmadh $v28, $v14, $v17.e6
    vmadh $v28, $v15, $v17.e7
    vsar $v29, COP2_ACC_MD
    vsar $v30, COP2_ACC_HI
    unpack_4words 0x40, 0x50, 0x60, 0x70
    vmudh $v28, $v00, $v18.e0
    vmadh $v28, $v01, $v18.e1
    vmadh $v28, $v02, $v18.e2
    vmadh $v28, $v03, $v18.e3
    vmadh $v28, $v04, $v18.e4
    vmadh $v28, $v05, $v18.e5
    vmadh $v28, $v06, $v18.e6
    vmadh $v28, $v07, $v18.e7
    vmadh $v28, $v08, $v19.e0
    vmadh $v28, $v09, $v19.e1
    vmadh $v28, $v10, $v19.e2
    vmadh $v28, $v11, $v19.e3
    vmadh $v28, $v12, $v19.e4
    vmadh $v28, $v13, $v19.e5
    vmadh $v28, $v14, $v19.e6
    vmadh $v28, $v15, $v19.e7
    vsar $v28, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v29, $v29, $v28
    vadd  $v30, $v30, $v31
    unpack_4words 0x80, 0x90, 0xa0, 0xb0
    vmudh $v28, $v00, $v20.e0
    vmadh $v28, $v01, $v20.e1
    vmadh $v28, $v02, $v20.e2
    vmadh $v28, $v03, $v20.e3
    vmadh $v28, $v04, $v20.e4
    vmadh $v28, $v05, $v20.e5
    vmadh $v28, $v06, $v20.e6
    vmadh $v28, $v07, $v20.e7
    vmadh $v28, $v08, $v21.e0
    vmadh $v28, $v09, $v21.e1
    vmadh $v28, $v10, $v21.e2
    vmadh $v28, $v11, $v21.e3
    vmadh $v28, $v12, $v21.e4
    vmadh $v28, $v13, $v21.e5
    vmadh $v28, $v14, $v21.e6
    vmadh $v28, $v15, $v21.e7
    vsar $v28, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v29, $v29, $v28
    vadd  $v30, $v30, $v31
    unpack_4words 0xc0, 0xd0, 0xe0, 0xf0
    vmudh $v28, $v00, $v22.e0
    vmadh $v28, $v01, $v22.e1
    vmadh $v28, $v02, $v22.e2
    vmadh $v28, $v03, $v22.e3
    vmadh $v28, $v04, $v22.e4
    vmadh $v28, $v05, $v22.e5
    vmadh $v28, $v06, $v22.e6
    vmadh $v28, $v07, $v22.e7
    vmadh $v28, $v08, $v23.e0
    vmadh $v28, $v09, $v23.e1
    vmadh $v28, $v10, $v23.e2
    vmadh $v28, $v11, $v23.e3
    vmadh $v28, $v12, $v23.e4
    vmadh $v28, $v13, $v23.e5
    vmadh $v28, $v14, $v23.e6
    vmadh $v28, $v15, $v23.e7
    vsar $v28, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v29, $v29, $v28
    vadd  $v30, $v30, $v31

 # Correct nibble zero-point in vector lanes, preserving full signed32 D.
 vxor $v00,$v00,$v00
 mtc2 t2,$v08.e0
 mtc2 t3,$v09.e0
 li t0,GV_CONSTS
 lqv $v07,0,0x40,t0
 lhu t7,0(t4)
 mtc2 t7,$v03.e0
 vsubc $v29,$v29,$v08.e0
 vsub $v30,$v30,$v09.e0
 vor $v01,$v00,$v07.e1
 vor $v02,$v00,$v07.e0
 nop
 nop
 vlt $v06,$v29,$v00
 vmrg $v02,$v02,$v00
 ctc2 zero,COP2_CTRL_VCO
 nop
 nop
 vadd $v30,$v30,$v02
 lqv $v04,0,0x00,t5
 lqv $v05,0,0x10,t5
 nop
 vmulf $v28,$v29,$v03.e0
 vmacf $v28,$v01,$v07.e2  # remove VMULF +0x8000 rounding bias
 vmadh $v28,$v30,$v03.e0
 vmadh $v28,$v30,$v03.e0 # ACC = 2*D*S, exact
 vsar $v08,COP2_ACC_LO
 vsar $v09,COP2_ACC_MD
 vsar $v10,COP2_ACC_HI
 addiu t4,2
 addiu t8,256
 addiu t6,-1
 # Arithmetic ACC>>10, a signed32 Q6 value. Logical split is endian independent.
 vmudn $v11,$v09,$v07.e3
 vmudl $v12,$v08,$v07.e3
 vmudn $v13,$v10,$v07.e3
 vmudl $v14,$v09,$v07.e3
 nop
 vor $v11,$v11,$v12
 nop
 vor $v13,$v13,$v14
 nop
 vaddc $v11,$v11,$v04
 nop
 vadd $v13,$v13,$v05
 nop
 sqv $v11,0,0x00,t9
 nop
 nop
 sqv $v13,0,0x10,t9
 addiu t5,32
 addiu t9,32
 bnez t6,.Ls_block
 nop
 move s0,s2
 li s4,GV_OUT
 li t0,127
 move t1,zero
 jal DMAOutAsync
 nop
 addiu s2,128
 move t0,s3
 move s3,s1
 move s1,t0
 li t0,GV_M0
 bne v1,t0,.Ls_meta_swapped
 li v1,GV_M0
 li v1,GV_M1
.Ls_meta_swapped:
 addiu s6,-1
 bnez s6,.Ls_chunk
 nop
 jal DMAWaitIdle
 nop
 move ra,s7
 jr ra
 nop

ScaledGemv_Batch:
 move s7, ra
 lw v0, CMD_ADDR(16, 32)
 lw t0, CMD_ADDR(20, 32)
 lw t1, CMD_ADDR(24, 32)

 sll t2, a3, 5
 srl t3, a3, 2
 srl s6, a3, 5

 li t4, GV_PARAM
 sw a0, 0(t4)
 sw a1, 4(t4)
 sw a2, 8(t4)
 sw v0, 12(t4)
 sw t2, 16(t4)
 sw t3, 20(t4)
 sw t1, 24(t4)
 sw s6, 28(t4)
 sltiu a3, t1, 9             # a3 is dead after saving row geometry
 sw a3, 32(t4)
 beqz a3, .Lcache_sums_wide
 li s4, GV_SUMS
 li s4, GV_CACHE_SUMS
.Lcache_sums_wide:
 move s0, t0
 sll t0, t1, 2
 addi t0, -1
 move t1, zero
 jal DMAIn
 nop

 li t4, GV_PARAM
 beqz a3, .Lcache_input_ready
 nop
 lw s0, 4(t4)
 li s4, GV_ACT
 lw t0, 24(t4)
 sll t0, t0, 7
 addiu t0, t0, -1
 move t1, zero
 jal DMAIn
 nop
.Lcache_input_ready:
 ctc2 zero, COP2_CTRL_VCO

 li t0, GV_CONSTS
 lqv $v24, 0, 0x00, t0
 lqv $v25, 0, 0x10, t0
 lqv $v26, 0, 0x20, t0
 lqv $v27, 0, 0x30, t0

 move s2, zero

.Lbatch_chunk_loop:
 # Same DMA_BUSY|DMA_FULL completion predicate as SDK DMAWaitIdle.
.Lbatch_chunk_wait_idle:
 mfc0 t2, COP0_SP_STATUS
 andi t2, t2, (SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL)
 bnez t2, .Lbatch_chunk_wait_idle
 nop
 vxor $v00, $v00, $v00
 li t0, GV_OUT
 sqv $v00, 0, 0x00, t0
 sqv $v00, 0, 0x10, t0
 sqv $v00, 0, 0x20, t0
 sqv $v00, 0, 0x30, t0
 sqv $v00, 0, 0x40, t0
 sqv $v00, 0, 0x50, t0
 sqv $v00, 0, 0x60, t0
 sqv $v00, 0, 0x70, t0

 li t4, GV_PARAM
 lw a0, 0(t4)
 sll t0, s2, 10
 addu s5, a0, t0

 lw v0, 12(t4)
 sll t0, s2, 3
 addu v0, v0, t0

 lw a1, 4(t4)
 li k1, GV_SUMS
 beqz a3, .Lcache_chunk_ready
 li v1, GV_M0
 li a1, GV_ACT
 li k1, GV_CACHE_SUMS
 li v1, GV_CACHE_META
.Lcache_chunk_ready:
 lw s6, 24(t4)

 # Control keeps the production ping-pong prefetch.
#if CODEC_FORMAT == 0
 move s0, s5
 li s4, GV_W0
 li t0, 1023
 move t1, zero
 jal DMAInAsync
 nop
#endif

 # One 2D DMA fetches four row scales for every K group.
 # SDK t1 is RDRAM pitch (rows/4 bytes), not hardware skip.
 move s0, v0
 move s4, v1
 lw t1, 20(t4)
 lw t0, 24(t4)
 addiu t0, t0, -1
 sll t0, t0, 12
 ori t0, t0, 7                # width 8, height = K groups
 jal DMAInAsync
 nop

#if CODEC_FORMAT == 0
 lw t2, 16(t4)
 addu s5, s5, t2
#else
 # Prime the first header. Subsequent headers are prefetched after decode,
 # while the current group's GEMV reads only W0.
 move s0,s5
 li s4,GV_W1
 li t0,15
 move t1,zero
 jal DMAInAsync
 nop
#endif

 li s3, GV_W0
 li k0, GV_W1

.Lbatch_group_loop:
 bnez a3, .Lcache_group_load
 move t0, a1
 move s0, a1
 li s4, GV_ACT
 li t0, 127
 move t1, zero
 jal DMAIn
 nop
 li t0, GV_ACT
.Lcache_group_load:
 move s1, t0                 # this group activation address, DMEM
 addiu a1, 128
 lqv $v16, 0, 0x00, t0
 lqv $v17, 0, 0x10, t0
 lqv $v18, 0, 0x20, t0
 lqv $v19, 0, 0x30, t0
 lqv $v20, 0, 0x40, t0
 lqv $v21, 0, 0x50, t0
 lqv $v22, 0, 0x60, t0
 lqv $v23, 0, 0x70, t0

 # Fill the scalar status-load latency with next-transfer setup.
.Lbatch_group_wait_idle:
 mfc0 t2, COP0_SP_STATUS
 addiu t0, s6, -1
 move s0, s5
 andi t2, t2, (SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL)
 bnez t2, .Lbatch_group_wait_idle
 nop
#if CODEC_FORMAT == 0
 beqz t0, .Lbatch_no_prefetch
 move s4, k0
 li t0, 1023
 move t1, zero
 jal DMAInAsync
 nop
 li t4, GV_PARAM
 lw t2, 16(t4)
 addu s5, s5, t2

.Lbatch_no_prefetch:
#else
 # Fixed 1040-byte slots: 16-byte header, then a padded variable payload.
 # The prefetched header survives payload DMA in W1; raw goes to W0.
 li t4,GV_W1
 lhu t0,0(t4)
 lbu t2,2(t4)
 addiu s0,s5,16
 addiu s5,s5,1040
 li s4,GV_W1
 addiu s4,s4,16
 beqz t2,.Lcodec_target_ready
 addiu t0,t0,-1
 li s4,GV_W0
.Lcodec_target_ready:
 move t1,zero
 jal DMAIn
 nop
 li t4,GV_W1
 lbu t2,2(t4)
 bnez t2,.Lcodec_done
 nop
 li t0,0
 li s4,GV_W0
 li t7,GV_W1
.Lcodec_pair:
 jal .Ldecode_symbol
 nop
 move t6,v0
 jal .Ldecode_symbol
 nop
 xori v0,v0,8
 sll v0,v0,4
 or v0,v0,t6
 sb v0,0(s4)
 addiu s4,s4,1
 bne s4,t7,.Lcodec_pair
 nop
.Lcodec_done:
 # W1 is dead after decode, so issue the next header before GEMV. The next
 # group waits for it before reading; never fetch past the final slot.
 addiu t0,s6,-1
 beqz t0,.Lcodec_no_prefetch
 move s0,s5
 li s4,GV_W1
 li t0,15
 move t1,zero
 jal DMAInAsync
 nop
.Lcodec_no_prefetch:
#endif
 lw t2, 0(k1)
 addiu k1, 4
 sll t2, t2, 3
 sra t3, t2, 16

 # Paired-byte 32x64 body; preserve s2/s3/s5/s6/s7, k0/k1,
 # v1, a1 and a3 across it. s1 is the current activation DMEM pointer.
 move s0, s3
 li t9, GV_OUT                 # prior planar output
 li a2, GV_OUT                 # output, in place
 move s4, v1                   # four per-8-row scales
 li t0, GV_CONSTS
 lqv $v24, 0, 0x50, t0
 mtc2 t2, $v24.e5              # 8 * sum activation, low half
 mtc2 t3, $v24.e6              # 8 * sum activation, high half
 .align 3
 .word 0x26080000
 .word 0x26290000
 .word 0x34020002
 .word 0xca003000
 .word 0xca013001
 .word 0xca023002
 .word 0xca033003
 .word 0x340a0004
 .word 0x4b18c786
 .word 0x4b380028
 .word 0xc9043004
 .word 0x4b380868
 .word 0xc9053005
 .word 0x4b3810a8
 .word 0xc9063006
 .word 0x4b3818e8
 .word 0xc9073007
 .word 0x4b382128
 .word 0xc9083008
 .word 0x4b382968
 .word 0xc9093009
 .word 0x4b3831a8
 .word 0xc90a300a
 .word 0x4b3839e8
 .word 0xc90b300b
 .word 0x4b384228
 .word 0xc90c300c
 .word 0x4b384a68
 .word 0xc90d300d
 .word 0x4b3852a8
 .word 0xc90e300e
 .word 0x4b385ae8
 .word 0xc90f300f
 .word 0x4b386328
 .word 0xc9392000
 .word 0x4b386b68
 .word 0xc93a2001
 .word 0x4b3873a8
 .word 0x25080080
 .word 0x4b387be8
 .word 0x25290020
 .word 0x4a1ef7ea
 .word 0x4b1907ce
 .word 0x4b390fce
 .word 0xc9003000
 .word 0x4b5917ce
 .word 0xc9013001
 .word 0x4b791fce
 .word 0xc9023002
 .word 0x4b9927ce
 .word 0xc9033003
 .word 0x4bb92fce
 .word 0x254affff
 .word 0x4bd937ce
 .word 0x4bf93fce
 .word 0x4b1a47ce
 .word 0x4b3a4fce
 .word 0x4b5a57ce
 .word 0x4b7a5fce
 .word 0x4b9a67ce
 .word 0x4bba6fce
 .word 0x4bda77ce
 .word 0x4bfa7fce
 .word 0x4b40079d
 .word 0x1540ffc8
 .word 0x00000000
 .word 0x968b0000
 .word 0x4b20065d
 .word 0x968c0002
 .word 0x4b00069d
 .word 0xca003000
 .word 0x4b58f7c4
 .word 0x316d01ff
 .word 0x000d69c0
 .word 0x4b58cfce
 .word 0x000b7242
 .word 0x4b58d74f
 .word 0xca013001
 .word 0x4b40071d
 .word 0xca023002
 .word 0xca033003
 .word 0x318f01ff
 .word 0x000f79c0
 .word 0x4b78e7c6
 .word 0x000cc242
 .word 0x4b78efcf
 .word 0x4b1007c8
 .word 0xca003004
 .word 0x4b300fc8
 .word 0xca013005
 .word 0x4b5017c8
 .word 0xca023006
 .word 0x4b701fc8
 .word 0xca033007
 .word 0x4b9007c8
 .word 0xca003008
 .word 0x4bb00fc8
 .word 0xca013009
 .word 0x4bd017c8
 .word 0xca02300a
 .word 0x4bf01fc8
 .word 0xca03300b
 .word 0x4b1107c8
 .word 0xca00300c
 .word 0x4b310fc8
 .word 0xca01300d
 .word 0x4b5117c8
 .word 0xca02300e
 .word 0x4b711fc8
 .word 0xca03300f
 .word 0x4b9107c8
 .word 0xca003010
 .word 0x4bb10fc8
 .word 0xca013011
 .word 0x4bd117c8
 .word 0xca023012
 .word 0x4bf11fc8
 .word 0xca033013
 .word 0x4b1207c8
 .word 0xca003014
 .word 0x4b320fc8
 .word 0xca013015
 .word 0x4b5217c8
 .word 0xca023016
 .word 0x4b721fc8
 .word 0xca033017
 .word 0x4b9207c8
 .word 0xca003018
 .word 0x4bb20fc8
 .word 0xca013019
 .word 0x4bd217c8
 .word 0xca02301a
 .word 0x4bf21fc8
 .word 0xca03301b
 .word 0x4b1307c8
 .word 0xca00301c
 .word 0x4b330fc8
 .word 0xca01301d
 .word 0x4b5317c8
 .word 0xca02301e
 .word 0x4b731fc8
 .word 0xca03301f
 .word 0x4b9307c8
 .word 0xca003020
 .word 0x4bb30fc8
 .word 0xca013021
 .word 0x4bd317c8
 .word 0xca023022
 .word 0x4bf31fc8
 .word 0xca033023
 .word 0x4b1407c8
 .word 0xca003024
 .word 0x4b340fc8
 .word 0xca013025
 .word 0x4b5417c8
 .word 0xca023026
 .word 0x4b741fc8
 .word 0xca033027
 .word 0x4b9407c8
 .word 0xca003028
 .word 0x4bb40fc8
 .word 0xca013029
 .word 0x4bd417c8
 .word 0xca02302a
 .word 0x4bf41fc8
 .word 0xca03302b
 .word 0x4b1507c8
 .word 0xca00302c
 .word 0x4b350fc8
 .word 0xca01302d
 .word 0x4b5517c8
 .word 0xca02302e
 .word 0x4b751fc8
 .word 0xca03302f
 .word 0x4b9507c8
 .word 0xca003030
 .word 0x4bb50fc8
 .word 0xca013031
 .word 0x4bd517c8
 .word 0xca023032
 .word 0x4bf51fc8
 .word 0xca033033
 .word 0x4b1607c8
 .word 0xca003034
 .word 0x4b360fc8
 .word 0xca013035
 .word 0x4b5617c8
 .word 0xca023036
 .word 0x4b761fc8
 .word 0xca033037
 .word 0x4b9607c8
 .word 0xca003038
 .word 0x4bb60fc8
 .word 0xca013039
 .word 0x4bd617c8
 .word 0xca02303a
 .word 0x4bf61fc8
 .word 0xca03303b
 .word 0x4b1707c8
 .word 0xca00303c
 .word 0x4b370fc8
 .word 0xca01303d
 .word 0x4b5717c8
 .word 0xca02303e
 .word 0x4b771fc8
 .word 0xca03303f
 .word 0x4b9707c8
 .word 0xc9003000
 .word 0x4bb70fc8
 .word 0xc9013001
 .word 0x4bd717c8
 .word 0xc9023002
 .word 0x4bf71fc8
 .word 0xc9033003
 .word 0x25100000
 .word 0x4b40079d
 .word 0x26940004
 .word 0x4b20065d
 .word 0x488dd800
 .word 0x4b00069d
 .word 0x2442ffff
 .word 0xcb242000
 .word 0x4b98f7c4
 .word 0x488ed900
 .word 0x4b98cfce
 .word 0x00000000
 .word 0x4b98d38f
 .word 0xcb252001
 .word 0x4b40031d
 .word 0x488f7800
 .word 0x4bb8e715
 .word 0x27390040
 .word 0x4bd8ef51
 .word 0xcb28207e
 .word 0x48987900
 .word 0x4b1be7c4
 .word 0x4b1befcd
 .word 0xcb29207f
 .word 0x4b3be7ce
 .word 0x4b3be9cf
 .word 0x4b40019d
 .word 0x4b0f67c4
 .word 0x4b0f77cd
 .word 0x4b2f67ce
 .word 0x4b2f72cf
 .word 0x4b40029d
 .word 0x4a043194
 .word 0x4a0539d0
 .word 0x26290000
 .word 0x4a085294
 .word 0x4a095ad0
 .word 0xe8c62000
 .word 0xe8c72001
 .word 0x24c60040
 .word 0xe8ca207e
 .word 0x1440ff07
 .word 0xe8cb207f

#if CODEC_FORMAT == 0
 move t0, s3
 move s3, k0
 move k0, t0
#endif

 addiu v1, v1, 8             # next K group in the strided-DMA slab
 addiu s6, -1
 bnez s6, .Lbatch_group_loop
 nop

 li t4, GV_PARAM
 lw a2, 8(t4)
 sll t0, s2, 7
 addu s0, a2, t0
 li s4, GV_OUT
 li t0, 127
 move t1, zero
 jal DMAOutAsync
 nop

 addiu s2, 1
 lw t0, 28(t4)
 bne s2, t0, .Lbatch_chunk_loop
 nop

 jal DMAWaitIdle
 nop
 move ra, s7
 jr ra
 nop

#if CODEC_FORMAT != 0
# t0 = bit offset, v0 = decoded unsigned Q4 code. The encoded stream is
# MSB-first; an extra harmless read can land in the separate codebook area.
.Ldecode_symbol:
 srl t1,t0,3
 li t5,GV_W1
 addiu t5,t5,16
 addu t1,t1,t5
 lbu t2,0(t1)
 lbu t3,1(t1)
 sll t2,t2,8
 or t2,t2,t3
 andi t3,t0,7
 li t4,13
 subu t4,t4,t3
 srlv t2,t2,t4
 andi t2,t2,7
 addiu t0,t0,3
#if CODEC_FORMAT == 2
 sll v0,t2,1
 jr ra
 nop
#else
 li t4,7
 beq t2,t4,.Ldecode_escape
 nop
 li t5,GV_W1
 addiu t5,t5,3
 addu t2,t2,t5
 lbu v0,0(t2)
 jr ra
 nop
.Ldecode_escape:
 srl t1,t0,3
 li t5,GV_W1
 addiu t5,t5,16
 addu t1,t1,t5
 lbu t2,0(t1)
 lbu t3,1(t1)
 sll t2,t2,8
 or t2,t2,t3
 andi t3,t0,7
 li t4,12
 subu t4,t4,t3
 srlv v0,t2,t4
 andi v0,v0,15
 addiu t0,t0,4
 jr ra
 nop
#endif
#endif
