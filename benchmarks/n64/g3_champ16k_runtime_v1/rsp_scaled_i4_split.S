/* SOL5 cached ACT candidate: retain fixed cache mode in Batch a3.
 * ABI and Q6 per-tile floor are unchanged. Original Run remains available. */
#include <rsp_queue.inc>
/* INT4 K64 full-width dots with Q0.15 tile scales and in-RSP Q6 accumulation.
 * Kernel contract: scalar signed dot D, S>0 signed Q15; tile=floor(D*S/512).
 * VMULF/VMACF + two VMADH reconstruct exact 48-bit 2*D*S, not a narrowed dot.
 * Output is BE planar low/high halves of signed32 Q6. Model startup checks an
 * absolute-sum bound so the signed high-word VADD can never saturate. */
/* D256 and D512 use the shipped ping-pong weight-bank layout byte-for-byte;
 * D256 uses only half of the activation-group capacity.
 * D640 caches ten 128-byte activation groups; DMEM cannot simultaneously
 * hold those 1,280 bytes and TWO 1,024-byte weight banks plus output and
 * per-group scales. D640 Batch therefore serializes weights in W0, reusing
 * the otherwise idle W1 region for Batch output, metadata, and parameters.
 * Legacy Run keeps both weight banks; its parameters live in the unused
 * activation tail and its separate output stays beyond W1.
 * The command-local union is safe through the final DMA fence. */
#ifndef E_D_CFG
#define E_D_CFG 512
#endif
#if E_D_CFG == 640
#define GV_ACT  (%lo(GV_STATE)+0x000)
#define GV_W0   (%lo(GV_STATE)+0x500)
#define GV_W1   (%lo(GV_STATE)+0x900)
#define GV_OUT  (%lo(GV_STATE)+0xD00) /* Run only */
#define GV_SUM  (%lo(GV_STATE)+0x0A0)
#define GV_M0   (%lo(GV_STATE)+0x080)
#define GV_M1   (%lo(GV_STATE)+0x090)
#define GV_BATCH_OUT (%lo(GV_STATE)+0x900)
#define GV_CACHE_META (%lo(GV_STATE)+0x980)
#define GV_CACHE_SUMS (%lo(GV_STATE)+0x9D0)
#define GV_PARAM (%lo(GV_STATE)+0xA00)
#define GV_RUN_PARAM (%lo(GV_STATE)+0x200)
#define GV_SUMS  (%lo(GV_STATE)+0xA40)
#define GV_CACHE_GROUP_CUTOFF 11
#define GV_STATE_BYTES 0xD80
#elif E_D_CFG == 512 || E_D_CFG == 256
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
#define GV_BATCH_OUT GV_OUT
#define GV_RUN_PARAM GV_PARAM
#define GV_CACHE_GROUP_CUTOFF 9
#define GV_STATE_BYTES 0xD10
#else
#error "G3 scaled RSP overlay supports only E_D_CFG 256, 512 or 640"
#endif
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
GV_STATE: .ds.b GV_STATE_BYTES
RSPQ_EndSavedState
.align 4
GV_CONST_DATA:
 .half 15,15,15,15,15,15,15,15
 .half 4096,4096,4096,4096,4096,4096,4096,4096
 .half 256,256,256,256,256,256,256,256
 .half 16,16,16,16,16,16,16,16
 .half 1,-1,16384,64,128,0,0,0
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
 li t1,GV_RUN_PARAM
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
 li t0,GV_RUN_PARAM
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
 li t0,GV_RUN_PARAM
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

 # Optional CPU row split: high half holds the original matrix stride.
 # A zero high half preserves the standard batch-command ABI.
 srl t2, a3, 16
 bnez t2, .Lbatch_have_stride
 nop
 move t2, a3
.Lbatch_have_stride:
 srl t3, t2, 2
 sll t2, t2, 5
 andi a3, a3, 0xffff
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
 sltiu a3, t1, GV_CACHE_GROUP_CUTOFF             # a3 is dead after saving row geometry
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
 li t0, GV_BATCH_OUT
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

 move s0, s5
 li s4, GV_W0
 li t0, 1023
 move t1, zero
 jal DMAInAsync
 nop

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

 lw t2, 16(t4)
 addu s5, s5, t2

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
#if E_D_CFG == 512 || E_D_CFG == 256
 beqz t0, .Lbatch_no_prefetch
 move s4, k0
 li t0, 1023
 move t1, zero
 jal DMAInAsync
 nop
 li t4, GV_PARAM
 lw t2, 16(t4)
 addu s5, s5, t2
#endif


.Lbatch_no_prefetch:
 lw t2, 0(k1)
 addiu k1, 4
 sll t2, t2, 3
 sra t3, t2, 16

 move t4, v1
 li t5, GV_BATCH_OUT
 move t8, s3
 li t9, GV_BATCH_OUT
 li t6, 4
 lhu t7, 0(t4)              # first scale; later scales arrive in the store tail
 lqv $v03, 0, 0x00, t8
 lqv $v07, 0, 0x10, t8
 lqv $v11, 0, 0x20, t8
 lqv $v15, 0, 0x30, t8
 .align 3
.Lbatch_inner_block:
#if 1 /* T-23 w1: 823 -> 803 Ares cycles/32x64 tile; opt-in overlay */
 .word 0x4a181828 /* vand  $v00, $v03, $v24 */
 .word 0x4a183928 /* vand  $v04, $v07, $v24 */
 .word 0x4a185a28 /* vand  $v08, $v11, $v24 */
 .word 0x4a187b28 /* vand  $v12, $v15, $v24 */
 .word 0x4a191844 /* vmudl $v01, $v03, $v25 */
 .word 0x4a193944 /* vmudl $v05, $v07, $v25 */
 .word 0x4a195a44 /* vmudl $v09, $v11, $v25 */
 .word 0x4a197b44 /* vmudl $v13, $v15, $v25 */
 .word 0x4a180868 /* vand  $v01, $v01, $v24 */
 .word 0x4a182968 /* vand  $v05, $v05, $v24 */
 .word 0x31e801ff /* andi t0, t7, 511 */
 .word 0x4a184a68 /* vand  $v09, $v09, $v24 */
 .word 0x4a186b68 /* vand  $v13, $v13, $v24 */
 .word 0x4a1a1884 /* vmudl $v02, $v03, $v26 */
 .word 0x4a1a3984 /* vmudl $v06, $v07, $v26 */
 .word 0x4a1a5a84 /* vmudl $v10, $v11, $v26 */
 .word 0x4a1a7b84 /* vmudl $v14, $v15, $v26 */
 .word 0x4a1810a8 /* vand  $v02, $v02, $v24 */
 .word 0x4a1831a8 /* vand  $v06, $v06, $v24 */
 .word 0x4a1852a8 /* vand  $v10, $v10, $v24 */
 .word 0x4a1873a8 /* vand  $v14, $v14, $v24 */
 .word 0x4a1b18c4 /* vmudl $v03, $v03, $v27 */
 .word 0x4a1b39c4 /* vmudl $v07, $v07, $v27 */
 .word 0x4a1b5ac4 /* vmudl $v11, $v11, $v27 */
 .word 0x4a1b7bc4 /* vmudl $v15, $v15, $v27 */
 .word 0x4b100707 /* vmudh $v28, $v00, $v16.e0 */
 .word 0x4b300f0f /* vmadh $v28, $v01, $v16.e1 */
 .word 0x4b50170f /* vmadh $v28, $v02, $v16.e2 */
 .word 0x4b701f0f /* vmadh $v28, $v03, $v16.e3 */
 .word 0x4b90270f /* vmadh $v28, $v04, $v16.e4 */
 .word 0x4bb02f0f /* vmadh $v28, $v05, $v16.e5 */
 .word 0x4bd0370f /* vmadh $v28, $v06, $v16.e6 */
 .word 0x4bf03f0f /* vmadh $v28, $v07, $v16.e7 */
 .word 0x4b11470f /* vmadh $v28, $v08, $v17.e0 */
 .word 0x4b314f0f /* vmadh $v28, $v09, $v17.e1 */
 .word 0xcb032004 /* lqv $v03, 0, 0x40, t8 */
 .word 0x4b51570f /* vmadh $v28, $v10, $v17.e2 */
 .word 0x4b715f0f /* vmadh $v28, $v11, $v17.e3 */
 .word 0x4b91670f /* vmadh $v28, $v12, $v17.e4 */
 .word 0xcb0b2006 /* lqv $v11, 0, 0x60, t8 */
 .word 0x4a181828 /* vand  $v00, $v03, $v24 */
 .word 0x4bb16f0f /* vmadh $v28, $v13, $v17.e5 */
 .word 0x4bd1770f /* vmadh $v28, $v14, $v17.e6 */
 .word 0xcb072005 /* lqv $v07, 0, 0x50, t8 */
 .word 0x4bf17f0f /* vmadh $v28, $v15, $v17.e7 */
 .word 0x4b00079d /* vsar $v30, COP2_ACC_HI */
 .word 0xcb0f2007 /* lqv $v15, 0, 0x70, t8 */
 .word 0x4b20075d /* vsar $v29, COP2_ACC_MD */
 .word 0x4a183928 /* vand  $v04, $v07, $v24 */
 .word 0x4a185a28 /* vand  $v08, $v11, $v24 */
 .word 0x4a187b28 /* vand  $v12, $v15, $v24 */
 .word 0x258c0002 /* addiu t4, 2 */
 .word 0x4a191844 /* vmudl $v01, $v03, $v25 */
 .word 0x4a193944 /* vmudl $v05, $v07, $v25 */
 .word 0x4a195a44 /* vmudl $v09, $v11, $v25 */
 .word 0x4a197b44 /* vmudl $v13, $v15, $v25 */
 .word 0x4a180868 /* vand  $v01, $v01, $v24 */
 .word 0x4a182968 /* vand  $v05, $v05, $v24 */
 .word 0x4a184a68 /* vand  $v09, $v09, $v24 */
 .word 0x000841c0 /* sll t0, t0, 7 */
 .word 0x4a186b68 /* vand  $v13, $v13, $v24 */
 .word 0x4a1a1884 /* vmudl $v02, $v03, $v26 */
 .word 0x4a1a3984 /* vmudl $v06, $v07, $v26 */
 .word 0x4a1a5a84 /* vmudl $v10, $v11, $v26 */
 .word 0x4a1a7b84 /* vmudl $v14, $v15, $v26 */
 .word 0x4a1810a8 /* vand  $v02, $v02, $v24 */
 .word 0x4a1831a8 /* vand  $v06, $v06, $v24 */
 .word 0x4a1852a8 /* vand  $v10, $v10, $v24 */
 .word 0x4a1873a8 /* vand  $v14, $v14, $v24 */
 .word 0x4a1b18c4 /* vmudl $v03, $v03, $v27 */
 .word 0x4a1b39c4 /* vmudl $v07, $v07, $v27 */
 .word 0x4a1b5ac4 /* vmudl $v11, $v11, $v27 */
 .word 0x4a1b7bc4 /* vmudl $v15, $v15, $v27 */
 .word 0x4b120707 /* vmudh $v28, $v00, $v18.e0 */
 .word 0x4b320f0f /* vmadh $v28, $v01, $v18.e1 */
 .word 0x4b52170f /* vmadh $v28, $v02, $v18.e2 */
 .word 0x4b721f0f /* vmadh $v28, $v03, $v18.e3 */
 .word 0xcb032008 /* lqv $v03, 0, 0x80, t8 */
 .word 0x4b92270f /* vmadh $v28, $v04, $v18.e4 */
 .word 0x4bb22f0f /* vmadh $v28, $v05, $v18.e5 */
 .word 0x4bd2370f /* vmadh $v28, $v06, $v18.e6 */
 .word 0x4bf23f0f /* vmadh $v28, $v07, $v18.e7 */
 .word 0x4b13470f /* vmadh $v28, $v08, $v19.e0 */
 .word 0x4b334f0f /* vmadh $v28, $v09, $v19.e1 */
 .word 0x4b53570f /* vmadh $v28, $v10, $v19.e2 */
 .word 0x4b735f0f /* vmadh $v28, $v11, $v19.e3 */
 .word 0x4b93670f /* vmadh $v28, $v12, $v19.e4 */
 .word 0xcb0b200a /* lqv $v11, 0, 0xa0, t8 */
 .word 0x4bb36f0f /* vmadh $v28, $v13, $v19.e5 */
 .word 0x4bd3770f /* vmadh $v28, $v14, $v19.e6 */
 .word 0x4bf37f0f /* vmadh $v28, $v15, $v19.e7 */
 .word 0x4b20071d /* vsar $v28, COP2_ACC_MD */
 .word 0xcb0f200b /* lqv $v15, 0, 0xb0, t8 */
 .word 0x4b0007dd /* vsar $v31, COP2_ACC_HI */
 .word 0xcb072009 /* lqv $v07, 0, 0x90, t8 */
 .word 0x4a1cef54 /* vaddc $v29, $v29, $v28 */
 .word 0x4a1ff790 /* vadd  $v30, $v30, $v31 */
 .word 0x4a181828 /* vand  $v00, $v03, $v24 */
 .word 0x4a183928 /* vand  $v04, $v07, $v24 */
 .word 0x000f7a42 /* srl t7, t7, 9 */
 .word 0x4a185a28 /* vand  $v08, $v11, $v24 */
 .word 0x4a187b28 /* vand  $v12, $v15, $v24 */
 .word 0x4a191844 /* vmudl $v01, $v03, $v25 */
 .word 0x4a193944 /* vmudl $v05, $v07, $v25 */
 .word 0x4a195a44 /* vmudl $v09, $v11, $v25 */
 .word 0x4a197b44 /* vmudl $v13, $v15, $v25 */
 .word 0x4a180868 /* vand  $v01, $v01, $v24 */
 .word 0x4a182968 /* vand  $v05, $v05, $v24 */
 .word 0x4a184a68 /* vand  $v09, $v09, $v24 */
 .word 0x4a186b68 /* vand  $v13, $v13, $v24 */
 .word 0x4a1a1884 /* vmudl $v02, $v03, $v26 */
 .word 0x4a1a3984 /* vmudl $v06, $v07, $v26 */
 .word 0x4a1a5a84 /* vmudl $v10, $v11, $v26 */
 .word 0x4a1a7b84 /* vmudl $v14, $v15, $v26 */
 .word 0x4a1810a8 /* vand  $v02, $v02, $v24 */
 .word 0x4a1831a8 /* vand  $v06, $v06, $v24 */
 .word 0x4a1852a8 /* vand  $v10, $v10, $v24 */
 .word 0x4a1873a8 /* vand  $v14, $v14, $v24 */
 .word 0x4a1b18c4 /* vmudl $v03, $v03, $v27 */
 .word 0x4a1b39c4 /* vmudl $v07, $v07, $v27 */
 .word 0x4a1b5ac4 /* vmudl $v11, $v11, $v27 */
 .word 0x4a1b7bc4 /* vmudl $v15, $v15, $v27 */
 .word 0x4b140707 /* vmudh $v28, $v00, $v20.e0 */
 .word 0x4b340f0f /* vmadh $v28, $v01, $v20.e1 */
 .word 0x4b54170f /* vmadh $v28, $v02, $v20.e2 */
 .word 0x4b741f0f /* vmadh $v28, $v03, $v20.e3 */
 .word 0x4b94270f /* vmadh $v28, $v04, $v20.e4 */
 .word 0x4bb42f0f /* vmadh $v28, $v05, $v20.e5 */
 .word 0x4bd4370f /* vmadh $v28, $v06, $v20.e6 */
 .word 0x4bf43f0f /* vmadh $v28, $v07, $v20.e7 */
 .word 0xcb07200d /* lqv $v07, 0, 0xd0, t8 */
 .word 0x4b15470f /* vmadh $v28, $v08, $v21.e0 */
 .word 0x4b354f0f /* vmadh $v28, $v09, $v21.e1 */
 .word 0x4b55570f /* vmadh $v28, $v10, $v21.e2 */
 .word 0x4b755f0f /* vmadh $v28, $v11, $v21.e3 */
 .word 0x4b95670f /* vmadh $v28, $v12, $v21.e4 */
 .word 0x4bb56f0f /* vmadh $v28, $v13, $v21.e5 */
 .word 0x4bd5770f /* vmadh $v28, $v14, $v21.e6 */
 .word 0x4bf57f0f /* vmadh $v28, $v15, $v21.e7 */
 .word 0x4b20071d /* vsar $v28, COP2_ACC_MD */
 .word 0xcb0f200f /* lqv $v15, 0, 0xf0, t8 */
 .word 0xcb03200c /* lqv $v03, 0, 0xc0, t8 */
 .word 0x4b0007dd /* vsar $v31, COP2_ACC_HI */
 .word 0xcb0b200e /* lqv $v11, 0, 0xe0, t8 */
 .word 0x4a1cef54 /* vaddc $v29, $v29, $v28 */
 .word 0x4a1ff790 /* vadd  $v30, $v30, $v31 */
 .word 0x4a181828 /* vand  $v00, $v03, $v24 */
 .word 0x4a183928 /* vand  $v04, $v07, $v24 */
 .word 0x4a185a28 /* vand  $v08, $v11, $v24 */
 .word 0x4a187b28 /* vand  $v12, $v15, $v24 */
 .word 0x4a191844 /* vmudl $v01, $v03, $v25 */
 .word 0x4a193944 /* vmudl $v05, $v07, $v25 */
 .word 0x4a195a44 /* vmudl $v09, $v11, $v25 */
 .word 0x4a197b44 /* vmudl $v13, $v15, $v25 */
 .word 0x4a180868 /* vand  $v01, $v01, $v24 */
 .word 0x4a182968 /* vand  $v05, $v05, $v24 */
 .word 0x4a184a68 /* vand  $v09, $v09, $v24 */
 .word 0x4a186b68 /* vand  $v13, $v13, $v24 */
 .word 0x4a1a1884 /* vmudl $v02, $v03, $v26 */
 .word 0x4a1a3984 /* vmudl $v06, $v07, $v26 */
 .word 0x4a1a5a84 /* vmudl $v10, $v11, $v26 */
 .word 0x4a1a7b84 /* vmudl $v14, $v15, $v26 */
 .word 0x4a1810a8 /* vand  $v02, $v02, $v24 */
 .word 0x4a1831a8 /* vand  $v06, $v06, $v24 */
 .word 0x4a1852a8 /* vand  $v10, $v10, $v24 */
 .word 0x4a1873a8 /* vand  $v14, $v14, $v24 */
 .word 0x4a1b18c4 /* vmudl $v03, $v03, $v27 */
 .word 0x4a1b39c4 /* vmudl $v07, $v07, $v27 */
 .word 0x4a1b5ac4 /* vmudl $v11, $v11, $v27 */
 .word 0x4a1b7bc4 /* vmudl $v15, $v15, $v27 */
 .word 0x4b160707 /* vmudh $v28, $v00, $v22.e0 */
 .word 0x4b360f0f /* vmadh $v28, $v01, $v22.e1 */
 .word 0x48880800 /* mtc2 t0, $v01.e0 */
 .word 0x4b56170f /* vmadh $v28, $v02, $v22.e2 */
 .word 0x4b761f0f /* vmadh $v28, $v03, $v22.e3 */
 .word 0x4b96270f /* vmadh $v28, $v04, $v22.e4 */
 .word 0x4bb62f0f /* vmadh $v28, $v05, $v22.e5 */
 .word 0x4bd6370f /* vmadh $v28, $v06, $v22.e6 */
 .word 0x488f1000 /* mtc2 t7, $v02.e0 */
 .word 0x4bf63f0f /* vmadh $v28, $v07, $v22.e7 */
 .word 0x4b17470f /* vmadh $v28, $v08, $v23.e0 */
 .word 0x4b374f0f /* vmadh $v28, $v09, $v23.e1 */
 .word 0x4b57570f /* vmadh $v28, $v10, $v23.e2 */
 .word 0x4b775f0f /* vmadh $v28, $v11, $v23.e3 */
 .word 0xc9a42000 /* lqv $v04, 0, 0x00, t5 */
 .word 0x4b97670f /* vmadh $v28, $v12, $v23.e4 */
 .word 0x488b4800 /* mtc2 t3, $v09.e0 */
 .word 0xc9a52001 /* lqv $v05, 0, 0x10, t5 */
 .word 0x4bb76f0f /* vmadh $v28, $v13, $v23.e5 */
 .word 0x4bd7770f /* vmadh $v28, $v14, $v23.e6 */
 .word 0x25ceffff /* addiu t6, -1 */
 .word 0x4bf77f0f /* vmadh $v28, $v15, $v23.e7 */
 .word 0x4b20071d /* vsar $v28, COP2_ACC_MD */
 .word 0x4b0007dd /* vsar $v31, COP2_ACC_HI */
 .word 0x488a4000 /* mtc2 t2, $v08.e0 */
 .word 0x4a1cef54 /* vaddc $v29, $v29, $v28 */
 .word 0x4a1ff790 /* vadd  $v30, $v30, $v31 */
 .word 0x4b08ef55 /* vsubc $v29, $v29, $v08.e0 */
 .word 0x4b09f791 /* vsub $v30, $v30, $v09.e0 */
 .word 0x4b01ef04 /* vmudl $v28, $v29, $v01.e0 */
 .word 0xcb072011 /* lqv $v07, 0, 0x110, t8 */
 .word 0xcb0b2012 /* lqv $v11, 0, 0x120, t8 */
 .word 0x4b01f70d /* vmadm $v28, $v30, $v01.e0 */
 .word 0x4b02ef0e /* vmadn $v28, $v29, $v02.e0 */
 .word 0xcb0f2013 /* lqv $v15, 0, 0x130, t8 */
 .word 0x4b40031d /* vsar $v12, COP2_ACC_LO */
 .word 0x958f0000 /* lhu t7, 0(t4) */
 .word 0x4b02f70f /* vmadh $v28, $v30, $v02.e0 */
 .word 0x4b20039d /* vsar $v14, COP2_ACC_MD */
 .word 0x27390020 /* addiu t9, 32 */
 .word 0xcb032010 /* lqv $v03, 0, 0x100, t8 */
 .word 0x4a046314 /* vaddc $v12, $v12, $v04 */
 .word 0x25ad0020 /* addiu t5, 32 */
 .word 0x4a057390 /* vadd $v14, $v14, $v05 */
 .word 0x27180100 /* addiu t8, 256 */
 .word 0xeb2c207e /* sqv $v12, 0, -0x20, t9 */
 .word 0x15c0ff27 /* bnez t6, .Lbatch_inner_block */
 .word 0xeb2e207f /* sqv $v14, 0, -0x10, t9 */
#else

 unpack_preloaded
 vmudh $v28, $v00, $v16.e0
 vmadh $v28, $v01, $v16.e1
 vmadh $v28, $v02, $v16.e2
 vmadh $v28, $v03, $v16.e3
 lqv $v03, 0, 0x40, t8
 vmadh $v28, $v04, $v16.e4
 vmadh $v28, $v05, $v16.e5
 vmadh $v28, $v06, $v16.e6
 vmadh $v28, $v07, $v16.e7
 lqv $v07, 0, 0x50, t8
 vmadh $v28, $v08, $v17.e0
 vmadh $v28, $v09, $v17.e1
 vmadh $v28, $v10, $v17.e2
 vmadh $v28, $v11, $v17.e3
 lqv $v11, 0, 0x60, t8
 vmadh $v28, $v12, $v17.e4
 vmadh $v28, $v13, $v17.e5
 vmadh $v28, $v14, $v17.e6
 vmadh $v28, $v15, $v17.e7
 lqv $v15, 0, 0x70, t8
 vsar $v29, COP2_ACC_MD
 vsar $v30, COP2_ACC_HI
 unpack_preloaded
 vmudh $v28, $v00, $v18.e0
 vmadh $v28, $v01, $v18.e1
 vmadh $v28, $v02, $v18.e2
 vmadh $v28, $v03, $v18.e3
 lqv $v03, 0, 0x80, t8
 vmadh $v28, $v04, $v18.e4
 vmadh $v28, $v05, $v18.e5
 vmadh $v28, $v06, $v18.e6
 vmadh $v28, $v07, $v18.e7
 lqv $v07, 0, 0x90, t8
 vmadh $v28, $v08, $v19.e0
 vmadh $v28, $v09, $v19.e1
 vmadh $v28, $v10, $v19.e2
 vmadh $v28, $v11, $v19.e3
 lqv $v11, 0, 0xa0, t8
 vmadh $v28, $v12, $v19.e4
 vmadh $v28, $v13, $v19.e5
 vmadh $v28, $v14, $v19.e6
 vmadh $v28, $v15, $v19.e7
 lqv $v15, 0, 0xb0, t8
 vsar $v28, COP2_ACC_MD
 vsar $v31, COP2_ACC_HI
 vaddc $v29, $v29, $v28
 vadd  $v30, $v30, $v31
 unpack_preloaded
 vmudh $v28, $v00, $v20.e0
 vmadh $v28, $v01, $v20.e1
 vmadh $v28, $v02, $v20.e2
 vmadh $v28, $v03, $v20.e3
 lqv $v03, 0, 0xc0, t8
 vmadh $v28, $v04, $v20.e4
 vmadh $v28, $v05, $v20.e5
 vmadh $v28, $v06, $v20.e6
 vmadh $v28, $v07, $v20.e7
 lqv $v07, 0, 0xd0, t8
 vmadh $v28, $v08, $v21.e0
 vmadh $v28, $v09, $v21.e1
 vmadh $v28, $v10, $v21.e2
 vmadh $v28, $v11, $v21.e3
 lqv $v11, 0, 0xe0, t8
 vmadh $v28, $v12, $v21.e4
 vmadh $v28, $v13, $v21.e5
 vmadh $v28, $v14, $v21.e6
 vmadh $v28, $v15, $v21.e7
 lqv $v15, 0, 0xf0, t8
 vsar $v28, COP2_ACC_MD
 vsar $v31, COP2_ACC_HI
 vaddc $v29, $v29, $v28
 vadd  $v30, $v30, $v31
 unpack_preloaded
 vmudh $v28, $v00, $v22.e0
 vmadh $v28, $v01, $v22.e1
 vmadh $v28, $v02, $v22.e2
 vmadh $v28, $v03, $v22.e3
 lqv $v03, 0, 0x100, t8
 vmadh $v28, $v04, $v22.e4
 vmadh $v28, $v05, $v22.e5
 vmadh $v28, $v06, $v22.e6
 vmadh $v28, $v07, $v22.e7
 lqv $v07, 0, 0x110, t8
 vmadh $v28, $v08, $v23.e0
 vmadh $v28, $v09, $v23.e1
 vmadh $v28, $v10, $v23.e2
 vmadh $v28, $v11, $v23.e3
 lqv $v11, 0, 0x120, t8
 vmadh $v28, $v12, $v23.e4
 vmadh $v28, $v13, $v23.e5
 vmadh $v28, $v14, $v23.e6
 vmadh $v28, $v15, $v23.e7
 lqv $v15, 0, 0x130, t8
 vsar $v28, COP2_ACC_MD
 vsar $v31, COP2_ACC_HI
 vaddc $v29, $v29, $v28
 vadd  $v30, $v30, $v31

 # Exact scale split: S=512*q+u, r=128*u (unsigned16).
 # VMUDL initializes floor(Dlo*r/65536); the three signed mixed
 # accumulates add Dhi*r + Dlo*q + (Dhi*q<<16).
 # Thus ACC=floor(D*S/512), without reconstructing/shifting D*S.
 # Preserve next tile's v03/v07/v11/v15 throughout.
 mtc2 t2, $v08.e0
 mtc2 t3, $v09.e0
 andi t0, t7, 511
 sll t0, t0, 7
 mtc2 t0, $v01.e0
 srl t7, t7, 9
 mtc2 t7, $v02.e0
 vsubc $v29, $v29, $v08.e0
 vsub $v30, $v30, $v09.e0
 lqv $v04, 0, 0x00, t5
 lqv $v05, 0, 0x10, t5
 vmudl $v28, $v29, $v01.e0
 vmadm $v28, $v30, $v01.e0
 vmadn $v28, $v29, $v02.e0
 vmadh $v28, $v30, $v02.e0
 vsar $v12, COP2_ACC_LO
 vsar $v14, COP2_ACC_MD
 # SGI guide Rev1.0 pp39/43: preserve 4-cycle VU dependencies,
 # fill their issue gaps with pointer work and the next scale load.
 addiu t4, 2
 addiu t8, 256
 addiu t6, -1
 vaddc $v12, $v12, $v04
 addiu t5, 32
 vadd $v14, $v14, $v05
 addiu t9, 32
 lhu t7, 0(t4)              # last iteration reads an unused in-DMEM word
 sqv $v12, 0, -0x20, t9
 bnez t6, .Lbatch_inner_block
 sqv $v14, 0, -0x10, t9    # safe on both branch outcomes

#endif

#if E_D_CFG == 640
 /* The only W0 DMA is issued AFTER the preceding K group's VU reads. */
 addiu v1, v1, 8
 addiu s6, -1
 beqz s6, .Lbatch_groups_done
 nop
 move s0, s5
 li s4, GV_W0
 li t0, 1023
 move t1, zero
 jal DMAInAsync
 nop
 li t4, GV_PARAM
 lw t2, 16(t4)
 addu s5, s5, t2
 b .Lbatch_group_loop
 nop
.Lbatch_groups_done:
#else
 move t0, s3
 move s3, k0
 move k0, t0

 addiu v1, v1, 8             # next K group in the strided-DMA slab
 addiu s6, -1
 bnez s6, .Lbatch_group_loop
 nop
#endif

 li t4, GV_PARAM
 lw a2, 8(t4)
 sll t0, s2, 7
 addu s0, a2, t0
 li s4, GV_BATCH_OUT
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
