/* SOL6 contiguous-scale-slab candidate (unassembled, unmeasured).
 * ScaledGemv_Batch accepts scales repacked offline in [row32][group][row8].
 * Every scale slab is one contiguous 8*K-group-byte SP DMA rather than a
 * strided 8-byte-per-group 2D DMA. Weight codes, activations, group sums,
 * output layout and dot/scale arithmetic remain unchanged. SOL6
 * replaces saturating output-high VADD with exact modular Q6 carry-add.
 * ScaledGemv_Run is unchanged and still requires canonical scale layout.
 * See SOL6_README.md for the public ABI, numeric assumptions and timing.
 */
#include <rsp_queue.inc>
/* INT4 K64 full-width dots with Q0.15 tile scales and in-RSP Q6 accumulation.
 * Kernel contract: scalar signed dot D, S>0 signed Q15; tile=floor(D*S/512).
 * VMULF/VMACF + two VMADH reconstruct exact 48-bit 2*D*S, not a narrowed dot.
 * Output is BE planar low/high halves of signed32 Q6. In SOL6 Batch the
 * final Q6 high-word addition is modular, so cancellation across K groups
 * remains exact even if a partial prefix sum overflows signed32.
 * The legacy Run command retains its original absolute-sum assumption. */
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

 # REPACKED scales: mutable slab pointer in GV_PARAM+12.
 # Each 32-row chunk uses K*8 adjacent bytes; the host packed once.
 lw v0, 12(t4)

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

 # Contiguous 1D slab: for g=0..K-1 four BE u16 scales (8 bytes).
 # SP_READ_LEN=(K*8)-1, count=1, skip=0. K>=1, K*8<=512.
 # This avoids 8-byte strided RDRAM accesses by the DMA engine.
 move s0, v0
 move s4, v1
 lw t0, 24(t4)
 sll t0, t0, 3
 addiu t0, t0, -1
 move t1, zero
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
 lw t2, 0(k1)
 addiu k1, 4
 sll t2, t2, 3
 sra t3, t2, 16

 move t4, v1
 li t5, GV_OUT
 move t8, s3
 li t9, GV_OUT
 li t6, 4
 lhu t7, 0(t4)              # first scale; later scales arrive in the store tail
 lqv $v03, 0, 0x00, t8
 lqv $v07, 0, 0x10, t8
 lqv $v11, 0, 0x20, t8
 lqv $v15, 0, 0x30, t8
 .align 3
.Lbatch_inner_block:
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
 # Modular 32-bit Q6 group accumulation even if an intermediate prefix
 # overflows but the FINAL int32 output fits. The old VADD on the high word
 # saturated, which could irreversibly lose cancellation information.
 # SGI RSP guide pp43,67-69: VADDC wraps unsigned16, VADD consumes VCO
 # carry (zero+zero+carry is 0 or 1); vector dests become ready after
 # 4 cycles. v06 is dead after the last nibble-dot segment.
 vxor $v06, $v06, $v06
 addiu t4, 2
 addiu t8, 256
 addiu t6, -1
 vaddc $v13, $v14, $v05  # modular high partial; discard its VCO
 addiu t5, 32
 vaddc $v12, $v12, $v04  # modular low and VCO=low carry
 addiu t9, 32
 vadd $v06, $v06, $v06   # safe (0+0+VCO); captures low carry
 lhu t7, 0(t4)              # last iteration reads an unused in-DMEM word
 nop
 nop                          # $v06 and $v13 vector writeback interlocks
 vaddc $v14, $v13, $v06  # modular high + saved low carry
 sqv $v12, 0, -0x20, t9
 bnez t6, .Lbatch_inner_block
 sqv $v14, 0, -0x10, t9    # safe on both branch outcomes

 move t0, s3
 move s3, k0
 move k0, t0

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

 # Advance the durable scale-slab cursor after this chunk is finished.
 # t4 still addresses GV_PARAM; DMAOutAsync uses s0/s4/t0/t1.
 lw t1, 24(t4)              # K groups
 sll t1, t1, 3               # scale bytes per 32-row chunk
 lw v0, 12(t4)
 addu v0, v0, t1
 sw v0, 12(t4)
 addiu s2, 1
 lw t0, 28(t4)
 bne s2, t0, .Lbatch_chunk_loop
 nop

 jal DMAWaitIdle
 nop
 move ra, s7
 jr ra
 nop
