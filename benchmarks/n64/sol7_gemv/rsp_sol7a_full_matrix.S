/* SOL7-A FULL matrix GEMV candidate. Source is self contained.
 * RSPQ command 0: weights24, metadata24, output24, n_row32, n_groups.
 * Every 32-row chunk: 4x8 output tiles; per group: one 288B activation
 * + bias/scale DMA, 1024B weights (alternating double-buffer with prefetch).
 * Finish each K64 group's Q6 in RSP, accumulating exact signed48.
 * This is guest functional candidate, NOT physical performance evidence.
 * W medium format: [row32_chunk][group][4 tiles of 8x64][32 pair][8 lanes].
 * Metadata format: [group][even32][hi32][lo32][corr_low8][corr_high8]
 *                 [scale_tile0_lane8]...[scale_tile3_lane8].
 */
#include <rsp_queue.inc>
#define F7_ACT   (%lo(F7_STATE)+0x000)
#define F7_W0    (%lo(F7_STATE)+0x400)
#define F7_W1    (%lo(F7_STATE)+0x800)
#define F7_OUT   (%lo(F7_STATE)+0xC00)
#define F7_PARAM (%lo(F7_STATE)+0xCE0)
#define F7_K32   %lo(F7_CONST)
.set noreorder
.set at
.data
RSPQ_BeginOverlayHeader
 RSPQ_DefineCommand Sol7a_Full,20
RSPQ_EndOverlayHeader
RSPQ_BeginSavedState
 .align 4
F7_STATE: .ds.b 0xD10
RSPQ_EndSavedState
.align 4
F7_CONST: .half 32,32,32,32,32,32,32,32
.text
.macro F7_MINI woff, aoff
 lqv $v16,0,\aoff,t9
 lqv $v17,0,\aoff+64,t9
 lqv $v18,0,\aoff+128,t9
 luv $v01,0,\woff+0,t8
 luv $v02,0,\woff+8,t8
 luv $v03,0,\woff+16,t8
 luv $v04,0,\woff+24,t8
 luv $v05,0,\woff+32,t8
 luv $v06,0,\woff+40,t8
 luv $v07,0,\woff+48,t8
 luv $v08,0,\woff+56,t8
 vmudl $v09,$v01,$v27.e0
 vmudl $v10,$v02,$v27.e0
 vmudl $v11,$v03,$v27.e0
 vmudl $v12,$v04,$v27.e0
 vmudl $v13,$v05,$v27.e0
 vmudl $v14,$v06,$v27.e0
 vmudl $v15,$v07,$v27.e0
 vmudl $v19,$v08,$v27.e0

 vmudn $v26,$v01,$v16.e0
 vmadh $v26,$v09,$v17.e0
 vmadn $v26,$v09,$v18.e0
 vmadn $v26,$v02,$v16.e1
 vmadh $v26,$v10,$v17.e1
 vmadn $v26,$v10,$v18.e1
 vmadn $v26,$v03,$v16.e2
 vmadh $v26,$v11,$v17.e2
 vmadn $v26,$v11,$v18.e2
 vmadn $v26,$v04,$v16.e3
 vmadh $v26,$v12,$v17.e3
 vmadn $v26,$v12,$v18.e3
 vmadn $v26,$v05,$v16.e4
 vmadh $v26,$v13,$v17.e4
 vmadn $v26,$v13,$v18.e4
 vmadn $v26,$v06,$v16.e5
 vmadh $v26,$v14,$v17.e5
 vmadn $v26,$v14,$v18.e5
 vmadn $v26,$v07,$v16.e6
 vmadh $v26,$v15,$v17.e6
 vmadn $v26,$v15,$v18.e6
 vmadn $v26,$v08,$v16.e7
 vmadh $v26,$v19,$v17.e7
 vmadn $v26,$v19,$v18.e7
 /* Full 32-bit partial of ACC, no clamp of multiply destination. */
 vsar $v22,COP2_ACC_LO
 vsar $v23,COP2_ACC_MD
 /* Low word carry in VCO, immediately consumed by VADD high. */
 vaddc $v20,$v20,$v22
 vadd  $v21,$v21,$v23
.endm

/* A single tile consumes F7_MINI for 32 pairs; output v20/v21 raw128.
 * Bias term -1024*sum arrives as a two's-complement 32-bit vector.
 * VADDC + VADD zero with carry + two VADDC use modulo-32 carry, never
 * saturating VADD on the signed high word. The scale is Q15.
 * Floor(D128*S/65536) == floor(D*S/512), including negative products.
 * Output buffer stores low16[8], mid16[8], hi16[8] for each 8-row tile.
 */
.macro F7_FINISH
 lqv $v24,0,192,t9
 lqv $v25,0,208,t9
 lqv $v26,0,0,t6
 vaddc $v20,$v20,$v24
 vadd  $v23,$v00,$v00
 vaddc $v21,$v21,$v25
 vaddc $v21,$v21,$v23

 vmudl $v28,$v20,$v26
 vmadm $v28,$v21,$v26
 vsar $v12,COP2_ACC_LO
 vsar $v14,COP2_ACC_MD
 vsar $v17,COP2_ACC_HI
 li t5,F7_OUT
 addu t5,t5,t4
 lqv $v04,0,0,t5
 lqv $v05,0,16,t5
 lqv $v07,0,32,t5
 # Low 16-bit carry; then high16 and its two possible carries.
 vaddc $v12,$v12,$v04
 vadd  $v06,$v00,$v00
 vaddc $v14,$v14,$v05
 vadd  $v08,$v00,$v00
 vaddc $v14,$v14,$v06
 vadd  $v09,$v00,$v00
 vaddc $v17,$v17,$v07
 vaddc $v17,$v17,$v08
 vaddc $v17,$v17,$v09
 sqv $v12,0,0,t5
 sqv $v14,0,16,t5
 sqv $v17,0,32,t5
.endm

/* Reuse one complete 64-column 8-row tile across all four subtiles.
 * This saves IMEM relative to 4x macro unrolling. t8: weight tile base;
 * t9: 288B group metadata; t4: planar output byte offset (0..96);
 * t6: tile scale vector pointer. */
F7_TILE_COMPUTE:
 vxor $v20,$v20,$v20
 vxor $v21,$v21,$v21
 ctc2 zero,COP2_CTRL_VCO
 F7_MINI 0,0
 F7_MINI 64,16
 F7_MINI 128,32
 F7_MINI 192,48
 F7_FINISH
 jr ra
 nop

Sol7a_Full:
 move s7,ra
 sll s3,a0,8               # RSPQ first word contains overlay CMD in high 8 bits
 srl s3,s3,8               # mask to 24-bit physical weight address
 move k1,a1                # metadata base
 move s5,a2                # planar output base
 move s2,a3                # 32-row chunks
 lw t4,CMD_ADDR(16,20)     # K groups, 1..16 in tested shapes
 sw t4,F7_PARAM
 li t0,F7_K32
 lqv $v27,0,0,t0

.Lf7_chunk:
 jal DMAWaitIdle
 nop
 # Reset the chunk's 192-byte signed48 result (four 48-byte tiles).
 li t5,F7_OUT
 vxor $v12,$v12,$v12
 sqv $v12,0,0,t5
 sqv $v12,0,16,t5
 sqv $v12,0,32,t5
 sqv $v12,0,48,t5
 sqv $v12,0,64,t5
 sqv $v12,0,80,t5
 sqv $v12,0,96,t5
 sqv $v12,0,112,t5
 sqv $v12,0,128,t5
 sqv $v12,0,144,t5
 sqv $v12,0,160,t5
 sqv $v12,0,176,t5
 lw s6,F7_PARAM
 move k0,k1                # reset metadata at each row32 chunk
 li s1,F7_W0

 # Initial activation affine metadata, including 4 tile-specific scales.
 move s0,k0
 li s4,F7_ACT
 li t0,287
 move t1,zero
 jal DMAIn
 nop
 # First 1024-byte weight slab; later slabs double-buffer.
 move s0,s3
 move s4,s1
 li t0,1023
 move t1,zero
 jal DMAIn
 nop

.Lf7_group:
 # Prefetch NEXT group's 1024-byte weights into inactive slab,
 # after current slab and metadata are DMA complete.
 addiu t3,s6,-1
 beqz t3,.Lf7_no_prefetch
 nop
 addiu s3,s3,1024
 li t4,F7_W0
 beq s1,t4,.Lf7_prefetch_w1
 nop
 li s4,F7_W0
 b .Lf7_prefetch_submit
 nop
.Lf7_prefetch_w1:
 li s4,F7_W1
.Lf7_prefetch_submit:
 move s0,s3
 li t0,1023
 move t1,zero
 jal DMAInAsync
 nop
.Lf7_no_prefetch:
 move t8,s1
 li t9,F7_ACT
 li t4,0
 li t6,F7_ACT
 addiu t6,t6,224
 li t3,4
.Lf7_tile_loop:
 jal F7_TILE_COMPUTE
 nop
 addiu t8,t8,256
 addiu t4,t4,48
 addiu t6,t6,16
 addiu t3,t3,-1
 bnez t3,.Lf7_tile_loop
 nop

 addiu s6,s6,-1
 beqz s6,.Lf7_group_done
 nop

 # Wait for prefetched weight slab before reusing DMA queue, but
 # metadata transfer and next 32-pair computation can pipeline with
 # the just-finished weight transfer on subsequent groups.
 jal DMAWaitIdle
 nop
 addiu k0,k0,288
 move s0,k0
 li s4,F7_ACT
 li t0,287
 move t1,zero
 jal DMAIn
 nop
 li t4,F7_W0
 beq s1,t4,.Lf7_swap_w1
 nop
 li s1,F7_W0
 b .Lf7_group
 nop
.Lf7_swap_w1:
 li s1,F7_W1
 b .Lf7_group
 nop

.Lf7_group_done:
 # Advance chunk-major metadata base past its last group.
 addiu k0,k0,288
 move k1,k0
 # s3 is the last group consumed in this row32 chunk.
 addiu s3,s3,1024
 move s0,s5
 li s4,F7_OUT
 li t0,191
 move t1,zero
 jal DMAOutAsync
 nop
 addiu s5,s5,192
 addiu s2,s2,-1
 bnez s2,.Lf7_chunk
 nop
 jal DMAWaitIdle
 nop
 move ra,s7
 jr ra
 nop
