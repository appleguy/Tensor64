/*
 * SOL7-A: a complete RSPQ overlay command for one 8-row x 64-col
 * affine INT4 raw tile. Adapter performs the final Q6 scale/sum reduction.
 *
 * WARNING: ASSEMBLY/EMULATOR CANDIDATE, not hardware numerical evidence.
 * Input  a0: physical packed 256-byte 8x64 tile (LUV lanes)
 *        a1: physical 192-byte [even32][hi32][lo32] signed int16 metadata
 *        a2: physical 32-byte planar output (low16[8], high16[8])
 *        a3: unused; first argument lives in low 24 bits of command word a0.
 * Output raw=128*sum(n*act), to be corrected by -1024*sums[g] by adapter.
 * Host implementation and full contract: sol7_layout.c/.h plus adapter.
 *
 * RSP hazards: SGI RSP Guide rev1.0 pp39,43,48,194,270,277,281,315;
 * libdragon installed rsp_queue.inc command ABI, rsp_dma.inc.
 */
#include <rsp_queue.inc>

#define S7_ACT (%lo(S7_STATE)+0x000)
#define S7_WT  (%lo(S7_STATE)+0x100)
#define S7_OUT (%lo(S7_STATE)+0x200)
#define S7_CONST %lo(S7_ONECONST)

.set noreorder
.set at
.data
RSPQ_BeginOverlayHeader
 RSPQ_DefineCommand Sol7a_RawTile,12
RSPQ_EndOverlayHeader
RSPQ_BeginSavedState
 .align 4
S7_STATE: .ds.b 0x240
RSPQ_EndSavedState
.align 4
S7_ONECONST:
 .half 32,32,32,32,32,32,32,32

.text
/* One subgroup of eight column-pairs, 8 output-row lanes.
 * Eight LUV instructions fetch eight distinct 8-byte row bundles.
 * VMUDL extraction clobbers ACC: finish all eight before VMUDN.
 * The three activation vectors were packed by sol7_preprocess_act.
 * Destination clamping of multiply instructions is intentionally ignored:
 * never read v26. ACC is consumed only via VSAR.
 */
.macro SOL7_MINI woff, aoff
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

Sol7a_RawTile:
 move s7,ra
 move s0,a1
 li s4,S7_ACT
 li t0,191
 move t1,zero
 jal DMAIn
 nop
 sll s0,a0,8           # strip RSPQ overlay + command high byte
 srl s0,s0,8           # retain only 24-bit RDRAM address
 li s4,S7_WT
 li t0,255
 move t1,zero
 jal DMAIn
 nop
 li t0,S7_CONST
 lqv $v27,0,0,t0
 vxor $v20,$v20,$v20
 vxor $v21,$v21,$v21
 ctc2 zero,COP2_CTRL_VCO
 li t8,S7_WT
 li t9,S7_ACT
 SOL7_MINI 0,0
 SOL7_MINI 64,16
 SOL7_MINI 128,32
 SOL7_MINI 192,48
 li t0,S7_OUT
 sqv $v20,0,0,t0
 sqv $v21,0,16,t0
 move s0,a2
 li s4,S7_OUT
 li t0,31
 move t1,zero
 jal DMAOut
 nop
 move ra,s7
 jr ra
 nop
