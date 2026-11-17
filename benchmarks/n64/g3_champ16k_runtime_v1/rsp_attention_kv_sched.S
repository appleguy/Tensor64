#include <rsp_queue.inc>
/* D256, D512 and D640 can share this overlay's fixed KV scratch ABI; the
 * D256 4Q/4KV Monad attention geometry still requires its own command logic.
 * D512 and D640 use the G3 attention ABI in e2e_core.h:
 * E_QD=512, E_NH=8, E_NKV=2, E_HD=64, KV_SEGMENT=128. D640
 * expands residual/projection matrices, NOT the per-head K/V dot.
 * The 16x512-byte key tiles and 8x1024-byte value tiles are therefore
 * already complete at D640. Keep the exact arithmetic and byte layout. */
#ifndef E_D_CFG
#define E_D_CFG 512
#endif
#if E_D_CFG == 256 || E_D_CFG == 512 || E_D_CFG == 640
#else
#error "G3 attention RSP overlay supports only E_D_CFG 256, 512 or 640"
#endif
/* GQA bank kernels: signed INT8 K/V; exact int32 q*K and quantized-weight*V.
 * K bank = [position/8][dimension64][position%8]; V bank = [token128][dimension64].
 * LPV places signed bytes in bits15:8; VMUDM with unsigned256 restores signed16.
 * CPU retains stable FP32 softmax and per-token scale handling.
 * Schedule: SGI RSP Programmer's Guide rev 1.0 pp. 39, 43 (SU/VU
 * interaction and vector dependencies). Next-block LPVs fill VSAR result
 * latency; they do not write the accumulator or the VCO carry flag. */
#define KA (%lo(KV_STATE)+0x000)
#define KW0 (%lo(KV_STATE)+0x100)
#define KW1 (%lo(KV_STATE)+0x500)
#define KO (%lo(KV_STATE)+0x900)
.set noreorder
.set at
.data
RSPQ_BeginOverlayHeader
 RSPQ_DefineCommand KeyDot_Run,16
 RSPQ_DefineCommand ValueDot_Run,16
RSPQ_EndOverlayHeader
RSPQ_BeginSavedState
 .align 4
KV_STATE: .ds.b 0xB00
RSPQ_EndSavedState
.align 4
KV_CONST: .half 256,256,256,256,256,256,256,256
.text
KeyDot_Run:
 move s5,a0
 move s2,a2
 move s7,ra
 li s6,16
 ctc2 zero,COP2_CTRL_VCO
 move s0,a1
 li s4,KA
 li t0,127
 move t1,zero
 jal DMAIn
 nop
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
 move s0,s5
 li s4,KW0
 li t0,511
 move t1,zero
 jal DMAInAsync
 nop
 addiu s5,512
 li s3,KW0
 li s1,KW1
.Lk_chunk:
 jal DMAWaitIdle
 nop
 addiu t0,s6,-1
 beqz t0,.Lk_no_prefetch
 nop
 move s0,s5
 move s4,s1
 li t0,511
 move t1,zero
 jal DMAInAsync
 nop
 addiu s5,512
.Lk_no_prefetch:
 move t8,s3
 li t9,16
 subu t9,t9,s6
 sll t9,5
 addiu t9,KO
 lpv $v00,0,0,t8
 lpv $v01,0,8,t8
 lpv $v02,0,16,t8
 lpv $v03,0,24,t8
 lpv $v04,0,32,t8
 lpv $v05,0,40,t8
 lpv $v06,0,48,t8
 lpv $v07,0,56,t8
 lpv $v08,0,64,t8
 lpv $v09,0,72,t8
 lpv $v10,0,80,t8
 lpv $v11,0,88,t8
 lpv $v12,0,96,t8
 lpv $v13,0,104,t8
 lpv $v14,0,112,t8
 lpv $v15,0,120,t8
 vmudm $v00,$v00,$v24.e0
 vmudm $v01,$v01,$v24.e0
 vmudm $v02,$v02,$v24.e0
 vmudm $v03,$v03,$v24.e0
 vmudm $v04,$v04,$v24.e0
 vmudm $v05,$v05,$v24.e0
 vmudm $v06,$v06,$v24.e0
 vmudm $v07,$v07,$v24.e0
 vmudm $v08,$v08,$v24.e0
 vmudm $v09,$v09,$v24.e0
 vmudm $v10,$v10,$v24.e0
 vmudm $v11,$v11,$v24.e0
 vmudm $v12,$v12,$v24.e0
 vmudm $v13,$v13,$v24.e0
 vmudm $v14,$v14,$v24.e0
 vmudm $v15,$v15,$v24.e0
 vmudh $v28,$v00,$v16.e0
 vmadh $v28,$v01,$v16.e1
 vmadh $v28,$v02,$v16.e2
 vmadh $v28,$v03,$v16.e3
 vmadh $v28,$v04,$v16.e4
 vmadh $v28,$v05,$v16.e5
 vmadh $v28,$v06,$v16.e6
 vmadh $v28,$v07,$v16.e7
 vmadh $v28,$v08,$v17.e0
 vmadh $v28,$v09,$v17.e1
 vmadh $v28,$v10,$v17.e2
 vmadh $v28,$v11,$v17.e3
 vmadh $v28,$v12,$v17.e4
 vmadh $v28,$v13,$v17.e5
 vmadh $v28,$v14,$v17.e6
 vmadh $v28,$v15,$v17.e7
 vsar $v29,COP2_ACC_MD
 vsar $v30,COP2_ACC_HI
 lpv $v00,0,128,t8
 lpv $v01,0,136,t8
 lpv $v02,0,144,t8
 lpv $v03,0,152,t8
 lpv $v04,0,160,t8
 lpv $v05,0,168,t8
 lpv $v06,0,176,t8
 lpv $v07,0,184,t8
 lpv $v08,0,192,t8
 lpv $v09,0,200,t8
 lpv $v10,0,208,t8
 lpv $v11,0,216,t8
 lpv $v12,0,224,t8
 lpv $v13,0,232,t8
 lpv $v14,0,240,t8
 lpv $v15,0,248,t8
 vmudm $v00,$v00,$v24.e0
 vmudm $v01,$v01,$v24.e0
 vmudm $v02,$v02,$v24.e0
 vmudm $v03,$v03,$v24.e0
 vmudm $v04,$v04,$v24.e0
 vmudm $v05,$v05,$v24.e0
 vmudm $v06,$v06,$v24.e0
 vmudm $v07,$v07,$v24.e0
 vmudm $v08,$v08,$v24.e0
 vmudm $v09,$v09,$v24.e0
 vmudm $v10,$v10,$v24.e0
 vmudm $v11,$v11,$v24.e0
 vmudm $v12,$v12,$v24.e0
 vmudm $v13,$v13,$v24.e0
 vmudm $v14,$v14,$v24.e0
 vmudm $v15,$v15,$v24.e0
 vmudh $v28,$v00,$v18.e0
 vmadh $v28,$v01,$v18.e1
 vmadh $v28,$v02,$v18.e2
 vmadh $v28,$v03,$v18.e3
 vmadh $v28,$v04,$v18.e4
 vmadh $v28,$v05,$v18.e5
 vmadh $v28,$v06,$v18.e6
 vmadh $v28,$v07,$v18.e7
 vmadh $v28,$v08,$v19.e0
 vmadh $v28,$v09,$v19.e1
 vmadh $v28,$v10,$v19.e2
 vmadh $v28,$v11,$v19.e3
 vmadh $v28,$v12,$v19.e4
 vmadh $v28,$v13,$v19.e5
 vmadh $v28,$v14,$v19.e6
 vmadh $v28,$v15,$v19.e7
 vsar $v28,COP2_ACC_MD
 vsar $v31,COP2_ACC_HI
 lpv $v00,0,256,t8
 lpv $v01,0,264,t8
 lpv $v02,0,272,t8
 vaddc $v29,$v29,$v28
 vadd $v30,$v30,$v31
 lpv $v03,0,280,t8
 lpv $v04,0,288,t8
 lpv $v05,0,296,t8
 lpv $v06,0,304,t8
 lpv $v07,0,312,t8
 lpv $v08,0,320,t8
 lpv $v09,0,328,t8
 lpv $v10,0,336,t8
 lpv $v11,0,344,t8
 lpv $v12,0,352,t8
 lpv $v13,0,360,t8
 lpv $v14,0,368,t8
 lpv $v15,0,376,t8
 vmudm $v00,$v00,$v24.e0
 vmudm $v01,$v01,$v24.e0
 vmudm $v02,$v02,$v24.e0
 vmudm $v03,$v03,$v24.e0
 vmudm $v04,$v04,$v24.e0
 vmudm $v05,$v05,$v24.e0
 vmudm $v06,$v06,$v24.e0
 vmudm $v07,$v07,$v24.e0
 vmudm $v08,$v08,$v24.e0
 vmudm $v09,$v09,$v24.e0
 vmudm $v10,$v10,$v24.e0
 vmudm $v11,$v11,$v24.e0
 vmudm $v12,$v12,$v24.e0
 vmudm $v13,$v13,$v24.e0
 vmudm $v14,$v14,$v24.e0
 vmudm $v15,$v15,$v24.e0
 vmudh $v28,$v00,$v20.e0
 vmadh $v28,$v01,$v20.e1
 vmadh $v28,$v02,$v20.e2
 vmadh $v28,$v03,$v20.e3
 vmadh $v28,$v04,$v20.e4
 vmadh $v28,$v05,$v20.e5
 vmadh $v28,$v06,$v20.e6
 vmadh $v28,$v07,$v20.e7
 vmadh $v28,$v08,$v21.e0
 vmadh $v28,$v09,$v21.e1
 vmadh $v28,$v10,$v21.e2
 vmadh $v28,$v11,$v21.e3
 vmadh $v28,$v12,$v21.e4
 vmadh $v28,$v13,$v21.e5
 vmadh $v28,$v14,$v21.e6
 vmadh $v28,$v15,$v21.e7
 vsar $v28,COP2_ACC_MD
 vsar $v31,COP2_ACC_HI
 lpv $v00,0,384,t8
 lpv $v01,0,392,t8
 lpv $v02,0,400,t8
 vaddc $v29,$v29,$v28
 vadd $v30,$v30,$v31
 lpv $v03,0,408,t8
 lpv $v04,0,416,t8
 lpv $v05,0,424,t8
 lpv $v06,0,432,t8
 lpv $v07,0,440,t8
 lpv $v08,0,448,t8
 lpv $v09,0,456,t8
 lpv $v10,0,464,t8
 lpv $v11,0,472,t8
 lpv $v12,0,480,t8
 lpv $v13,0,488,t8
 lpv $v14,0,496,t8
 lpv $v15,0,504,t8
 vmudm $v00,$v00,$v24.e0
 vmudm $v01,$v01,$v24.e0
 vmudm $v02,$v02,$v24.e0
 vmudm $v03,$v03,$v24.e0
 vmudm $v04,$v04,$v24.e0
 vmudm $v05,$v05,$v24.e0
 vmudm $v06,$v06,$v24.e0
 vmudm $v07,$v07,$v24.e0
 vmudm $v08,$v08,$v24.e0
 vmudm $v09,$v09,$v24.e0
 vmudm $v10,$v10,$v24.e0
 vmudm $v11,$v11,$v24.e0
 vmudm $v12,$v12,$v24.e0
 vmudm $v13,$v13,$v24.e0
 vmudm $v14,$v14,$v24.e0
 vmudm $v15,$v15,$v24.e0
 vmudh $v28,$v00,$v22.e0
 vmadh $v28,$v01,$v22.e1
 vmadh $v28,$v02,$v22.e2
 vmadh $v28,$v03,$v22.e3
 vmadh $v28,$v04,$v22.e4
 vmadh $v28,$v05,$v22.e5
 vmadh $v28,$v06,$v22.e6
 vmadh $v28,$v07,$v22.e7
 vmadh $v28,$v08,$v23.e0
 vmadh $v28,$v09,$v23.e1
 vmadh $v28,$v10,$v23.e2
 vmadh $v28,$v11,$v23.e3
 vmadh $v28,$v12,$v23.e4
 vmadh $v28,$v13,$v23.e5
 vmadh $v28,$v14,$v23.e6
 vmadh $v28,$v15,$v23.e7
 vsar $v28,COP2_ACC_MD
 vsar $v31,COP2_ACC_HI
 nop
 nop
 nop
 vaddc $v29,$v29,$v28
 vadd $v30,$v30,$v31
 nop
 nop
 sqv $v29,0,0,t9
 nop
 sqv $v30,0,16,t9
 move t0,s3
 move s3,s1
 move s1,t0
 addiu s6,-1
 bnez s6,.Lk_chunk
 nop
 move s0,s2
 li s4,KO
 li t0,511
 move t1,zero
 jal DMAOut
 nop
 move ra,s7
 jr ra
 nop
ValueDot_Run:
 move s5,a0
 move s2,a2
 move s7,ra
 li s6,8
 ctc2 zero,COP2_CTRL_VCO
 move s0,a1
 li s4,KA
 li t0,255
 move t1,zero
 jal DMAIn
 nop
 li t0,%lo(KV_CONST)
 lqv $v24,0,0,t0
 vxor $v00,$v00,$v00
 li t0,KO
 nop
 nop
 nop
 sqv $v00,0,0,t0
 sqv $v00,0,16,t0
 sqv $v00,0,32,t0
 sqv $v00,0,48,t0
 sqv $v00,0,64,t0
 sqv $v00,0,80,t0
 sqv $v00,0,96,t0
 sqv $v00,0,112,t0
 sqv $v00,0,128,t0
 sqv $v00,0,144,t0
 sqv $v00,0,160,t0
 sqv $v00,0,176,t0
 sqv $v00,0,192,t0
 sqv $v00,0,208,t0
 sqv $v00,0,224,t0
 sqv $v00,0,240,t0
 move s0,s5
 li s4,KW0
 li t0,1023
 move t1,zero
 jal DMAInAsync
 nop
 addiu s5,1024
 li s3,KW0
 li s1,KW1
.Lv2_chunk:
 jal DMAWaitIdle
 nop
 addiu t0,s6,-1
 beqz t0,.Lv2_no_prefetch
 nop
 move s0,s5
 move s4,s1
 li t0,1023
 move t1,zero
 jal DMAInAsync
 nop
 addiu s5,1024
.Lv2_no_prefetch:
 li t0,8
 subu t0,t0,s6
 sll t0,5
 addiu t0,KA
 lqv $v16,0,0,t0
 lqv $v17,0,16,t0
 move t8,s3
 li t9,KO
 li t6,8
.Lv2_features:
 addiu t1,t8,512
 lpv $v00,0,0,t8
 lpv $v01,0,64,t8
 lpv $v02,0,128,t8
 lpv $v03,0,192,t8
 lpv $v04,0,256,t8
 lpv $v05,0,320,t8
 lpv $v06,0,384,t8
 lpv $v07,0,448,t8
 lpv $v08,0,0,t1
 lpv $v09,0,64,t1
 lpv $v10,0,128,t1
 lpv $v11,0,192,t1
 lpv $v12,0,256,t1
 lpv $v13,0,320,t1
 lpv $v14,0,384,t1
 lpv $v15,0,448,t1
 vmudm $v00,$v00,$v24.e0
 vmudm $v01,$v01,$v24.e0
 vmudm $v02,$v02,$v24.e0
 vmudm $v03,$v03,$v24.e0
 vmudm $v04,$v04,$v24.e0
 vmudm $v05,$v05,$v24.e0
 vmudm $v06,$v06,$v24.e0
 vmudm $v07,$v07,$v24.e0
 vmudm $v08,$v08,$v24.e0
 vmudm $v09,$v09,$v24.e0
 vmudm $v10,$v10,$v24.e0
 vmudm $v11,$v11,$v24.e0
 vmudm $v12,$v12,$v24.e0
 vmudm $v13,$v13,$v24.e0
 vmudm $v14,$v14,$v24.e0
 vmudm $v15,$v15,$v24.e0
 vmudh $v28,$v00,$v16.e0
 vmadh $v28,$v01,$v16.e1
 vmadh $v28,$v02,$v16.e2
 vmadh $v28,$v03,$v16.e3
 vmadh $v28,$v04,$v16.e4
 vmadh $v28,$v05,$v16.e5
 vmadh $v28,$v06,$v16.e6
 vmadh $v28,$v07,$v16.e7
 vmadh $v28,$v08,$v17.e0
 vmadh $v28,$v09,$v17.e1
 vmadh $v28,$v10,$v17.e2
 vmadh $v28,$v11,$v17.e3
 vmadh $v28,$v12,$v17.e4
 vmadh $v28,$v13,$v17.e5
 vmadh $v28,$v14,$v17.e6
 vmadh $v28,$v15,$v17.e7
 vsar $v29,COP2_ACC_MD
 vsar $v30,COP2_ACC_HI
 lqv $v04,0,0,t9
 lqv $v05,0,16,t9
 addiu t8,8
 addiu t6,-1
 nop
 vaddc $v29,$v29,$v04
 addiu t9,32
 vadd $v30,$v30,$v05
 nop
 sqv $v29,0,-32,t9
 nop
 nop
 sqv $v30,0,-16,t9
 bnez t6,.Lv2_features
 nop
 move t0,s3
 move s3,s1
 move s1,t0
 addiu s6,-1
 bnez s6,.Lv2_chunk
 nop
 move s0,s2
 li s4,KO
 li t0,255
 move t1,zero
 jal DMAOut
 nop
 move ra,s7
 jr ra
 nop
