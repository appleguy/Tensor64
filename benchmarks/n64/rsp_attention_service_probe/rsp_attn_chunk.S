#include <rsp.inc>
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
#if T64_RSP_OPP2
 vsar $v28,COP2_ACC_MD
 vsar $v31,COP2_ACC_HI
 lpv $v00,0,256,t8
 lpv $v01,0,264,t8
 vaddc $v29,$v29,$v28
 vadd $v30,$v30,$v31
#else
 vsar $v28,COP2_ACC_MD
 vsar $v31,COP2_ACC_HI
 nop
 nop
 nop
 vaddc $v29,$v29,$v28
 vadd $v30,$v30,$v31
 lpv $v00,0,256,t8
 lpv $v01,0,264,t8
#endif
 addiu s1,-1
 bnez s1,.Lloop
 nop
 break
 nop
#include <rsp_dma.inc>
.data
.align 3
.word 0,0
