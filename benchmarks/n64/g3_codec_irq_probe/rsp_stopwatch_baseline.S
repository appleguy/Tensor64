#include <rsp.inc>
.set noreorder
.set at
.text
.globl _start
_start:
 lw s2, 0x180(zero)
.Louter:
#if CODEC_FORMAT != 0
 # Encoded tile [0x800,0xc00); codebook [0xc00,0xc07]; decoded
 # paired weights [0x400,0x800). No DMA or caller owns these regions
 # concurrently in this resident-body probe.
#if CODEC_FORMAT == 1
 lbu t0,0xc10(zero)
 beqz t0,.Lcompressed_tile
 nop
 li s3,0x400
 li s4,0x800
 li t0,0x800
.Lraw_copy:
 lbu t1,0(t0)
 addiu t0,t0,1
 sb t1,0(s3)
 addiu s3,s3,1
 bne s3,s4,.Lraw_copy
 nop
 b .Ldecoded_tile
 nop
.Lcompressed_tile:
#endif
 li t0,0
 li s3,0x400
 li s4,0x800
.Ldecode_pair:
 jal .Ldecode_symbol
 nop
 move t6,v0
 jal .Ldecode_symbol
 nop
 xori v0,v0,8
 sll v0,v0,4
 or v0,v0,t6
 sb v0,0(s3)
 addiu s3,s3,1
 bne s3,s4,.Ldecode_pair
 nop
.Ldecoded_tile:
#endif
 li s0, 0x400
 li s1, 0
 li s4, 0x080
 li t9, 0x0c0
 li a2, 0x0c0
 vxor $v00, $v00, $v00
 li t0, 0x0c0
 sqv $v00, 0, 0x00, t0
 sqv $v00, 0, 0x10, t0
 sqv $v00, 0, 0x20, t0
 sqv $v00, 0, 0x30, t0
 sqv $v00, 0, 0x40, t0
 sqv $v00, 0, 0x50, t0
 sqv $v00, 0, 0x60, t0
 sqv $v00, 0, 0x70, t0
 li t0, 0
 lqv $v16, 0, 0x00, t0
 lqv $v17, 0, 0x10, t0
 lqv $v18, 0, 0x20, t0
 lqv $v19, 0, 0x30, t0
 lqv $v20, 0, 0x40, t0
 lqv $v21, 0, 0x50, t0
 lqv $v22, 0, 0x60, t0
 lqv $v23, 0, 0x70, t0
 lw t2, 0x090(zero)
 sll t2, t2, 3
 sra t3, t2, 16
 li t0, 0x350
 lqv $v24, 0, 0, t0
 mtc2 t2, $v24.e5
 mtc2 t3, $v24.e6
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

 addiu s2, s2, -1
 bnez s2, .Louter
 nop
 break
 nop

#if CODEC_FORMAT != 0
# t0 = bit offset, v0 = decoded unsigned Q4 code. The encoded stream is
# MSB-first; an extra harmless read can land in the separate codebook area.
.Ldecode_symbol:
 srl t1,t0,3
 addiu t1,t1,0x800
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
 addiu t2,t2,0xc00
 lbu v0,0(t2)
 jr ra
 nop
.Ldecode_escape:
 srl t1,t0,3
 addiu t1,t1,0x800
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
.data
.align 3
.word 0, 0
