# Generates rsp_route.S: 30 int8 router rows x 512 columns against an int16 offset activation. Two rows per DMA chunk.
# score lanes: acc = sum 256*w * (x+8192) (LPV signed bytes <<8 times unsigned x'), read as three 16-bit limbs per row.
L = []
e = L.append
e('''#include <rsp.inc>
.set noreorder
.set noat
.text
.globl _start
/* [000,400) x' = x + 8192 as uint16 [400,800) [800,c00) weight chunks, two rows each
 * [c00,c60) [c60,cc0) result limbs LO,MD,HI per row, [f00) command: x', weights, out, chunks */
.macro waitdma
1:
    mfc0  t0, $4
    andi  t0, t0, 0x0c
    bnez  t0, 1b
    nop
.endm
_start:
    lw    s0, 0xf00(zero)
    lw    s1, 0xf04(zero)
    lw    s2, 0xf08(zero)
    lw    s3, 0xf0c(zero)
    mtc0  zero, $0
    mtc0  s0, $1
    ori   t0, zero, 1023
    mtc0  t0, $2
    waitdma
    ori   s5, zero, 0x400
    mtc0  s5, $0
    mtc0  s1, $1
    ori   t0, zero, 1023
    mtc0  t0, $2
    addiu s1, s1, 1024
    ori   s6, zero, 0xc00
.Lchunk:
    waitdma
    addiu s3, s3, -1
    beqz  s3, .Lnonext
    xori  t1, s5, 0xc00
    mtc0  t1, $0
    mtc0  s1, $1
    ori   t0, zero, 1023
    mtc0  t0, $2
    addiu s1, s1, 1024
.Lnonext:
    move  t2, s5
    move  t3, s6
    ori   t4, zero, 2
.Lrow:''')
N = 64
def blk(j):
    return j % 4
for j in range(2):
    e(f'    lqv   $v{blk(j):02d}, 0, {16*j}, zero')
    e(f'    lpv   $v{4+blk(j):02d}, 0, {8*j}, t2')
for j in range(N):
    k = j + 2
    if k < N:
        e(f'    lqv   $v{blk(k):02d}, 0, {16*k}, zero')
        e(f'    lpv   $v{4+blk(k):02d}, 0, {8*k}, t2')
    op = 'vmudm' if j == 0 else 'vmadm'
    e(f'    {op} $v25, $v{4+blk(j):02d}, $v{blk(j):02d}')
e('''    vsar  $v24, COP2_ACC_LO
    vsar  $v26, COP2_ACC_MD
    vsar  $v27, COP2_ACC_HI
    sqv   $v24, 0, 0, t3
    sqv   $v26, 0, 16, t3
    sqv   $v27, 0, 32, t3
    addiu t2, t2, 512
    addiu t4, t4, -1
    bnez  t4, .Lrow
    addiu t3, t3, 48
    waitdma
    mtc0  s6, $0
    mtc0  s2, $1
    ori   t0, zero, 95
    mtc0  t0, $3
    addiu s2, s2, 96
    xori  s6, s6, 0x60
    move  s5, t1
    bnez  s3, .Lchunk
    nop
    waitdma
    break
    nop
.data
.balign 8
.word 0, 0''')
open('rsp_route.S', 'w').write('\n'.join(L) + '\n')
