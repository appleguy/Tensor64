#include <rsp.inc>
# Continuous SP DMA load generator for cpu_data_path_probe (b-5fbif.9).
# Streams 2 KiB RDRAM->DMEM[0x800] reads back to back (the next DMA is
# queued as soon as DMA_FULL clears) over a 64 KiB RDRAM ring whose physical
# base the CPU writes at DMEM[0x7F4]. DMEM[0x7F0] counts issued DMAs. The CPU
# stops the loop by setting SP_STATUS SIG0; the RSP drains DMA and breaks.
# DMEM[0x000..0x7EF] is never touched here (CPU DMEM rows use 0x000..0x3FF).
.set noreorder
.set at
.data
    .word 0x54363443   # placeholder; libdragon needs a non-empty DMEM image
.text
.globl _start
_start:
    lw s0, 0x7F4(zero)
    move s1, zero
    move s2, zero
    addiu t2, zero, 0x800
    addiu t4, zero, 2047
.Lloop:
    mfc0 t0, COP0_SP_STATUS
    andi t0, t0, 0x80
    bnez t0, .Ldone
    nop
.Lwait_full:
    mfc0 t1, COP0_DMA_FULL
    bnez t1, .Lwait_full
    nop
    mtc0 t2, COP0_DMA_SPADDR
    addu t3, s0, s2
    mtc0 t3, COP0_DMA_RAMADDR
    mtc0 t4, COP0_DMA_READ
    addiu s1, s1, 1
    sw s1, 0x7F0(zero)
    addiu s2, s2, 2048
    andi s2, s2, 0xFFFF
    j .Lloop
    nop
.Ldone:
    mfc0 t1, COP0_DMA_BUSY
    bnez t1, .Ldone
    nop
    break
    nop
