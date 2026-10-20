/*
 * A-P1 EBUS test-mode windows.  Every routine here runs with MI EBUS test mode ON between its two MI_MODE writes,
 * so it uses registers only: no stack, no calls, no cached data access, no exceptions possible (the caller
 * passes aligned KSEG1 addresses inside one 4 KiB test buffer).  Each routine is <= 512 B and 32-byte aligned
 * (one VR4300 I-cache line; the task asks for 16).  Parameter/result block (uint64_t[16], KSEG1, pointer in a0):
 *    0 target address   8 MI_MODE value to set EBUS   16 MI_MODE value to clear EBUS   24 write value
 *   32 timing iterations
 *   40 MI_MODE readback after set   48 MI_MODE readback after clear   56 EBUS read-back / last read value
 *   64 Count ticks (timing)         72 XOR / counter accumulator (timing)
 * All parameter loads happen before EBUS is set; all result stores happen after the MI_MODE clear is read back.
 * "Dry" calls pass set/clear values without the command bits, so the same instruction path runs with EBUS off.
 */
#include <regdef.h>

    .set noreorder
    .set noat
    .text

#define PROLOG \
    ld   t0, 0(a0);   /* target address */ \
    ld   t1, 8(a0);   /* MI_MODE set value */ \
    ld   t2, 16(a0);  /* MI_MODE clear value */ \
    ld   t3, 24(a0);  /* write value */ \
    lui  t7, 0xA430   /* MI_MODE */

#define EBUS_ON \
    sw   t1, 0(t7); \
    lw   t4, 0(t7)

#define EBUS_OFF \
    sw   t2, 0(t7); \
    lw   t6, 0(t7)

#define EPILOG_RW \
    sd   t4, 40(a0); \
    sd   t6, 48(a0); \
    sd   t5, 56(a0); \
    jr   ra; \
    nop

/* case 0: toggle only, no RDRAM access */
    .balign 32
    .globl ebus_toggle
    .type ebus_toggle, @function
ebus_toggle:
    PROLOG
    EBUS_ON
    move t5, zero
    EBUS_OFF
    EPILOG_RW
    .size ebus_toggle, . - ebus_toggle

#define RD_WIN(name, ldop) \
    .balign 32; \
    .globl name; \
    .type name, @function; \
name: \
    PROLOG; \
    EBUS_ON; \
    ldop t5, 0(t0); \
    EBUS_OFF; \
    EPILOG_RW; \
    .size name, . - name

    RD_WIN(ebus_rd_w, lw)
    RD_WIN(ebus_rd_h, lhu)
    RD_WIN(ebus_rd_b, lbu)
    RD_WIN(ebus_rd_d, ld)

/* write through EBUS, then read the same width back through EBUS */
#define WR_WIN(name, stop, ldop) \
    .balign 32; \
    .globl name; \
    .type name, @function; \
name: \
    PROLOG; \
    EBUS_ON; \
    stop t3, 0(t0); \
    ldop t5, 0(t0); \
    EBUS_OFF; \
    EPILOG_RW; \
    .size name, . - name

    WR_WIN(ebus_wr_w, sw, lw)
    WR_WIN(ebus_wr_h, sh, lhu)
    WR_WIN(ebus_wr_b, sb, lbu)
    WR_WIN(ebus_wr_d, sd, ld)

/* timing: iters * 8 accesses; Count read inside the window; XOR accumulator keeps the reads live.  The stores
 * variant finishes with one EBUS read (v0 = last address) so the buffered stores have drained before Count. */
#define TIME_PRE \
    PROLOG; \
    ld   t8, 32(a0); \
    move t6, zero; \
    move t9, zero; \
    EBUS_ON; \
    mfc0 t5, $9

#define TIME_POST \
    mfc0 v1, $9; \
    sw   t2, 0(t7); \
    lw   a2, 0(t7); \
    subu a3, v1, t5; \
    sd   t4, 40(a0); \
    sd   a2, 48(a0); \
    sd   a1, 56(a0); \
    sd   a3, 64(a0); \
    sd   t6, 72(a0); \
    jr   ra; \
    nop

    .balign 32
    .globl ebus_time_lw
    .type ebus_time_lw, @function
ebus_time_lw:
    TIME_PRE
1:  addu v0, t0, t9
    .set i, 0
    .rept 8
    lw   a1, i(v0)
    xor  t6, t6, a1
    .set i, i + 4
    .endr
    addiu t9, t9, 32
    andi t9, t9, 0xFFF
    addiu t8, t8, -1
    bnez t8, 1b
    nop
    TIME_POST
    .size ebus_time_lw, . - ebus_time_lw

    .balign 32
    .globl ebus_time_ld
    .type ebus_time_ld, @function
ebus_time_ld:
    TIME_PRE
1:  addu v0, t0, t9
    .set i, 0
    .rept 8
    ld   a1, i(v0)
    xor  t6, t6, a1
    .set i, i + 8
    .endr
    addiu t9, t9, 64
    andi t9, t9, 0xFFF
    addiu t8, t8, -1
    bnez t8, 1b
    nop
    TIME_POST
    .size ebus_time_ld, . - ebus_time_ld

    .balign 32
    .globl ebus_time_sw
    .type ebus_time_sw, @function
ebus_time_sw:
    TIME_PRE
1:  addu v0, t0, t9
    .set i, 0
    .rept 8
    sw   t6, i(v0)
    addiu t6, t6, 1
    .set i, i + 4
    .endr
    addiu t9, t9, 32
    andi t9, t9, 0xFFF
    addiu t8, t8, -1
    bnez t8, 1b
    nop
    lw   a1, 0(v0)
    TIME_POST
    .size ebus_time_sw, . - ebus_time_sw
