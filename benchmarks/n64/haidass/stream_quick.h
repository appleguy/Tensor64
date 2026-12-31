/* HD_QUICK: the stream's next read starts in front of libdragon's interrupt entry,
 * before it saves any register, so the bus does not sit idle through that save.
 * The idea is vq_quick's (tinybrain/v8_image_c_queue.h); this one only needs the
 * two kernel registers, because libdragon still runs stream_done as before and
 * that does the books. Included by console_stream.h.
 *
 * C arms `quick` with interrupts off, only when nothing has to use the bus between
 * the two reads (no card transfer ending, no rows wanted). */

static struct {
    volatile uint32_t len;             /* bytes - 1; 0: not armed */
    volatile uint32_t ram, cart;
    volatile uint32_t started;         /* the entry has started it */
    uint8_t slot, slot_next, slots_open;   /* the ring as it will be then */
} quick __asm__("hd_quick_state") __attribute__((used, aligned(16)));
static uint32_t quick_starts;

__asm__(
"    .section .text.hd_quick,\"ax\",@progbits\n    .p2align 5\n    .globl hd_quick\n    .type hd_quick,@function\n"
"    .set push\n    .set noreorder\n    .set noat\n"
"hd_quick:\n"
/* an interrupt, and only the RCP's */
"    mfc0 $26,$13\n    andi $26,$26,0x47c\n    addiu $26,$26,-0x400\n    bnez $26,8f\n    lui $26,0xa430\n"
/* of the RCP's, only PI */
"    lw $27,8($26)\n    lw $26,12($26)\n    and $27,$27,$26\n    addiu $27,$27,-16\n    bnez $27,8f\n    nop\n"
"    lui $27,%hi(hd_quick_state)\n    lw $27,%lo(hd_quick_state)($27)\n    beqz $27,8f\n    lui $26,0xa460\n"
"    lui $27,%hi(hd_quick_state+4)\n    lw $27,%lo(hd_quick_state+4)($27)\n    sw $27,0($26)\n"
"    lui $27,%hi(hd_quick_state+8)\n    lw $27,%lo(hd_quick_state+8)($27)\n    sw $27,4($26)\n"
"    lui $27,%hi(hd_quick_state)\n    lw $27,%lo(hd_quick_state)($27)\n    sw $27,12($26)\n"
"    lui $27,%hi(hd_quick_state)\n    sw $0,%lo(hd_quick_state)($27)\n"
"    sw $26,%lo(hd_quick_state+12)($27)\n"          /* any value but 0 */
"8:  j inthandler\n    nop\n"
"    .set pop\n    .size hd_quick,.-hd_quick\n    .text\n");
extern char hd_quick[];

/* Put a jump to the entry at the general exception vector, where libdragon's is. */
static void quick_open(void)
{
    volatile uint32_t *const vector = (volatile uint32_t *)0x80000180u;
    disable_interrupts();
    if (*vector >> 26 == 2u) {         /* a plain jump, as expected */
        data_cache_hit_writeback_invalidate((void *)vector, 16);
        *(volatile uint32_t *)0xa0000180u = 0x08000000u | (((uint32_t)(uintptr_t)hd_quick >> 2) & 0x3ffffffu);
        MEMORY_BARRIER();
        inst_cache_hit_invalidate((void *)vector, 32);
    }
    enable_interrupts();
}
