#include "reuse_marks.h"

/* Binding supplied by the fixed-address Peak3 recipe. */
extern uint32_t reuse_peek(uint32_t address);
extern void reuse_poke(uint32_t address, uint32_t value);
extern bool reuse_command(unsigned command, unsigned arg0, unsigned arg1);
extern void reuse_retain(unsigned error) __attribute__((noreturn));
extern uint32_t reuse_rows;
extern uint8_t reuse_rom_there;
extern const struct reuse_object reuse_objects[2];
extern void **reuse_impure;
extern int fprintf(void *file, const char *format, ...);

uint32_t reuse_kept, reuse_attention_reads, reuse_published, reuse_checked_ticks;
static unsigned previous_write;

static uint32_t count(void)
{
    uint32_t ticks;
    __asm__ volatile("mfc0 %0,$9" : "=r"(ticks));
    return ticks;
}

static void writable(bool enabled)
{
    if (!reuse_command('C', 1, enabled ? 1 : previous_write))
        reuse_retain(253);
    if (enabled)
        previous_write = reuse_peek(0x1fff0008u) & 1u;
}

uint32_t reuse_read_word(uint32_t address)
{
    return reuse_peek(address);
}

void reuse_write_word(uint32_t address, uint32_t value)
{
    reuse_poke(address, value);
    if (reuse_peek(address) != value)
        reuse_retain(253);
}

void reuse_start(void)
{
    uint32_t start = count();
    for (unsigned i = 0; i < 2; ++i) {
        const struct reuse_object *object = &reuse_objects[i];
        uint32_t magic = reuse_read_word(object->mark);
        if (!magic)
            continue;
        /* Test before enabling writes. A hit does not need a config command. */
        if (reuse_matches(object, magic)) {
            reuse_kept |= 1u << i;
        } else {
            writable(true);
            reuse_write_word(object->mark, 0);
            writable(false);
        }
    }
    reuse_checked_ticks = count() - start;
}

void reuse_finish(void)
{
    unsigned complete = (reuse_rows == 41377u ? REUSE_TABLE : 0u) |
                        (reuse_attention_reads == 320u ? REUSE_ATTENTION : 0u);
    if (reuse_rom_there)
        complete |= REUSE_TABLE | REUSE_ATTENTION;
    complete &= ~reuse_kept;
    if (complete == 0)
        return;
    writable(true);
    for (unsigned i = 0; i < 2; ++i)
        if ((complete & 1u << i) && reuse_publish(&reuse_objects[i]))
            reuse_published |= 1u << i;
    writable(false);
}

void reuse_report(void)
{
    fprintf(reuse_impure[3], "TBDS,REUSE,kept=%u,published=%u,check_ticks=%u,attention_reads=%u,rows=%u\n",
            reuse_kept, reuse_published, reuse_checked_ticks, reuse_attention_reads, reuse_rows);
}

/* — t64-build (gpt-6.2-sol, medium) */
