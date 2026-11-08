/* Compile the real guest reader against a deterministic PI/chain model. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define E_VOCAB 16384
#define E_D 512
typedef struct { unsigned rows, cols; const uint8_t *codes, *scales; } e_mat;
typedef struct { e_mat g3_head_a, g3_head_b; bool (*g3_read_input)(void *, unsigned, float *); void *g3_input_ctx; } e_model;
static e_model model;
static struct { int policy, pending; } stream;
static struct { unsigned stopped, sd_hold, pending; } chain;
static int chain_hw;
static bool irq_mode, broken, inject_reset;
static unsigned sd_pending;
static bool sd_service(bool force) { (void)force; return false; }
static unsigned resets, quiesces, fences, dmas, polls, wbi, inv;
static uint8_t rom[544];
static uint32_t rom_start;
static bool policy_irq(int policy) { (void)policy; return irq_mode; }
static bool chain_quiesce(void) { ++quiesces; chain.stopped = 1; chain.pending = 0; return true; }
static void fence_pending(void) { ++fences; stream.pending = 0; }
static void disable_interrupts(void) {}
static void enable_interrupts(void) {}
static void w7_chain_poll(void *c, const void *h) { (void)c; (void)h; ++polls; }
static uint32_t sc64aux_pi_reset_count(void) { return resets; }
static void kernel_cache_wbi(void *p, size_t n) { (void)p; (void)n; ++wbi; }
static void kernel_cache_inv(void *p, size_t n) { (void)p; (void)n; ++inv; }
static void dma_read(void *dest, uint32_t source, size_t n) {
    if ((irq_mode && (!chain.stopped || chain.pending || chain.sd_hold != 1)) ||
        (!irq_mode && stream.pending) || source < rom_start || source + n > rom_start + sizeof rom ||
        (source & 65535u) + n > 65536u || ((uintptr_t)dest & 15u)) broken = true;
    memcpy(dest, rom + (source - rom_start), n); ++dmas;
    if (inject_reset) ++resets;
}
static bool file_info(const char *name, uint32_t *addr, uint32_t *size) { (void)name; (void)addr; (void)size; return false; }
static bool load_asset(const char *name, void **p, size_t *n) { (void)name; (void)p; (void)n; return false; }
#include "guest_binding.h"
int main(void) {
    memset(rom, 0x99, 256);
    for (unsigned i = 256; i < 272; i += 2) { rom[i] = 0x40; rom[i+1] = 0; }
    memset(rom+272, 0xaa, 256);
    for (unsigned i = 528; i < 544; i += 2) { rom[i] = 0x40; rom[i+1] = 0; }
    g3_rows_rom = rom_start = 0x1000fff0u;
#if G3_INPUT_ROW_CACHE
    g3_cache_clear();
#endif
    float out[E_D];
    irq_mode = true; chain.sd_hold = 1; chain.pending = 1;
    if (!g3_read_input(NULL, 0, out) || broken || dmas != 2 || quiesces != 1 ||
        chain.stopped || chain.sd_hold != 1 || polls != 1 || wbi != 1 || inv != 1) return 1;
    for (unsigned i = 0; i < E_D; ++i) if (out[i] != 0.5f) return 2;
#if G3_INPUT_ROW_CACHE
    /* A hit neither touches PI nor consumes a deferred SD job; the actual
     * scheduler must still deliver it before the Engram consumer. */
    sd_pending = 1; chain.pending = 1;
    if (!g3_read_input(NULL, 0, out) || dmas != 2 || quiesces != 1 || sd_pending != 1 || !chain.pending) return 6;
    sd_pending = 0;
#if G3_INPUT_CACHE_WAYS > 1
    if (!g3_read_input(NULL,1,out) || out[0] != 1.0f) return 8;
    unsigned prior_dmas=dmas, prior_quiesces=quiesces;
    if (!g3_read_input(NULL,0,out) || out[0] != 0.5f || dmas!=prior_dmas || quiesces!=prior_quiesces) return 9;
#endif
    g3_cache_clear();
#endif
    chain.stopped = 1; chain.pending = 1; inject_reset = true;
    if (g3_read_input(NULL, 0, out) || chain.stopped != 1 || chain.sd_hold != 1) return 3;
#if G3_INPUT_ROW_CACHE
    if (g3_cached_token != E_VOCAB) return 7;
#endif
    inject_reset = false; irq_mode = false; stream.pending = 1;
    if (!g3_read_input(NULL, 0, out) || fences != 1 || stream.pending || broken) return 4;
    if (g3_read_input(NULL, E_VOCAB, out)) return 5;
#if G3_INPUT_ROW_CACHE && G3_INPUT_CACHE_WAYS > 1
    g3_cache_clear();
    if (!g3_read_input(NULL,0,out)) return 10;
    inject_reset=true;
    if (g3_read_input(NULL,1,out)) return 11;
    inject_reset=false;
    unsigned before=dmas;
    if (!g3_read_input(NULL,0,out) || out[0]!=0.5f || dmas!=before) return 12;
    if (!g3_read_input(NULL,1,out) || out[0]!=1.0f || dmas==before) return 13;
#endif
    puts("guest PI reader scheduler/SD-hold, reset, cache and 64KiB split: PASS");
    return 0;
}
