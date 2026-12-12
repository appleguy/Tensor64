#include <libdragon.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "../common/t64_status.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "fixture.h"

DEFINE_RSP_UCODE(rsp_core);

enum { D=512, HEAD=128, SWEEPS=8, TOKENS=4, STRIPE=64, TRIALS=3, MODES=4 };
enum { RESIDENT=0, STREAM=1, CPU_SERIAL=2, SP_SERIAL=3 };
enum { COUNT_HZ=46875000, HUNG=COUNT_HZ };
#define ALIGNED __attribute__((aligned(16)))
#define PI_STATUS_REG (*(volatile uint32_t *)0xA4600010u)
#include "../common/t64_pi_profile.h"
#define PROGRESS (SP_DMEM[0xf10 / 4])

static int8_t weights[2][D * D] ALIGNED;
static int8_t resident_head[HEAD * D] ALIGNED;
static int8_t streamed_head[HEAD * D] ALIGNED;
static int16_t state[2][D] ALIGNED;
static int16_t projection[D] ALIGNED;
static uint32_t args[6] ALIGNED;
static uint32_t cart_head;

typedef struct {
    uint32_t launch, first, seen_end, halt;
    uint32_t cpu_ticks;
} stamp;

static uint32_t hash32(const void *ptr, unsigned n) {
    const uint8_t *p = ptr;
    uint32_t h = 2166136261u;
    while (n--) h = (h ^ *p++) * 16777619u;
    return h;
}

/* DMA publishes one whole stripe; CPU touches only already published stripes.
 * state[prev] stays read-only until the entire projection finishes.
 */
static void activate(unsigned n, const int16_t *prev, const int16_t *drive, int16_t *next) {
    const unsigned base = n * STRIPE;
    data_cache_hit_invalidate(projection + base, STRIPE * sizeof(int16_t));
    for (unsigned r = base; r < base + STRIPE; ++r) {
        int y = projection[r] + (prev[r] >> 1) + (drive[r] >> 2);
        y = y < -3072 ? -3072 : y;
        y = y > 3072 ? 3072 : y;
        next[r] = (int16_t)y;
    }
}

static bool run_projection(const int8_t *w, unsigned prev, const int16_t *drive,
                           unsigned stripes, unsigned mode, stamp *s) {
    int16_t *x = state[prev], *next = state[1 - prev];
    args[0] = PhysicalAddr(x);
    args[1] = PhysicalAddr(w);
    args[2] = PhysicalAddr(projection);
    args[3] = stripes;
    args[4] = 0;
    args[5] = mode == SP_SERIAL;
    data_cache_hit_writeback(args, sizeof(args));
    rsp_load_data(args, sizeof(args), 0xf00);
    s->launch = TICKS_READ();
    s->cpu_ticks = 0;
    rsp_run_async();
    for (unsigned n = 0; n < stripes; ++n) {
        while (PROGRESS <= n) {
            if ((*SP_STATUS & SP_STATUS_HALTED) || TICKS_READ() - s->launch > HUNG) {
                /* BREAK may race the last read of the mailbox. */
                if (PROGRESS <= n) return false;
                break;
            }
        }
        uint32_t t = TICKS_READ();
        if (!n) s->first = t;
        if (n+1 == stripes) s->seen_end = t;
        if (drive && mode != CPU_SERIAL) {
            activate(n, x, drive, next);
            s->cpu_ticks += TICKS_READ() - t;
        }
    }
    while (!(*SP_STATUS & SP_STATUS_HALTED)) {
        if (TICKS_READ() - s->launch > HUNG) return false;
    }
    s->halt = TICKS_READ();
    if (drive) {
        if (mode == CPU_SERIAL) {
            uint32_t a = TICKS_READ();
            for (unsigned n = 0; n < stripes; ++n) activate(n, x, drive, next);
            s->cpu_ticks = TICKS_READ() - a;
        }
        /* Hand cached writes to the next SP act DMA. */
        data_cache_hit_writeback(next, D * sizeof(*next));
    } else {
        data_cache_hit_invalidate(projection, HEAD * sizeof(*projection));
    }
    return true;
}

static unsigned top(void) {
    unsigned best = 0;
    for (unsigned i = 1; i < HEAD; ++i) {
        if (projection[i] > projection[best]) best = i;
    }
    return best;
}

static bool token(unsigned mode, unsigned trial, unsigned id, unsigned *bank, bool audit) {
    stamp body[SWEEPS], head;
    bool pi = mode == STREAM || mode == CPU_SERIAL;
    uint32_t boot = 0, phase = 0, restore = 0;
    if (pi) {
        dma_wait();
        boot = t64_pi_read();
        phase = t64_pi_set(T64_PI_WINDOW);
        if (phase != T64_PI_WINDOW) {
            t64_pi_set(boot);
            return false;
        }
    }
    uint32_t t0 = TICKS_READ(), pi_start = 0, pi_observed = 0;
    uint32_t bad_sweep = 0;
    if (mode == STREAM) {
        pi_start = TICKS_READ();
        dma_read_async(streamed_head, cart_head, sizeof(streamed_head));
    }
    for (unsigned k = 0; k < SWEEPS; ++k) {
        if (!run_projection(weights[k & 1], *bank, vectors[id+1], D / STRIPE, mode, &body[k]))
            goto fail;
        *bank ^= 1;
        if (audit && memcmp(state[*bank], golden_state[id*SWEEPS+k], sizeof(state[0])) != 0)
            bad_sweep |= 1u << k;
        if (mode == STREAM && !pi_observed && !(PI_STATUS_REG & 3u)) pi_observed = TICKS_READ();
    }
    if (mode == CPU_SERIAL) {
        pi_start = TICKS_READ();
        dma_read_async(streamed_head, cart_head, sizeof(streamed_head));
    }
    if (pi) {
        dma_wait();
        if (!pi_observed) pi_observed = TICKS_READ();
    }
    if (!run_projection(pi ? streamed_head : resident_head, *bank, NULL, HEAD / STRIPE,
                        mode, &head)) goto fail;
    unsigned id_best = top();
    uint32_t end = TICKS_READ();
    if (pi) {
        dma_wait();
        restore = t64_pi_set(boot);
        if (restore != boot) return false;
    }
    /* Timed lanes do no hashing or logging until all work is finished. */
    uint32_t x = hash32(state[*bank], D * sizeof(int16_t));
    uint32_t z = hash32(projection, HEAD * sizeof(int16_t));
    uint32_t h = pi ? hash32(streamed_head, sizeof(streamed_head)) : HEAD_HASH;
    bool ok = x == state_hash[id][SWEEPS-1] && z == logit_hash[id] && id_best == winner[id]
              && h == HEAD_HASH && !bad_sweep
              && (!audit || memcmp(projection, golden_logits[id], sizeof(golden_logits[0])) == 0);
    if (pi)
        debugf("CEIL,WINDOW,mode=%u,trial=%u,id=%u,audit=%u,boot=%08lx,phase=%08lx,restore=%08lx\n",
               mode, trial, id, audit, (unsigned long)boot, (unsigned long)phase, (unsigned long)restore);
    if (!audit) {
        uint32_t active=0, overlap=0, cpu=0, tail=0;
        for (unsigned k=0; k<SWEEPS; ++k) {
            active += body[k].seen_end - body[k].launch;
            overlap += body[k].seen_end - body[k].first;
            cpu += body[k].cpu_ticks;
            tail += body[k].halt - body[k].seen_end;
        }
        debugf("CEIL,TOKEN,v=1,mode=%u,trial=%u,id=%u,count=%lu,active=%lu,stripe_window=%lu,cpu=%lu,tail=%lu,head=%lu,pi_bytes=%u,pi_start=%lu,pi_done_ub=%lu,state=%08lx,logits=%08lx,asset=%08lx,top=%u,ok=%u\n",
               mode, trial, id, (unsigned long)(end-t0), (unsigned long)active, (unsigned long)overlap,
               (unsigned long)cpu, (unsigned long)tail, (unsigned long)(end-head.launch),
               pi ? (unsigned)sizeof(streamed_head) : 0, pi ? (unsigned long)(pi_start-t0) : 0,
               pi ? (unsigned long)(pi_observed-t0) : 0, (unsigned long)x, (unsigned long)z, (unsigned long)h, id_best, ok);
        if (trial==0 && id==1) {
            for (unsigned k=0; k<SWEEPS; ++k)
                debugf("CEIL,SWEEP,v=1,mode=%u,k=%u,launch=%lu,first=%lu,last=%lu,halt=%lu,cpu=%lu\n",
                       mode, k, (unsigned long)(body[k].launch-t0), (unsigned long)(body[k].first-t0),
                       (unsigned long)(body[k].seen_end-t0), (unsigned long)(body[k].halt-t0),
                       (unsigned long)body[k].cpu_ticks);
        }
    } else {
        debugf("CEIL,AUDIT,v=1,id=%u,sweeps=%u,bad=%02lx,state=%08lx,logits=%08lx,top=%u,ok=%u\n",
            id, SWEEPS, (unsigned long)bad_sweep, (unsigned long)x, (unsigned long)z, id_best, ok);
    }
    return ok;
 fail:
    if (pi) {
        dma_wait();
        t64_pi_set(boot);
    }
    return false;
}

static void reset_state(void) {
    memcpy(state[0], vectors[0], sizeof(state[0]));
    data_cache_hit_writeback(state[0], sizeof(state[0]));
}

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("Recurrent Core", "ceiling-v1");
    debug_init_usblog();
    debug_init_emulog();
    sc64aux_init(NULL);
    rsp_init();
    wait_ms(3000);
    bool ok = dfs_init(DFS_DEFAULT_LOCATION) == DFS_ESUCCESS;
    const uint32_t body_cart = ok ? dfs_rom_addr("body.bin") : 0;
    /* DragonFS returns the KSEG1 mapping, not the PI bus address. */
    cart_head = ok ? (dfs_rom_addr("head.bin") & 0x1fffffffu) : 0;
    ok = ok && body_cart && cart_head >= 0x10000000u && dfs_rom_size("body.bin") == sizeof(weights)
                                   && dfs_rom_size("head.bin") == sizeof(resident_head);
    if (ok) {
        dma_read(weights, body_cart, sizeof(weights));
        dma_read(resident_head, cart_head, sizeof(resident_head));
        ok = hash32(weights, sizeof(weights)) == BODY_HASH
             && hash32(resident_head, sizeof(resident_head)) == HEAD_HASH;
    }
    if (ok) {
        data_cache_hit_writeback_invalidate(streamed_head, sizeof(streamed_head));
        data_cache_hit_writeback_invalidate(projection, sizeof(projection));
        rsp_load(&rsp_core);
    }
    debugf("CEIL,START,v=2,gateware_required=" T64_PI_REQUIRED ",seed=%08lx,d=%u,loops=%u,head=%u,tokens=%u,trials=%u,body_bytes=%u,boot_ok=%u,count_hz_nominal=%u\n",
           (unsigned long)INIT_SEED,D,SWEEPS,HEAD,TOKENS,TRIALS,(unsigned)sizeof(weights),ok,COUNT_HZ);
    for (unsigned trial=0; ok && trial<TRIALS; ++trial) {
        for (unsigned offset=0; ok && offset<MODES; ++offset) {
            unsigned mode=(offset+trial)%MODES, bank=0;
            reset_state();
            for (unsigned id=0; ok && id<TOKENS; ++id) {
                ok=token(mode,trial,id,&bank,false);
                sc64aux_poll();
            }
        }
    }
    if (ok) {
        unsigned bank=0;
        reset_state();
        for (unsigned id=0; ok && id<TOKENS; ++id) ok=token(STREAM,0,id,&bank,true);
    }
    debugf("CEIL,DONE,v=1,ok=%u,sp_status=%08lx,progress=%lu\n",ok,
           (unsigned long)*SP_STATUS,(unsigned long)PROGRESS);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
