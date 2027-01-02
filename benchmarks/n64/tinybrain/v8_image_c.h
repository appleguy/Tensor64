#ifndef T64_V8_IMAGE_C_H
#define T64_V8_IMAGE_C_H
/* Single owner. Use after normal status/AUX startup, without an SDK mount.
 * No other PI, cart, USB, AUX or SD access between begin and finish.
 * Supply verified allocations to v8_staged_file separately. Mixed builds
 * define V8C_ENABLE_PACKED to admit the second, disjoint allocation.
 * Drain all consumers before finish. On return check both rc and quiesced. */
#include <stdbool.h>
#include <stdint.h>
#ifndef V8C_HOST_TEST
#include <libdragon.h>
#include <cop0.h>
extern int sc64aux_ready(void);
extern uint32_t sc64aux_pi_reset_count(void);
#endif

enum {
    V8C_BOOT=0x03071240u, V8C_PWD0=0x000f0028u, V8C_CART=0x12000200u,
    V8C_CMD=0x1fff0000u, V8C_ARG0=0x1fff0004u, V8C_ARG1=0x1fff0008u,
    V8C_MODE=0x1fff0040u, V8C_LIST=0x1fff0050u,
#if defined(TB_MODEL_KEEP_260)
    V8C_MAX=TB_SD_PIECE_SECTORS,
#elif defined(V8C_WHOLE_NATIVE) && !defined(V8C_ENABLE_PACKED)
    V8C_MAX=205,
#else
    V8C_MAX=128,
#endif
    V8C_FIRST=15668224u, V8C_COUNT=467552u,
    V8C_PACKED_FIRST=16136448u, V8C_PACKED_COUNT=480042u
};
_Static_assert(0x200u+V8C_MAX*512u+4u<=0x20000u,"cart landing and guard must fit");

static inline bool v8c_admitted(uint32_t lba,uint32_t sectors)
{
    if (!sectors || sectors>V8C_MAX) return false;
    if (lba>=V8C_FIRST && lba-V8C_FIRST<=V8C_COUNT-sectors) return true;
#ifdef V8C_ENABLE_PACKED
    if (lba>=V8C_PACKED_FIRST && lba-V8C_PACKED_FIRST<=V8C_PACKED_COUNT-sectors) return true;
#endif
    return false;
}

struct v8_image_c {
    bool active, acquired, cart_irq, pi_irq, quiesced;
#ifdef TB_MODEL_RSP_Q8_PIECES
    bool rsp_only_destination;
#endif
#ifdef TB_MODEL_KEEP_260
    uint32_t landing_cart, resident_sectors, largest_card_read;
    bool resident;
#ifdef TB_MODEL_SD_AHEAD_260
    bool staged;
    uint32_t ahead_posts, ahead_fragments, ahead_rate3, ahead_first_idle;
    uint32_t fail_cart, fail_sectors, fail_pi_done, fail_pwd0;
    uint64_t ahead_wait_ticks, ahead_publish_ticks;
#endif
#endif
    uint32_t failure, epoch, guard[2], cfg_before, cfg_init, cfg_end, flags;
    uint32_t calls, sectors, stages, armed, restored, last_pi, last_mode, last_sd, first_pi;
    uint64_t select_ticks, sd_ticks, cache_ticks, arm_ticks, pi_ticks, join_ticks, restore_ticks;
};

#ifndef V8C_HOST_TEST
static inline uint32_t v8c_clock(void)
{
    uint32_t t;
    __asm__ volatile("mfc0 %0,$9" : "=r"(t) :: "memory");
    return t;
}
static inline uint32_t v8c_tuple(void)
{
    volatile uint32_t *p=(volatile uint32_t *)0xa4600014u;
    return (p[0]&255u)|((p[1]&255u)<<8)|((p[2]&15u)<<16)|((p[3]&3u)<<24);
}
static inline uint32_t v8c_read(uint32_t a)
{
    return *(volatile uint32_t *)(uintptr_t)(a|0xa0000000u);
}
static inline void v8c_write(uint32_t a,uint32_t v)
{
    *(volatile uint32_t *)(uintptr_t)(a|0xa0000000u)=v;
    MEMORY_BARRIER();
}
static inline void v8c_tune(uint32_t v)
{
    volatile uint32_t *p=(volatile uint32_t *)0xa4600014u;
    p[0]=v&255u; p[1]=(v>>8)&255u; p[2]=(v>>16)&15u; p[3]=(v>>24)&3u;
    MEMORY_BARRIER();
}
static inline bool v8c_pi_enabled(void)
{
    return (*(volatile uint32_t *)0xa430000cu&0x10u)!=0;
}
static inline bool v8c_landing(void *ram,uint32_t bytes)
{
    uintptr_t p=(uintptr_t)ram;
    return !(p&15u) && p>=0x80000000u && p<=0x80800000u-bytes;
}
static __attribute__((noreturn)) void v8c_retain(struct v8_image_c *c,uint32_t reason)
{
    c->failure=reason;
    c->quiesced=false;
#ifdef V8C_MAPPED_FILE
    *(volatile uint32_t *)UncachedAddr(&tb_pwd0_retain_reason)=reason;
    MEMORY_BARRIER();
#endif
    /* Unknown custody: no reset, subsequent PIO, DMA, retry or USB terminal. */
    for (;;) __asm__ volatile("nop" ::: "memory");
}
#endif

static inline int v8c_fail(struct v8_image_c *c,uint32_t reason)
{
    if (!c->failure) c->failure=reason;
    return -1;
}
static inline void v8c_idle(struct v8_image_c *c)
{
    uint32_t t=v8c_clock();
    do {
        c->last_pi=*PI_STATUS;
        if (c->last_pi&4u) v8c_retain(c,100);
        if (!(c->last_pi&3u)) return;
    } while (v8c_clock()-t<TICKS_FROM_MS(250));
    v8c_retain(c,101);
}
#ifdef TB_MODEL_KEEP_260
/* Start with IRQ clear and the previous DMA joined. Require this transfer's
 * completion latch as well as idle; the first BUSY observation is diagnostic. */
static inline bool v8c_ahead_pi_join(struct v8_image_c *c)
{
    const uint32_t start=v8c_clock();
#if defined(TB_Q8_REQUIRED_TIMING) && defined(V8C_MAPPED_FILE)
    const bool charge_wait = required_timing.required && ((*PI_STATUS & 11u) != 8u);
#endif
#ifdef TB_MODEL_SD_LEAN_260
    c->last_pi=c->first_pi;
    while ((c->last_pi&11u)!=8u) {
        if (v8c_clock()-start>=TICKS_FROM_MS(250)) {
            if (c->last_pi&3u) v8c_retain(c,101);
            return false;
        }
        c->last_pi=*PI_STATUS;
        if (c->last_pi&4u) v8c_retain(c,113);
    }
#if defined(TB_Q8_REQUIRED_TIMING) && defined(V8C_MAPPED_FILE)
    if (charge_wait) required_timing.pi_ticks += v8c_clock() - start;
#endif
    return true;
#else
    do {
        c->last_pi=*PI_STATUS;
        if (c->last_pi&4u) v8c_retain(c,113);
        if ((c->last_pi&11u)==8u) return true;
    } while (v8c_clock()-start<TICKS_FROM_MS(250));
    if (c->last_pi&3u) v8c_retain(c,101);
    return false;
#endif
}
#endif
static inline uint32_t v8c_peek(struct v8_image_c *c,uint32_t a)
{
    v8c_idle(c);
    if (v8c_tuple()!=V8C_BOOT) v8c_retain(c,102);
    uint32_t v=v8c_read(a);
    v8c_idle(c);
    return v;
}
static inline void v8c_poke(struct v8_image_c *c,uint32_t a,uint32_t v)
{
    v8c_idle(c);
    if (v8c_tuple()!=V8C_BOOT) v8c_retain(c,103);
    v8c_write(a,v);
    v8c_idle(c);
}
static inline uint32_t v8c_cmd_idle(struct v8_image_c *c)
{
    uint32_t t=v8c_clock();
    do {
        c->last_sd=v8c_peek(c,V8C_CMD);
        if (!(c->last_sd&0x80000000u)) return c->last_sd;
    } while (v8c_clock()-t<TICKS_FROM_MS(6500));
    v8c_retain(c,104);
}
static inline bool v8c_command(struct v8_image_c *c,unsigned cmd,uint32_t a,uint32_t b)
{
    v8c_cmd_idle(c);
    v8c_poke(c,V8C_ARG0,a);
    v8c_poke(c,V8C_ARG1,b);
    v8c_poke(c,V8C_CMD,cmd);
    return !(v8c_cmd_idle(c)&0x40000000u);
}
static inline bool v8c_mapping(struct v8_image_c *c,uint32_t *cfg)
{
    if (!v8c_command(c,'c',0,0) || v8c_peek(c,V8C_ARG1) ||
        !v8c_command(c,'c',3,0) || (v8c_peek(c,V8C_ARG1)&1u) ||
        !v8c_command(c,'c',4,0) || v8c_peek(c,V8C_ARG1) ||
        !v8c_command(c,'c',1,0)) return false;
    *cfg=v8c_peek(c,V8C_ARG1);
    return true;
}
static inline int v8_image_c_begin(struct v8_image_c *c)
{
    if (!c || c->active || c->failure || c->quiesced) return -1;
    if (!sc64aux_ready()) return v8c_fail(c,1);
    v8c_idle(c);
    if (v8c_tuple()!=V8C_BOOT) v8c_retain(c,105);
    c->cart_irq=(C0_STATUS()&C0_INTERRUPT_CART)!=0;
    c->pi_irq=v8c_pi_enabled();
    set_CART_interrupt(0);
    set_PI_interrupt(0);
    if ((C0_STATUS()&C0_INTERRUPT_CART) || v8c_pi_enabled()) v8c_retain(c,106);
    c->active=true;
    c->epoch=sc64aux_pi_reset_count();
    if ((v8c_peek(c,V8C_MODE)>>16)!=0x5b00 || (v8c_peek(c,V8C_LIST)&0x80008000u))
        v8c_retain(c,107);
    if (!v8c_mapping(c,&c->cfg_before)) return v8c_fail(c,2);
    c->guard[0]=v8c_peek(c,V8C_CART-4);
    c->guard[1]=v8c_peek(c,V8C_CART+V8C_MAX*512);
    /* Even an INIT failure can leave the SD lock taken. */
    c->acquired=true;
    if (!v8c_command(c,'i',0,1) || !v8c_command(c,'i',0,2)) return v8c_fail(c,3);
    c->flags=v8c_peek(c,V8C_ARG1);
    if ((c->flags&7)!=7 || !v8c_mapping(c,&c->cfg_init)) return v8c_fail(c,4);
    return 0;
}
#ifdef V8C_MAPPED_FILE
/* The caller validates a read-only contiguous file and bounds each sector read. */
#ifdef TB_MODEL_SD_LIST
static bool tb_list_active;
static void tb_list_post(struct v8_image_c *c,uint32_t lba,uint32_t sectors, uint32_t cart);
static void tb_list_wait(struct v8_image_c *c);
#endif
static __attribute__((noinline, noclone))
int V8C_MAPPED_FILE(void *ctx,uint32_t lba,uint32_t sectors,void *ram)
#else
static inline int v8_image_c_read_sectors(void *ctx,uint32_t lba,uint32_t sectors,void *ram)
#endif
{
    struct v8_image_c *c=ctx;
    if (!c || !c->active || !c->acquired || c->failure) return -1;
#ifdef V8C_MAPPED_FILE
    if (!sectors || sectors>V8C_MAX ||
        !v8c_landing(ram,sectors*512u)) return v8c_fail(c,5);
#else
    if (!v8c_admitted(lba,sectors) ||
        !v8c_landing(ram,sectors*512u)) return v8c_fail(c,5);
#endif
    uint32_t t=v8c_clock(), bytes=sectors*512u, cart=V8C_CART;
    bool resident=false;
#ifdef TB_MODEL_KEEP_260
    cart=c->landing_cart;
    resident=c->resident;
#endif
    bool staged=false;
#ifdef TB_MODEL_SD_AHEAD_260
    staged=c->staged;
#endif
    uint32_t selected=t;
    if (!resident && !staged) {
#if defined(V8C_MAPPED_FILE) && defined(TB_MODEL_SD_LIST)
        if (tb_list_active) tb_list_post(c,lba,sectors,cart);
        else
#endif
        if (!v8c_command(c,'I',lba,0)) return v8c_fail(c,6);
        selected=v8c_clock();
#if defined(V8C_MAPPED_FILE) && defined(TB_MODEL_SD_LIST)
        if (tb_list_active) tb_list_wait(c);
        else
#endif
        if (!v8c_command(c,'s',cart,sectors)) return v8c_fail(c,7);
    }
    uint32_t ready=v8c_clock();
    if (!resident && !staged) ++c->stages;
#ifdef TB_MODEL_RSP_Q8_PIECES
    if (!c->rsp_only_destination)
#endif
        data_cache_hit_writeback_invalidate(ram,bytes);
    uint32_t clean=v8c_clock();
#if defined(V8C_MAPPED_FILE) && defined(TB_MODEL_SD_LIST)
    if (!tb_list_active)
#endif
    v8c_poke(c,V8C_MODE,0x53430006u);
#ifdef TB_MODEL_SD_LEAN_260
    if (!tb_list_active)
#endif
    c->last_mode=v8c_peek(c,V8C_MODE);
    bool ok=(c->last_mode>>16)==0x5b06;
#ifdef TB_MODEL_SD_LEAN_260
    /* The LIST owns the kept mode from arm to drain. The first/later IO
     * contexts need not carry the arm's register snapshot across tokens. */
    if (tb_list_active) ok=true;
#endif
    if (ok) {
#ifdef V8C_MAPPED_FILE
        __asm__ volatile(".globl t64_pwd0_arm_verified\n"
                         "t64_pwd0_arm_verified:" ::: "memory");
#endif
        ++c->armed;
#if defined(TB_Q8_REQUIRED_TIMING) && defined(V8C_MAPPED_FILE)
        const uint32_t tune_start = v8c_clock();
#endif
        v8c_tune(V8C_PWD0);
#if defined(TB_Q8_REQUIRED_TIMING) && defined(V8C_MAPPED_FILE)
        const uint32_t verify_start = v8c_clock();
#endif
        ok=v8c_tuple()==V8C_PWD0;
#if defined(TB_Q8_REQUIRED_TIMING) && defined(V8C_MAPPED_FILE)
        required_timing.tune_ticks += verify_start - tune_start;
        required_timing.verify_ticks += v8c_clock() - verify_start;
        ++required_timing.arms;
#endif
    }
    v8c_idle(c);
    uint32_t issued=v8c_clock(), idle=issued, joined=issued;
#ifdef TB_MODEL_SD_AHEAD_260
    uint32_t completion=0, pwd0=0;
#endif
    if (ok) {
#ifdef TB_MODEL_KEEP_260
        if (*PI_STATUS&8u) {
            *PI_STATUS=2;
            MEMORY_BARRIER();
            if (*PI_STATUS&8u) v8c_retain(c,113);
        }
#endif
        dma_read_raw_async(ram,cart,bytes);
#ifdef TB_MODEL_Q8_TEST_PI_IDLE
        v8c_idle(c);
#endif
        c->first_pi=*PI_STATUS;
        if (c->first_pi&4u) v8c_retain(c,113);
#ifdef TB_Q8_PIPELINE
        tb_sd_run_pi_work();
#endif
#ifdef TB_MODEL_KEEP_260
        ok=v8c_ahead_pi_join(c);
#ifdef TB_MODEL_SD_AHEAD_260
        if (staged) c->ahead_first_idle+=(c->first_pi&1u)==0;
        completion=c->last_pi;
#endif
#else
        v8c_idle(c);
        ok=(c->first_pi&1u)!=0;
#endif
        idle=v8c_clock();
        *PI_STATUS=2;
        MEMORY_BARRIER();
        v8c_idle(c);
        joined=v8c_clock();
        uint32_t tuple=v8c_tuple();
        ok=ok && tuple==V8C_PWD0;
#ifdef TB_MODEL_SD_AHEAD_260
        pwd0=tuple;
#endif
    }
    v8c_tune(V8C_BOOT);
    if (v8c_tuple()!=V8C_BOOT) v8c_retain(c,108);
#ifdef TB_MODEL_SD_LEAN_260
    if (!tb_list_active)
#endif
    c->last_mode=v8c_peek(c,V8C_MODE);
#if defined(V8C_MAPPED_FILE) && defined(TB_MODEL_SD_LIST)
    if (!tb_list_active) {
#endif
    v8c_poke(c,V8C_MODE,0x53430000u);
    if ((v8c_peek(c,V8C_MODE)>>16)!=0x5b00) v8c_retain(c,109);
#if defined(V8C_MAPPED_FILE) && defined(TB_MODEL_SD_LIST)
    }
#endif
    ++c->restored;
    c->restore_ticks+=v8c_clock()-joined;
    c->select_ticks+=selected-t;
    c->sd_ticks+=ready-selected;
    c->cache_ticks+=clean-ready;
    c->arm_ticks+=issued-clean;
    c->pi_ticks+=idle-issued;
    c->join_ticks+=joined-idle;
    bool mode_ok=(c->last_mode>>16)==0x5b06;
#ifdef TB_MODEL_SD_LEAN_260
    if (tb_list_active) mode_ok=true;
#endif
    if (!ok || !mode_ok || sc64aux_pi_reset_count()!=c->epoch) {
#ifdef TB_MODEL_SD_AHEAD_260
        c->fail_cart=cart;
        c->fail_sectors=sectors;
        c->fail_pi_done=completion;
        c->fail_pwd0=pwd0;
#endif
        return v8c_fail(c,8);
    }
#ifdef TB_MODEL_SD_AHEAD_260
    if (staged) {
        ++c->ahead_fragments;
        return 0;
    }
#endif
#ifdef TB_MODEL_KEEP_260
    if (resident) {
        c->resident_sectors+=sectors;
        return 0;
    }
    if (sectors>c->largest_card_read)
        c->largest_card_read=sectors;
#endif
    ++c->calls;
    c->sectors+=sectors;
    return 0;
}
static inline int v8_image_c_finish(struct v8_image_c *c)
{
    if (!c || !c->active) return -1;
    v8c_idle(c);
    if (v8c_tuple()!=V8C_BOOT || (v8c_peek(c,V8C_MODE)>>16)!=0x5b00 ||
        (v8c_peek(c,V8C_LIST)&0x80008000u)) v8c_retain(c,110);
    if (c->acquired) {
        if (!v8c_command(c,'i',0,0)) v8c_retain(c,111);
        c->acquired=false;
        if (!v8c_mapping(c,&c->cfg_end) || c->cfg_end!=c->cfg_before ||
            c->guard[0]!=v8c_peek(c,V8C_CART-4) ||
            c->guard[1]!=v8c_peek(c,V8C_CART+V8C_MAX*512)) v8c_fail(c,9);
    }
    v8c_idle(c);
    set_PI_interrupt(c->pi_irq);
    set_CART_interrupt(c->cart_irq);
    if (v8c_pi_enabled()!=c->pi_irq || !!(C0_STATUS()&C0_INTERRUPT_CART)!=c->cart_irq)
        v8c_retain(c,112);
    if (sc64aux_pi_reset_count()!=c->epoch || v8c_tuple()!=V8C_BOOT ||
        c->calls!=c->armed || c->calls!=c->restored || c->calls!=c->stages) v8c_fail(c,10);
    c->active=false;
    c->quiesced=true;
    return c->failure ? -1 : 0;
}
#endif
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
