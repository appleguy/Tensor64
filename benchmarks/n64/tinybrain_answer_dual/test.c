#include <assert.h>
#include <stdint.h>
#include <stdio.h>
/* MAP */

static bool mock_fast(bool available, bool direct, uintptr_t dst,
                      uint32_t lba, uint32_t count)
{
    return use_fast(available, direct, 0x80010000u + (dst & 15), lba, count);
}
#define use_fast mock_fast

enum { FAST_OK, FAST_PREFLIGHT, FAST_SD, FAST_PI };
enum fault { OK, BAD_SET, BAD_JOIN, TIMEOUT, BAD_PI };
struct measure { uint64_t calls, sectors, sd, errors; };
struct stamps { unsigned unused; };
typedef struct { unsigned unused; } fast_stamps;
static struct measure transport[2], totals;
static bool fast_available, dual_available, fast_restored, cleanup_blocked, restored;
static bool profile_supported, profile_arming, sd_live, pi_live, cached;
static unsigned selected_lba, sd_page, fast_error, sd_starts, concurrency, pi_count, native;
static enum fault fault;
static unsigned fault_at, now, done;
static unsigned pi_progress = 4;  /* Synthetic clock units of SD during PI gaps. */
static struct { unsigned lba, count; bool valid; } cart[2];

struct tensor {
    uint32_t offset;
    unsigned bytes, block, scale;
};
static struct tensor tensors[6];
static unsigned ntensors;
static struct tb_disk disk;
static bool ready;
static _Alignas(64) uint8_t guarded[1536];

static uint64_t tick(void) { return ++now; }
static uint8_t payload(uint32_t offset)
{
    for (unsigned i = 0; i < ntensors; ++i) {
        const struct tensor t = tensors[i];
        if (offset < t.offset || offset - t.offset >= t.bytes)
            continue;
        unsigned x = offset - t.offset;
        unsigned lane = x % t.block;
        if (t.block == 4)
            return lane == 3 ? 0x3f : lane == 2 ? 0x80 : 0;
        if (lane == t.scale || (t.block == 144 && lane == 2))
            return 0;
        if (lane == t.scale + 1 || (t.block == 144 && lane == 3))
            return 0x24 | ((x / t.block & 1) << 7);
        return (uint8_t)((x * 73u + (offset >> 9) * 61u) ^ (x >> 7));
    }
    return 0xa5;
}

static bool fast_off(uint32_t *status)
{
    assert(!pi_live);
    *status = 0;
    return true;
}

static bool sc_idle(uint32_t *status)
{
    assert(!pi_live);
    *status = 0;
    if (sd_live) {
        if (fault == TIMEOUT && sd_starts == fault_at)
            return false;
        if (now < done) now = done;
        cart[sd_page].valid = fault != BAD_JOIN || sd_starts != fault_at;
        sd_live = false;
        if (!cart[sd_page].valid)
            *status = 0x40000000;
    }
    return true;
}

static bool sc_command(unsigned cmd, uint32_t lba, uint32_t zero)
{
    assert(cmd == 'I' && !zero && !sd_live && !pi_live && !cached);
    selected_lba = lba;
    return fault != BAD_SET || sd_starts + 1 != fault_at;
}

static void sc_issue(unsigned cmd, uint32_t target, uint32_t count)
{
    assert(cmd == 's' && !sd_live && !pi_live && !cached);
    assert(target == CART || target == CART + STAGE_SPAN);
    sd_page = (target - CART) / STAGE_SPAN;
    assert(!cart[sd_page].valid);
    cart[sd_page].lba = selected_lba;
    cart[sd_page].count = count;
    sd_live = true;
    done = now + 40;
    ++sd_starts;
}

static bool sc_join(uint32_t *status) { return sc_idle(status) && !*status; }

static void data_cache_hit_writeback_invalidate(void *dst, unsigned bytes)
{
    assert(!pi_live && !cached && dst && bytes);
    cached = true;
}

static void fill(void *dst, uint32_t lba, uint32_t count)
{
    for (unsigned i = 0; i < count * 512; ++i)
        ((uint8_t *)dst)[i] = payload((lba - 17) * 512 + i);
}

static bool fast_transfer(void *dst, unsigned bytes, fast_stamps *stamps,
                          struct stamps *clocks, uint32_t addr)
{
    (void)stamps;
    (void)clocks;
    assert(cached && !pi_live && (addr == CART || addr == CART+STAGE_SPAN));
    unsigned page = (addr-CART)/STAGE_SPAN;
    assert(cart[page].valid && bytes == cart[page].count * 512);
    if (sd_live) {
        assert(page != sd_page && !cart[sd_page].valid);
        ++concurrency;
        done += 10 - pi_progress;
    }
    pi_live = true;
    ++pi_count;
    now += 10;
    bool ok = fault != BAD_PI || pi_count != fault_at;
    if (ok) fill(dst, cart[page].lba, cart[page].count);
    cart[page].valid = false;
    cached = pi_live = false;
    return ok;
}

static int __real_cart_card_rd_dram(void *dst, uint32_t lba, uint32_t count)
{
    assert(!pi_live && !sd_live && !cached);
    ++native;
    fill(dst, lba, count);
    return 0;
}

static void account(uint32_t count, uint64_t elapsed, int rc)
{
    ++totals.calls;
    totals.sd += elapsed;
    totals.errors += rc != 0;
    totals.sectors += rc ? 0 : count;
}

/* TRANSPORT */

static int synthetic_sectors(uint32_t lba, void *dst, uint32_t sectors)
{
    bool direct = dst != disk.bounce && dst != disk.partial;
    return measured_read(dst, lba, sectors, direct);
}

static int tb_sd_read_at(uint32_t offset, void *dst, size_t size)
{
    return tb_disk_read(&disk, offset, dst, size);
}
/* READER */

static void reset(bool enabled)
{
    fast_available = ready = restored = fast_restored = true;
    dual_available = enabled;
    memset(&disk, 0, sizeof disk);
    disk.base = 17;
    disk.bytes = TB_GGUF_BYTES;
    disk.read = synthetic_sectors;
    reader = tb_sd_read_at;
    memset(cart, 0, sizeof cart);
    memset(transport, 0, sizeof transport);
    totals = (struct measure){0};
    plan.valid = pending.valid = drain_pending = false;
    error = NULL;
    fast_error = sd_starts = concurrency = pi_count = native = now = done = 0;
    dual_issued = dual_joined = dual_paired = dual_abandoned = dual_issue_ticks = 0;
    cleanup_blocked = sd_live = pi_live = cached = false;
    fault = OK;
}

static float logits[2][TB_VOCAB], input[D], output[D];
static unsigned arm;
static void capture(int row, float score) {
    assert(isfinite(score));
    logits[arm][row] = score;
}

static void record(uint32_t start, unsigned bytes, unsigned block, unsigned scale)
{
    assert(ntensors < sizeof tensors / sizeof tensors[0]);
    tensors[ntensors++] = (struct tensor){start, bytes, block, scale};
}

static void shapes(void)
{
    unsigned calls, sectors;
    int first;
    const struct matvec head = {input, NULL, NULL};
    for (unsigned i = 0; i < D; ++i)
        input[i] = ((int)i % 41 - 20) * (1.0f / 32);
    ntensors = 0;
    record(547, TB_VOCAB * 630, 210, 208);
    for (arm = 0; arm < 2; ++arm) {
        reset(arm);
        int result = project_as(547, D, TB_VOCAB, &head, 1, Q6_K);
        assert(result >= 0 && !pending.valid && !plan.valid && !sd_live);
        if (!arm) {
            calls = totals.calls;
            sectors = totals.sectors;
            first = result;
        } else {
            assert(first == result && !memcmp(logits[0], logits[1], sizeof logits[0]));
            assert(totals.calls == calls && totals.sectors == sectors);
            assert(concurrency == 249 && dual_issued == 249 && dual_joined == 249);
            printf("head calls=%u sectors=%u concurrent=%u\n", calls, sectors, concurrency);
        }
    }

    struct matvec jobs = {input, output, NULL};
    ntensors = 0;
    const uint32_t end = TB_GGUF_BYTES;
    record(end - 250 * 432, 250 * 432, 144, 0);
    reset(true);
    assert(!project_as(end - 250 * 432, D, 250, &jobs, 1, Q4_K));
    assert(!dual_issued && !pending.valid && native == 1);
}

static void chains(void)
{
    struct layer *l = &layers[1];  /* Q4_K down. */
    *l = (struct layer){.q=0x21033, .k=0x90049, .v=0xc0027, .o=0x10000d,
        .attn_norm=0x200000, .gate=0x21000b, .up=0x270029, .down=0x2d0031};
    ntensors = 0;
    record(l->q,D*432,144,0);
    record(l->k,KV*432,144,0);
    record(l->v,KV*816,34,0);
    record(l->o,D*432,144,0);
    record(l->attn_norm,D*4,4,0);

    float control[D];
    unsigned control_calls=0, control_sectors=0;
    tb_v8_value_lut(value_lut);
    value_stripe32=1;
    for (int enabled = 0; enabled <= 1; ++enabled) {
        reset(enabled);
        position=0;
        memcpy(tile[0].residual,input,sizeof input);
        assert(!attention_rows(1,1,0));
        assert(!pending.valid && !plan.valid && !sd_live);
        if (!enabled) {
            memcpy(control,tile[0].residual,sizeof control);
            control_calls=totals.calls;
            control_sectors=totals.sectors;
        } else {
            assert(!memcmp(control,tile[0].residual,sizeof control));
            assert(totals.calls==control_calls && totals.sectors==control_sectors);
            /* Q→K→V→O and no successor following O. */
            assert(concurrency == totals.calls-2);
            printf("attention calls=%llu sectors=%llu concurrent=%u\n",
                   (unsigned long long)totals.calls,(unsigned long long)totals.sectors,concurrency);
        }
    }

    for (int q6 = 0; q6 <= 1; ++q6) {
        ntensors = 0;
        layers[q6 ? 0 : 1] = *l;
        record(l->gate,HIDDEN*432,144,0);
        record(l->up,HIDDEN*432,144,0);
        record(l->down,D*(q6 ? 420 : 288),q6 ? 210 : 144,q6 ? 208 : 0);
        for (int enabled = 0; enabled <= 1; ++enabled) {
            reset(enabled);
            memcpy(tile[0].x,input,sizeof input);
            tile[0].ffn.ids[0]=0;
            tb_v8_prepare(input,D,&gate_input[0]);
            assert(!expert(&layers[q6 ? 0 : 1],0,1));
            assert(!pending.valid && !plan.valid && !sd_live);
            if (!enabled) {
                memcpy(control,tile[0].ffn.result[0],sizeof control);
                control_calls=totals.calls;
                control_sectors=totals.sectors;
            } else {
                assert(!memcmp(control,tile[0].ffn.result[0],sizeof control));
                assert(totals.calls==control_calls && totals.sectors==control_sectors);
                assert(concurrency == totals.calls-1);
                printf("expert down=%d calls=%llu sectors=%llu concurrent=%u\n",
                       q6 ? Q6_K : Q4_K,(unsigned long long)totals.calls,
                       (unsigned long long)totals.sectors,concurrency);
            }
        }
    }
}

static void short_pair(bool enabled)
{
    reset(enabled);
    ntensors=0;
    memset(guarded,0xc1,sizeof guarded);
    void *dst=guarded+256;
    struct ahead_request a={dst,30,2}, b={dst,97,2};
    assert(!tb_dual_offer(a,b));
    assert(!measured_read(dst,30,2,true));
    assert(concurrency == (unsigned)enabled);
    for (unsigned i=0;i<256;i++)
        assert(guarded[i]==0xc1 && guarded[1280+i]==0xc1);
    now+=2;
    assert(!measured_read(dst,97,2,true));
    assert(totals.calls==2 && totals.sectors==4 && pi_count==2 && sd_starts==2);
    assert(now==totals.sd+4); /* one tick per read endpoint, and the CPU gap */
}

static void faults(void)
{
    void *dst=guarded+256;
    struct ahead_request a={dst,30,2}, b={dst,97,2};
    reset(true);
    fault=BAD_JOIN; fault_at=1;
    assert(!tb_dual_offer(a,b) && measured_read(dst,30,2,true));
    assert(sd_starts==1 && !pi_count && !native && !pending.valid);
    transport_cleanup_begin();
    for (enum fault f=BAD_SET;f<=BAD_PI;++f) {
        reset(true);
        fault=f; fault_at=f==BAD_PI ? 1 : 2;
        memset(guarded,0xc1,sizeof guarded);
        assert(!tb_dual_offer(a,b));
        if (f==BAD_SET || f==BAD_PI) {
            assert(measured_read(dst,30,2,true));
            assert(pi_count==(unsigned)(f==BAD_PI));
        } else {
            assert(!measured_read(dst,30,2,true));
            assert(measured_read(dst,97,2,true));
            assert(pi_count==1);
        }
        assert(!pending.valid && !plan.valid);
        assert(!native && sd_starts==(f==BAD_SET ? 1 : 2));
        assert(measured_read(dst,97,2,true) && !native && sd_starts==(f==BAD_SET ? 1 : 2));
        transport_cleanup_begin();
        transport_cleanup_end();
        assert(!pending.valid && !plan.valid && cleanup_blocked==(f==TIMEOUT));
        assert(restored==(f!=TIMEOUT));
    }
    reset(true);
    assert(!tb_dual_offer(a,b) && !measured_read(dst,30,2,true));
    assert(measured_read(dst,98,2,true) && pi_count==1 && sd_starts==2);
    transport_cleanup_begin();
    assert(!pending.valid && !plan.valid && !sd_live && dual_abandoned==1);
}

int main(void)
{
    shapes();
    chains();
    short_pair(false);
    const unsigned serial=now;
    short_pair(true);
    assert(now < serial);
    printf("short predecessor synthetic_clock serial=%u dual=%u cpu=2\n",serial,now);
    faults();
    puts("TBAD_HOST_OK");
}
