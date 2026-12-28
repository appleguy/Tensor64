#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
/* AHEAD */
/* SECTORS */

static unsigned mock_fast(bool available, bool direct, uintptr_t dst,
                          uint32_t lba, uint32_t count)
{
    return use_fast(available, direct, 0x80010000u + (dst & 15), lba, count);
}
#define use_fast mock_fast

enum { FAST_OK, FAST_PREFLIGHT, FAST_SD, FAST_PI };
enum fault { NONE, SET_FAIL, SD_FAIL, PI_FAIL, TIMEOUT };
struct measure { uint64_t calls, sectors, sd, errors; };
struct stamps { unsigned unused; };
typedef struct { unsigned unused; } fast_stamps;
static struct measure phase, transport[2];
static bool fast_available, fast_restored, cleanup_blocked, restored;
static bool profile_supported, profile_arming, busy, cached, active_successor;
static enum fault fault;
static unsigned fast_error, native_calls, issued, cached_calls, pi_calls, joins;
static uint64_t clock_ticks;
static uint32_t cart_lba, cart_count, matrix_start;
static int weight_block, scale_index;
static unsigned permits;
static bool keep_boundary;
static uint8_t retained_bytes[512];
static _Alignas(64) uint8_t test_dst[1536];

static uint64_t tick(void) { return ++clock_ticks; }
static bool fast_off(uint32_t *sr)
{
    *sr = 0;
    assert(!busy);
    return true;
}

static bool sc_idle(uint32_t *sr)
{
    *sr = 0;
    if (busy && fault == TIMEOUT)
        return false;
    busy = false;
    return true;
}

static bool sc_command(unsigned cmd, uint32_t lba, uint32_t zero)
{
    assert(cmd == 'I' && !zero && !busy && !cached);
    cart_lba = lba;
    return fault != SET_FAIL;
}

static void sc_issue(unsigned cmd, uint32_t target, uint32_t count)
{
    assert(cmd == 's' && target == CART && !busy && !cached);
    cart_count = count;
    busy = true;
    ++issued;
}

static bool sc_join(uint32_t *sr)
{
    assert(busy && !cached);
    ++joins;
    return sc_idle(sr) && fault != SD_FAIL;
}

static unsigned char fixture_byte(uint32_t offset)
{
    if (offset < matrix_start)
        return 0x91;
    uint32_t index = offset - matrix_start;
    const int lane = index % weight_block;
    if (lane == scale_index || (weight_block == 144 && lane == 2))
        return 0;
    if (lane == scale_index + 1 || (weight_block == 144 && lane == 3))
        return 0x24 | ((index / weight_block & 1) << 7);
    return (uint8_t)((index * 73u + (index >> 11) * 61u) ^ (index >> 7));
}

static void data_cache_hit_writeback_invalidate(void *dst, unsigned bytes)
{
    assert(dst && !busy && !cached && bytes == cart_count * 512);
    if (active_successor && keep_boundary)
        assert(!memcmp((uint8_t *)dst - 512, retained_bytes, 512));
    ++cached_calls;
    cached = true;
}

static bool fast_transfer(void *dst, unsigned bytes, fast_stamps *fast, struct stamps *clocks)
{
    (void)fast;
    (void)clocks;
    assert(!busy && cached && bytes == cart_count * 512);
    ++pi_calls;
    cached = false;
    if (fault == PI_FAIL)
        return false;
    for (unsigned i = 0; i < bytes; ++i)
        ((uint8_t *)dst)[i] = fixture_byte((cart_lba - 17) * 512 + i);
    return true;
}

static int __real_cart_card_rd_dram(void *dst, uint32_t lba, uint32_t count)
{
    assert(!busy && !cached);
    ++native_calls;
    for (unsigned i = 0; i < count * 512; ++i)
        ((uint8_t *)dst)[i] = fixture_byte((lba - 17) * 512 + i);
    return 0;
}

static void account(uint32_t count, uint64_t elapsed, int rc)
{
    ++phase.calls;
    phase.sd += elapsed;
    phase.errors += rc != 0;
    phase.sectors += rc ? 0 : count;
}

/* TRANSPORT */

static struct tb_disk disk;
static bool ready, enable_ahead;
static int synthetic_sectors(uint32_t lba, void *dst, uint32_t sectors)
{
    clock_ticks += 10000;  /* An elapsed CPU gap, excluded from callback Count. */
    return measured_read(dst, lba, sectors, dst != disk.bounce && dst != disk.partial);
}

static int tb_sd_read_at(uint32_t offset, void *dst, size_t size)
{
    return tb_disk_read(&disk, offset, dst, size);
}

/* READER */

static void reset(void)
{
    memset(&disk, 0, sizeof disk);
    disk.base = 17;
    disk.bytes = TB_GGUF_BYTES;
    disk.read = synthetic_sectors;
    ready = true;
    reader = tb_sd_read_at;
    phase = (struct measure){0};
    memset(transport, 0, sizeof transport);
    ahead = (struct ahead_slot){0};
    ahead_needs_drain = false;
    ahead_issued = ahead_joined = ahead_issue_ticks = ahead_finish_ticks = ahead_abandoned = 0;
    fast_available = fast_restored = restored = true;
    cleanup_blocked = busy = cached = active_successor = false;
    fast_error = issued = cached_calls = pi_calls = joins = native_calls = 0;
    fault = NONE;
    error = NULL;
    clock_ticks = 0;
    permits = 0;
}

/* Called by the host wrapper around the actual hook. */
static void snapshot(uint32_t offset, void *dst)
{
    const unsigned retained = (uintptr_t)dst - (uintptr_t)buffer;
    assert(retained == 0 || retained == 512);
    keep_boundary = retained != 0;
    if (keep_boundary) {
        for (unsigned i = 0; i < sizeof retained_bytes; ++i)
            retained_bytes[i] = fixture_byte(offset - 512 + i);
    }
    ++permits;
    active_successor = true;
}

static int other_reader(uint32_t offset, void *dst, size_t bytes)
{
    return tb_sd_read_at(offset, dst, bytes);
}

static float input[D], input2[D], outputs[2][768], control[2][768];
static float logits[2][TB_VOCAB];
static unsigned logit_arm;
static void capture(int row, float result)
{
    assert(isfinite(result));
    logits[logit_arm][row] = result;
}

static void projection(int type, int cols, int rows, uint32_t offset, int retained,
                       bool head, bool near_end)
{
    tb_v8_input quant[2];
    for (unsigned i = 0; i < D; ++i) {
        input[i] = ((int)(i % 109) - 53) * (1.0f / 64);
        input2[i] = ((int)(i % 47) - 29) * (1.0f / 32);
    }
    tb_v8_prepare(input, cols, &quant[0]);
    tb_v8_prepare(input2, cols, &quant[1]);
    matrix_start = offset;
    weight_block = type == Q4_K ? 144 : type == Q6_K ? 210 : 34;
    scale_index = type == Q6_K ? 208 : 0;
    struct matvec jobs[] = {
        {input, head ? NULL : outputs[0], type == Q4_K ? &quant[0] : NULL},
        {input2, outputs[1], type == Q4_K ? &quant[1] : NULL},
    };
    unsigned calls, sectors;
    int first;
    for (unsigned mode = 0; mode < 2; ++mode) {
        reset();
        logit_arm = mode;
        enable_ahead = mode;
        first = mode ? first : -1;
        int result = project_as(offset, cols, rows, jobs, head ? 1 : 2, type);
        assert(result >= 0 && !busy && !ahead.pending && !cached && !phase.errors);
        if (!mode) {
            calls = phase.calls;
            sectors = phase.sectors;
            first = result;
            memcpy(control, outputs, sizeof control);
        } else {
            assert(phase.calls == calls && phase.sectors == sectors && result == first);
            assert(phase.sd < 2000 && phase.sd == transport[0].sd + transport[1].sd);
            if (head)
                assert(!memcmp(logits[0], logits[1], sizeof logits[0]));
            else
                assert(!memcmp(control, outputs, sizeof control));
            assert(ahead_joined == ahead_issued && permits == ahead_issued);
            if (retained >= 0)
                assert(permits == (unsigned)retained);
            if (near_end)
                assert(native_calls == 1);
            printf("shape=%d cols=%d rows=%d calls=%u sectors=%u carried=%u\n",
                   type, cols, rows, calls, sectors, permits);
        }
    }
}

static void faults(void)
{
    struct ahead_request req;
    assert(!ahead_map(17, 4096, 1, test_dst, 1024, &req));
    assert(!ahead_map(17, 4096, 512, test_dst + 1, 1024, &req));
    assert(!ahead_map(17, 4096, 512, test_dst, 513, &req));
    assert(!ahead_map(17, 4096, 512, test_dst, 512, &req));
    assert(!ahead_map(17, 4096, 0, test_dst, 257 * 512, &req));
    assert(!ahead_map(17, 4096, 3584, test_dst, 1024, &req));
    assert(!ahead_map(UINT32_MAX, 4096, 0, test_dst, 1024, &req));
    assert(ahead_map(17, 4096, 512, test_dst, 1024, &req));
    for (enum fault f = SET_FAIL; f <= TIMEOUT; ++f) {
        reset();
        fault = f;
        memset(test_dst, 0xa5, sizeof test_dst);
        assert(!tb_answer_offer(req) && ahead.pending);
        assert((ahead.owner.dst == NULL) == (f == SET_FAIL));
        clock_ticks += 12345;
        assert(measured_read(req.dst, req.lba, req.count, true));
        assert(phase.calls == 1 && phase.errors == 1 && !phase.sectors && phase.sd < 30);
        assert(!ahead.pending && !ahead.owner.dst && ahead_needs_drain);
        assert(native_calls == 0 && pi_calls == (unsigned)(f == PI_FAIL));
        assert(cached_calls == pi_calls && ahead_joined == 0);
        for (unsigned i = 0; i < sizeof test_dst; ++i)
            assert(test_dst[i] == 0xa5);
        transport_cleanup_begin();
        assert(!ahead.pending && ahead_abandoned == 1 && cleanup_blocked == (f == TIMEOUT));
        transport_cleanup_end();
        assert(restored == (f != TIMEOUT));
    }
    for (int mismatch = 0; mismatch < 4; ++mismatch) {
        reset();
        assert(!tb_answer_offer(req) && busy);
        assert(measured_read(mismatch == 0 ? test_dst + 16 : req.dst,
                             req.lba + (mismatch == 1), req.count + (mismatch == 2),
                             mismatch != 3));
        assert(!ahead.pending && !ahead.owner.dst && ahead_needs_drain);
        assert(phase.errors == 1 && !pi_calls && !cached_calls && !native_calls);
        transport_cleanup_begin();
        assert(!ahead.pending && !busy && ahead_abandoned == 1);
    }

    reset();
    assert(!tb_answer_offer(req) && busy);
    assert(tb_answer_offer(req) && issued == 1);
    transport_cleanup_begin();
    assert(!ahead.pending && !busy && !pi_calls && !cached_calls);
    reset();
    busy = true;
    fault = TIMEOUT;
    assert(!tb_answer_offer(req) && issued == 0 && fast_error == FAST_SD && !ahead.owner.dst);
    assert(measured_read(req.dst, req.lba, req.count, true));
    transport_cleanup_begin();
    assert(cleanup_blocked && !ahead.pending && !pi_calls);

    reset();
    busy = true;  /* Old SC completion may retire before the new SET and READ. */
    assert(!tb_answer_offer(req) && issued == 1 && !fast_error);
    assert(!measured_read(req.dst, req.lba, req.count, true) && joins == 1);
    reset();
    assert(!tb_project_ahead(other_reader, 512, test_dst, 1024) && issued == 0);
    ready = false;
    assert(!tb_project_ahead(tb_sd_read_at, 512, test_dst, 1024) && issued == 0);
    ready = true;
    fast_available = false;
    assert(!tb_project_ahead(tb_sd_read_at, 512, test_dst, 1024) && issued == 0);
}

int main(void)
{
    tb_v8_value_lut(value_lut);
    projection(Q4_K, 768, 512, 57, 2, false, false);
    projection(Q4_K, 512, 768, 183, 2, false, false);
    projection(Q6_K, 512, 768, 15, 3, false, false);
    projection(VALUE_STRIPE32, 768, 256, 11, 1, false, false);
    projection(Q6_K, 768, TB_VOCAB, 35, 249, true, false);
    projection(Q4_K, 768, 250, TB_GGUF_BYTES - 250 * 432, 0, false, true);
    faults();
    puts("TBAA_HOST OK ordered_output exact; retained/partial/disabled/faults clean");
}
