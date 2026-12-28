#include <assert.h>
#include <inttypes.h>
#include <stdio.h>

enum { FILE_LBA = 17, Q = 0x20200, R = 0x60800 };
static struct tb_disk disk;
static bool ready = true, mock_sd, mock_pi, sd_error, sd_stuck, pi_stuck;
static bool sd_busy_once, pi_busy_once, idle_safe = true, irq_saved;
static struct {
    void *dst;
    const void *src;
    unsigned bytes;
} dma;
static void set_PI_interrupt(bool enabled) { (void)enabled; }
static uint64_t now;
static uint32_t selected_lba, writing, counts;
static uint8_t cart[2][0x20000];
static bool seen_source[2], seen_dst[2], record, demand;

static uint64_t tick(void) { return ++now; }

static uint8_t pattern(uint32_t offset)
{
    if (offset < 1024) return 0; /* tb_init fails closed after invoking the wrapper. */
    uint32_t pos = offset < R ? offset - Q : offset - R;
    switch (pos % 144) {
    case 0: case 2: return 0;
    case 1: case 3: return (pos / 144) % 2 ? 0x13 : 0x8b;
    default: return (uint8_t)(pos * 73u + (offset >> 8));
    }
}

static void fill(void *dst, uint32_t lba, uint32_t n)
{
    assert(lba >= FILE_LBA);
    for (uint32_t i = 0; i < 512 * n; ++i)
        ((uint8_t *)dst)[i] = pattern(512 * (lba - FILE_LBA) + i);
}

static int __real_cart_card_rd_dram(void *dst, uint32_t lba, uint32_t n)
{
    assert(!mock_sd && !mock_pi);
    fill(dst, lba, n);
    return 0;
}

static bool stock_sd_select(uint32_t lba)
{
    assert(!mock_sd && !mock_pi);
    selected_lba = lba;
    return true;
}

static void stock_sd_start(uint32_t addr, uint32_t n)
{
    assert(!mock_sd && !mock_pi);
    assert(!TB_SERIAL || demand);
    writing = addr, counts = n;
    if (record)
        printf("SD lba=%u sectors=%u cart=%08x\n", selected_lba, n, addr);
    mock_sd = sd_busy_once = true;
}

static bool stock_sd_status(bool wait, uint32_t *status)
{
    assert(!mock_pi);
    if (!mock_sd) { *status = 0; return true; }
    if (sd_stuck || (!wait && sd_busy_once)) {
        sd_busy_once = false;
        return false;
    }
    const unsigned page = (writing - 0x12000000) / 0x20000;
    assert(page < 2 && writing == 0x12000200 + page * 0x20000 && counts <= 254);
    fill(cart[page] + 512, selected_lba, counts);
    mock_sd = false;
    *status = sd_error ? 0x40000000u : 0;
    return true;
}

static bool stock_pi_busy(void)
{
    const bool busy = pi_busy_once;
    pi_busy_once = false;
    return busy;
}

static bool stock_pi_start(void *dst, uint32_t addr, unsigned bytes)
{
    assert(!mock_pi);
    const unsigned page = (addr - 0x12000000) / 0x20000;
    const int id = tb_landing_id(dst, bytes);
    assert(page < 2 && id >= 0 && bytes <= 254 * 512u);
    assert(!mock_sd || writing != addr);
    assert(!TB_SERIAL || (demand && !mock_sd));
    if (record)
        printf("PI page=%u landing=%d offset=%zu bytes=%u\n", page, id,
               (size_t)((uint8_t *)dst - (id ? band_extra.data : buffer)), bytes);
    assert(addr == 0x12000200 + page * 0x20000);
    seen_source[page] = seen_dst[id] = true;
    dma.dst = dst;
    dma.src = cart[page] + 512;
    dma.bytes = bytes;
    mock_pi = pi_busy_once = true;
    return true;
}

static int stock_pi_finish(void)
{
    assert(mock_pi);
    if (pi_stuck) return -1;
    memcpy(dma.dst, dma.src, dma.bytes);
    mock_pi = false;
    return 1;
}

/* LEASE */
/* AUX */
void tb_band_copy(void *dst, const void *src) { memcpy(dst, src, 512); }
int tb_overlap_offer(struct ahead_request a, struct ahead_request b, unsigned edge)
{
    return offer(a, b, (enum edge)edge);
}
static int sectors(uint32_t lba, void *dst, uint32_t n)
{
    demand = true;
    const int rc = stock_read(dst, lba, n, dst != disk.bounce);
    if (TB_SERIAL && !rc) assert(!mock_sd && !mock_pi);
    demand = false;
    return rc;
}
static int tb_sd_read_at(uint32_t offset, void *dst, size_t n)
{
    return tb_disk_read(&disk, offset, dst, n);
}
/* READER */
/* HOOK */

static void run_bands(float a[2][500], float b[2][241])
{
    static float in[2][D];
    struct matvec first[2] = {{in[0], a[0], NULL}, {in[1], a[1], NULL}};
    struct matvec second[2] = {{in[0], b[0], NULL}, {in[1], b[1], NULL}};
    for (int i = 0; i < D; ++i) {
        in[0][i] = (float)(i % 59 - 27) / 64.0f;
        in[1][i] = (float)(i % 7 - 3) / 32.0f;
    }
    assert(!project_as_chain(Q, D, 500, first, 2, Q4_K, (struct projection){R, D, 241, Q4_K, 2}));
    assert(!project_as(R, D, 241, second, 2, Q4_K));
    assert(!pending.state && !sd_live && !pi_live);
}

int main(void)
{
    static float a[2][500], b[2][241], c[2][500], d[2][241];
    disk = (struct tb_disk){.base=FILE_LBA, .bytes=TB_GGUF_BYTES, .read=sectors};
    assert(tb_init(read_model) != 0 && reader == read_model);
    run_bands(a, b);
    enabled = true;
    scratch = 0x02000000;
    memset(cart, 0x5d, sizeof cart);
    assert(tb_overlap_guards(true));
    record = true;
    run_bands(c, d);
    record = false;
    if (TB_SERIAL) assert(!stats.sd_poll && !stats.pi_poll && !stats.work && !stats.tail);
    assert(tb_overlap_guards(false));
    assert(!memcmp(a, c, sizeof a) && !memcmp(b, d, sizeof b));
    assert(stats.offers[EXPERT_EDGE] == 1 && stats.sd[EXPERT_EDGE] == 1 && stats.pi[EXPERT_EDGE] == 1);
    for (unsigned i = 0; i < 2; ++i) {
        assert(seen_source[i] && seen_dst[i]);
        for (unsigned j = 0; j < 512; ++j)
            assert(cart[i][j] == 0x5d && cart[i][0x1fe00+j] == 0x5d);
    }
    printf("TBAO_HOST,ok=1,sd=%" PRIu64 ",pi=%" PRIu64 ",bytes=%" PRIu64
           ",sources=2,destinations=2,expert=1\n", stats.sd_calls, stats.pi_calls, stats.pi_bytes);

    demand = true;
    struct ahead_request x = {buffer, FILE_LBA, 2}, y = {band_extra.data, FILE_LBA+2, 2};
    assert(!offer(x, y, LOCAL));
    assert(stock_read(x.dst, x.lba + 1, x.count, true) < 0 && fault == BAD_PLAN);
    assert(drain());
    fault = NONE;
    assert(!offer(x, y, LOCAL));
    sd_error = true;
    assert(stock_read(x.dst, x.lba, x.count, true) < 0 && fault == SD_FAILED);
    assert(drain());
    fault = NONE;
    sd_error = false;
    sd_stuck = true;
    assert(!offer(x, y, LOCAL));
    assert(stock_read(x.dst, x.lba, x.count, true) < 0 && fault == SD_FAILED);
    assert(!drain() && !tb_overlap_aux_can_handoff());
    sd_stuck = false;
    assert(tb_overlap_aux_can_handoff() && drain());
    fault = NONE;
    pi_stuck = true;
    assert(!offer(x, y, LOCAL));
    assert(stock_read(x.dst, x.lba, x.count, true) < 0 && fault == PI_FAILED);
    assert(!drain());
    pi_stuck = false;
    assert(drain());
    puts("TBAO_HOST,errors=checked,drain=checked,guards=checked");
    return 0;
}
