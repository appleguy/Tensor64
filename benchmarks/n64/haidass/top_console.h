/* The two-step output scan on the console, included by console_model_guest.c:
 * the RSP scores 256 rows a packet from the top two bits while the next packet
 * is read, and the best HD_TOPN rows' 8-bit values are then fetched. */
#include "top_query.h"

extern const uint8_t top4_code[], top4_end[];
enum { CODE_TOP4 = 99, TOP_PACKETS = HD_EMB_CHUNKS, TOP_OUT = 544, TOP_JOBS = 32 };

static _Alignas(16) uint8_t top_image[TOP4_INPUT];
static _Alignas(16) uint8_t top_packet[2][HD_TOP_BYTES];
static _Alignas(16) uint8_t top_out[2][TOP_OUT];
static _Alignas(16) uint8_t top_row_data[HD_TOPN * HD_HIDDEN];
static float top_scales[HD_VOCAB], top_row_scales[HD_TOPN];
static int top_ids[HD_TOPN];
static uint32_t top_heap[HD_TOPN];
static unsigned top_count;

#ifdef HD_TOPCHECK
/* The same kernel in C, run on every packet the RSP scores. */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-label"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#include "top_model.h"
#pragma GCC diagnostic pop
static uint32_t top_compared, top_differ;
static void top_compare(const uint8_t *packet, const uint8_t *out)
{
    static uint8_t dmem[4096], expect[TOP_OUT];
    memset(dmem, 0, sizeof dmem);
    memcpy(dmem, top_image, TOP4_INPUT);
    *(uint32_t *)(dmem + 0xfc8) = 16;
    top_model(dmem, packet, expect);
    top_compared++;
    if (memcmp(expect, out, TOP_OUT)) top_differ++;
}
#endif

static void top_load_scales(void)
{
    if (!USE_TOP) return;
    for (unsigned c = 0; c < HD_EMB_CHUNKS; c++) {
        card_to_cart(where[HD_B_EMB8 + c] + 256 * HD_HIDDEN / 512, 2, LANDING);
        pi_copy(block_buffer, LANDING, 1024);
        memcpy(top_scales + 256 * c, block_buffer, 1024);
    }
}

/* Keep the HD_TOPN largest keys: score first, then the lower id. Least at the root. */
static void top_offer(uint32_t key)
{
    unsigned at;
    if (top_count < HD_TOPN) {
        for (at = top_count++; at && top_heap[(at - 1) / 2] > key; at = (at - 1) / 2)
            top_heap[at] = top_heap[(at - 1) / 2];
    } else {
        if (key <= top_heap[0]) return;
        for (at = 0;;) {
            unsigned low = 2 * at + 1;
            if (low >= HD_TOPN) break;
            if (low + 1 < HD_TOPN && top_heap[low + 1] < top_heap[low]) low++;
            if (top_heap[low] >= key) break;
            top_heap[at] = top_heap[low];
            at = low;
        }
    }
    top_heap[at] = key;
}

static void top_wait(void)
{
    const uint32_t t0 = TICKS_READ();
    const unsigned halt = SP_STATUS_HALTED | SP_STATUS_BROKE;
    if (!wait_sp(halt | DMA_MASK, halt)) hd_die("top_rsp", *SP_STATUS);
    cost[1].rsp += (uint32_t)(TICKS_READ() - t0);
}

static void top_start(const uint8_t *packet, uint8_t *out)
{
    data_cache_hit_writeback_invalidate(out, TOP_OUT);
    SP_DMEM[0xfc0 / 4] = PhysicalAddr(packet);
    SP_DMEM[0xfc4 / 4] = PhysicalAddr(out);
    SP_DMEM[0xfc8 / 4] = 16;
    MEMORY_BARRIER();
    start_tile(0);
}

static void top_consume(unsigned c, const uint8_t *packet, uint8_t *out)
{
    data_cache_hit_invalidate(out, TOP_OUT);
#ifdef HD_TOPCHECK
    top_compare(packet, out);
#endif
    (void)packet;
    const int16_t *score = (const int16_t *)out;
    for (unsigned r = 0; r < 256; r++)
        top_offer((uint32_t)(score[r] + 32768) << 16 | (0xffffu - (256 * c + r)));
}

static void top_first_pass(const float *x)
{
    top4_query(x, 32767, top_image);
    data_cache_hit_writeback(top_image, sizeof top_image);
    if (!wait_sp(SP_STATUS_HALTED | DMA_MASK, SP_STATUS_HALTED) ||
        !transfer(0x1000, top4_code, top4_end - top4_code, false) ||
        !transfer(0, top_image, TOP4_INPUT, false))
        hd_die("top_load", *SP_STATUS);
    s.sp.loaded = CODE_TOP4;        /* the next projection reloads its own code */
    top_count = 0;
    const uint8_t *packet[2] = {0, 0};
    for (unsigned c = 0; c < TOP_PACKETS; c++) {
        packet[c & 1] = fetch(HD_B_TOP + c, HD_TOP_BYTES, top_packet[c & 1]);
        if (c) top_wait();
        top_start(packet[c & 1], top_out[c & 1]);
        if (c) top_consume(c - 1, packet[(c - 1) & 1], top_out[(c - 1) & 1]);
    }
    top_wait();
    const unsigned last = (TOP_PACKETS - 1) & 1;
    top_consume(TOP_PACKETS - 1, packet[last], top_out[last]);
}

/* Each selected row to top_row_data: from RDRAM, cartridge memory, or the card
 * (neighbouring ids in one job, up to TOP_JOBS jobs queued at once). */
static void top_fetch_rows(void)
{
    uint8_t on_card[HD_TOPN];
    unsigned jobs = 0;
    uint32_t t0 = TICKS_READ();
    for (unsigned i = 0; i < HD_TOPN;) {
        const unsigned c = top_ids[i] / 256, block = HD_B_EMB8 + c;
        on_card[i] = !in_ram[block] && !cached[block];
        if (!on_card[i]) { i++; continue; }
        unsigned n = 1;
        while (i + n < HD_TOPN && top_ids[i + n] == top_ids[i] + (int)n && top_ids[i + n] / 256 == (int)c)
            on_card[i + n++] = 1;
        const uint32_t slot = V8L_RING_REG + 16 * tail;
        v8c_poke(&card, slot, ((n - 1) << 4) | 5);
        v8c_poke(&card, slot + 4, LANDING + i * 512);
        v8c_poke(&card, slot + 8, n * 512);
        v8c_poke(&card, slot + 12, HD_LBA + where[block] + top_ids[i] % 256);
        tail = (tail + 1) & 63;
        card_sectors += n;
        i += n;
        if (++jobs == TOP_JOBS || i == HD_TOPN) {
            v8c_poke(&card, V8L_TAIL_REG, tail);
            list_wait(where[block]);
            jobs = 0;
        }
    }
    if (jobs) {
        v8c_poke(&card, V8L_TAIL_REG, tail);
        list_wait(tail);
    }
    cost[1].card += (uint32_t)(TICKS_READ() - t0);
    t0 = TICKS_READ();
    for (unsigned i = 0; i < HD_TOPN;) {
        const unsigned block = HD_B_EMB8 + top_ids[i] / 256, at = top_ids[i] % 256 * HD_HIDDEN;
        unsigned n = 1;
        if (on_card[i]) {
            while (i + n < HD_TOPN && on_card[i + n]) n++;
            pi_copy(top_row_data + i * HD_HIDDEN, LANDING + i * 512, n * 512);
        } else if (in_ram[block]) {
            memcpy(top_row_data + i * HD_HIDDEN, in_ram[block] + at, HD_HIDDEN);
        } else {
            pi_copy(top_row_data + i * HD_HIDDEN, cached[block] + at, HD_HIDDEN);
        }
        i += n;
    }
    cost[1].pi += (uint32_t)(TICKS_READ() - t0);
}

int hd_top_rows(const float *x, const int8_t **rows, const float **scales, const int **ids)
{
    top_first_pass(x);
    /* ids ascending, so equal exact scores resolve as in the full scan */
    for (unsigned i = 0; i < HD_TOPN; i++) {
        const int id = 0xffff - (int)(top_heap[i] & 0xffff);
        unsigned at = i;
        for (; at && top_ids[at - 1] > id; at--) top_ids[at] = top_ids[at - 1];
        top_ids[at] = id;
    }
    top_fetch_rows();
    for (unsigned i = 0; i < HD_TOPN; i++) top_row_scales[i] = top_scales[top_ids[i]];
    *rows = (const int8_t *)top_row_data;
    *scales = top_row_scales;
    *ids = top_ids;
    return HD_TOPN;
}

#ifdef HD_TOPVERIFY
static uint32_t top_checks, top_misses;
void hd_top_checked(int two_step, int full)
{
    top_checks++;
    if (two_step != full) top_misses++;
}
#endif
