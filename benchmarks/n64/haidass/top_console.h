/* The two-step output scan on the console, included by console_model_guest.c:
 * the RSP scores 256 rows a packet from the top two bits while the next packet
 * is read, and the best HD_TOPN rows' 8-bit values are then fetched. */
#include "top_query.h"
_Static_assert(HD_TOP_BYTES == 41984 + TOP4_TAIL && HD_TOP_BYTES <= HD_SLOT_BYTES, "first-pass block");

extern const uint8_t top4_code[], top4_end[];
enum { CODE_TOP4 = 99, TOP_PACKETS = HD_EMB_CHUNKS, TOP_OUT = 544, TOP_JOBS = 32 };

static _Alignas(16) uint8_t top_image[TOP4_INPUT];
#ifndef HD_STREAM
#error the two-step output layer reads its packets from the stream: build with HD_STREAM
#endif
static _Alignas(16) uint8_t top_out[2][TOP_OUT];
static _Alignas(16) uint8_t top_row_data[ROW_CAP * HD_HIDDEN];   /* in the order asked for */
static const int8_t *top_row[HD_TOPN];
/* Rows are asked for as soon as they look likely, from this packet on. */
enum { ASK_FROM = 64, ROW_HASH = 1024 };
static uint16_t row_id[ROW_CAP], row_hash[ROW_HASH];              /* row_hash: place in row_id, plus 1 */
static float top_scales[HD_VOCAB], top_row_scales[HD_TOPN];
static int top_ids[HD_TOPN];
static uint32_t top_heap[HD_TOPN];
static unsigned top_count;
static uint32_t top_column[TOP4_COLS];          /* from the card file's header */
static float top_factor[TOP4_COLS];
static int32_t top_weight[TOP4_COLS];
/* A packet's tail, kept after its slot is given up. */
static _Alignas(16) int8_t top_tail[2][TOP4_TAIL];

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

/* Where an id is, or belongs, in row_hash. */
static unsigned row_place(unsigned id)
{
    unsigned h = id % ROW_HASH;
    while (row_hash[h] && row_id[row_hash[h] - 1] != id) h = (h + 1) % ROW_HASH;
    return h;
}

/* Ask the card for a row, once. */
static bool row_ask(unsigned id)
{
    const unsigned h = row_place(id);
    if (row_hash[h]) return true;
    if (rows_wanted == ROW_CAP) return false;
    row_id[rows_wanted] = id;
    row_sector[rows_wanted] = where[HD_B_EMB8 + id / 256] + id % 256;
    MEMORY_BARRIER();
    disable_interrupts();
    row_hash[h] = ++rows_wanted;
    rows_here = false;
#ifdef HD_QUICK
    quick.len = 0;                     /* the rows' read needs the bus */
#endif
    enable_interrupts();
    return true;
}

static void top_keep_tail(const uint8_t *packet, int8_t *tail)
{
    const uint8_t *from = packet + HD_TOP_BYTES - TOP4_TAIL;
    data_cache_hit_invalidate((void *)from, TOP4_TAIL);
    memcpy(tail, from, TOP4_TAIL);
}

static void top_consume(unsigned c, uint8_t *out)
{
    data_cache_hit_invalidate(out, TOP_OUT);
    const int16_t *score = (const int16_t *)out;
    int least = top_count < HD_TOPN ? -32768 : (int)(top_heap[0] >> 16) - 32768;
    for (unsigned r = 0; r < 256; r++) {
        const int value = top4_correct(score[r], top_tail[c & 1], r, top_weight);
        if (value < least) continue;
        const uint32_t key = (uint32_t)(value + 32768) << 16 | (0xffffu - (256 * c + r));
        if (top_count == HD_TOPN && key <= top_heap[0]) continue;
        top_offer(key);
        if (top_count == HD_TOPN) least = (int)(top_heap[0] >> 16) - 32768;
        if (c >= ASK_FROM) row_ask(256 * c + r);
    }
    if (c + 1 == ASK_FROM)
        for (unsigned i = 0; i < top_count; i++) row_ask(0xffffu - (top_heap[i] & 0xffff));
    rows_kick();
}

/* Packet c from the stream; the time waited for it counts as the bus's. */
static const uint8_t *hd_need_top(unsigned c)
{
    if (in_ram[HD_B_TOP + c]) return in_ram[HD_B_TOP + c];
    const uint32_t before = stream_wait_ticks;
    const uint8_t *packet = stream_need(HD_B_TOP + c);
    cost[1].pi += stream_wait_ticks - before;
    return packet;
}

static void top_first_pass(const float *x)
{
    const unsigned halved = top4_query(x, 32767, top_image);
    top4_column_weights(x, halved, top_column, top_factor, top_weight);
    data_cache_hit_writeback(top_image, sizeof top_image);
    if (!wait_sp(SP_STATUS_HALTED | DMA_MASK, SP_STATUS_HALTED) ||
        !transfer(0x1000, top4_code, top4_end - top4_code, false) ||
        !transfer(0, top_image, TOP4_INPUT, false))
        hd_die("top_load", *SP_STATUS);
    s.sp.loaded = CODE_TOP4;        /* the next projection reloads its own code */
    top_count = 0;
    memset(row_hash, 0, sizeof row_hash);
    rows_wanted = rows_asked = 0;
    const uint8_t *packet = 0;
    for (unsigned c = 0; c < TOP_PACKETS; c++) {
        if (c) top_wait();
#ifdef HD_TOPCHECK
        if (c) {
            data_cache_hit_invalidate(top_out[(c - 1) & 1], TOP_OUT);
            top_compare(packet, top_out[(c - 1) & 1]);
            data_cache_hit_invalidate((void *)packet, HD_TOP_BYTES);
        }
#endif
        packet = hd_need_top(c);    /* frees the last packet's slot */
        top_start(packet, top_out[c & 1]);
        top_keep_tail(packet, top_tail[c & 1]);
        if (c) top_consume(c - 1, top_out[(c - 1) & 1]);
    }
    top_wait();
    top_consume(TOP_PACKETS - 1, top_out[(TOP_PACKETS - 1) & 1]);
}

/* The rows asked for are on their way; put the selected ones in order. */
static void top_fetch_rows(void)
{
    for (unsigned i = 0; i < HD_TOPN; i++)
        if (!row_ask(top_ids[i])) hd_die("rows", i);
    uint32_t t0 = TICKS_READ();
    if (!stream_run) stream_resume();
    while (!rows_here) {
        rows_kick();
        if (TICKS_READ() - t0 > TICKS_FROM_MS(1000)) hd_die("rows_late", rows_asked);
    }
    cost[1].card += (uint32_t)(TICKS_READ() - t0);
    t0 = TICKS_READ();
    stream_pause();
    pi_copy(top_row_data, LANDING, rows_wanted * 512);
    stream_resume();
    cost[1].pi += (uint32_t)(TICKS_READ() - t0);
}

int hd_top_rows(const float *x, const int8_t *const **rows, const float **scales, const int **ids)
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
    for (unsigned i = 0; i < HD_TOPN; i++) {
        top_row[i] = (const int8_t *)top_row_data + (row_hash[row_place(top_ids[i])] - 1) * HD_HIDDEN;
        top_row_scales[i] = top_scales[top_ids[i]];
    }
    *rows = top_row;
    *scales = top_row_scales;
    *ids = top_ids;
    return HD_TOPN;
}

/* A token's own row: usually the one the last output layer chose. */
const int8_t *hd_embed_row(int token, float *scale)
{
    static _Alignas(16) uint8_t one[512];
    *scale = top_scales[token];
    const unsigned at = row_hash[row_place(token)];
    if (at) return (const int8_t *)top_row_data + (at - 1) * HD_HIDDEN;
    stream_pause();
    const uint32_t t0 = TICKS_READ();
    list_read(where[HD_B_EMB8 + token / 256] + token % 256, 1, LANDING);
    card_sectors++;
    cost[0].card += (uint32_t)(TICKS_READ() - t0);
    pi_copy(one, LANDING, 512);
    return (const int8_t *)one;
}

#ifdef HD_TOPVERIFY
static uint32_t top_checks, top_misses;
void hd_top_checked(int two_step, int full)
{
    top_checks++;
    if (two_step != full) top_misses++;
}
#endif
