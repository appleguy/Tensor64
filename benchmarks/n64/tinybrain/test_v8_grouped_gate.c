#include <assert.h>

#include "v8_grouped_gate.h"
#include "v8_lookup_generated.h"

enum { PACKED_LBA = 16136448, PACKED_SECTORS = 480042 };
static const struct v8_staged_extent media = {0, PACKED_LBA, PACKED_SECTORS};
static _Alignas(16) uint8_t landing[V8G_BAND_VALID];

struct mock {
    uint32_t expect[V8X_BANDS];
    unsigned begins, reads, finishes, fail_read;
    bool fail_begin, fail_finish;
};

static bool lookup(void *ctx, unsigned layer, enum v8a_role role,
                   unsigned expert, unsigned row, struct v8a_band *out)
{
    (void)ctx;
    struct v8_band b;
    if (v8_lookup(layer, role == V8A_GATE ? V8_GATE : V8_UP, expert, row, &b))
        return false;
    *out = (struct v8a_band){b.sector, b.padded_bytes, b.valid_bytes,
                             b.payload_in_sector, b.cols, b.rows, b.format};
    return true;
}

static int begin(void *ctx, void *dst, const uint32_t list[V8G_LIST_SPANS], bool overlap)
{
    struct mock *m = ctx;
    assert(dst == landing && overlap);
    for (unsigned i = 0; i < V8G_LIST_SPANS; ++i)
        assert(list[i] == m->expect[i / 2 * 4 + i % 2]);
    ++m->begins;
    return m->fail_begin ? -1 : 0;
}

static int read_band(void *ctx, uint32_t lba, void *dst)
{
    struct mock *m = ctx;
    assert(m->reads < V8X_BANDS && dst == landing && lba == m->expect[m->reads]);
    return ++m->reads == m->fail_read ? -1 : 0;
}

static int finish(void *ctx)
{
    struct mock *m = ctx;
    ++m->finishes;
    return m->fail_finish ? -1 : 0;
}

static const struct v8g_ops backend = {lookup, begin, read_band, finish};

static void load(unsigned layer, unsigned expert, struct v8x_op ops[V8X_BANDS], struct mock *m)
{
    for (unsigned i = 0; i < V8X_BANDS; ++i) {
        struct v8a_band band;
        enum v8a_role role = i % 2 ? V8A_UP : V8A_GATE;
        unsigned row = i / 2 * 64;
        assert(lookup(NULL, layer, role, expert, row, &band));
        m->expect[i] = PACKED_LBA + band.sector;
        ops[i] = (struct v8x_op){
            .op_id = i + 1, .request_id = i + 1, .packet_id = i + 1, .lease_id = i + 1,
            .image_offset = band.sector * 512, .valid_bytes = band.valid,
            .backing_bytes = band.padded, .row_start = row, .role = role
        };
    }
}

int main(void)
{
    struct v8g_session session = {0};
    struct v8x_op ops[V8X_BANDS];
    struct v8x_batch batch = {.ops = ops, .count = 1};
    struct mock m;
    const void *payload;
    for (unsigned layer = 0; layer < 12; ++layer) {
        for (unsigned expert = 0; expert < 24; ++expert) {
            m = (struct mock){0};
            load(layer, expert, ops, &m);
            batch.expert = expert;
            assert(!v8g_begin(&session, &backend, &m, &media, 1, PACKED_SECTORS * 512u,
                              layer, &batch, landing, sizeof landing, true));
            for (unsigned i = 0; i < V8X_BANDS; ++i) {
                assert(!v8g_read(&session, &ops[i], &payload) && payload == landing);
                assert(!v8g_release(&session, &ops[i]));
            }
            assert(!v8g_finish(&session, true) && !session.active);
            assert(m.begins == 1 && m.reads == 16 && m.finishes == 1);
        }
    }

    m = (struct mock){.fail_begin = true};
    load(0, batch.expert, ops, &m);
    const uint32_t seam = ops[0].image_offset / 512 + 56;
    const struct v8_staged_extent split[] = {
        {0, PACKED_LBA, seam}, {seam, PACKED_LBA + seam + 1, PACKED_SECTORS - seam}
    };
    assert(v8g_begin(&session, &backend, &m, split, 2, PACKED_SECTORS * 512u,
                     0, &batch, landing, sizeof landing, true));
    assert(!m.begins && !session.active);
    ops[1].image_offset += 512;
    assert(v8g_begin(&session, &backend, &m, &media, 1, PACKED_SECTORS * 512u,
                     0, &batch, landing, sizeof landing, true));
    assert(!m.begins && !session.active);
    load(0, batch.expert, ops, &m);
    assert(v8g_begin(&session, &backend, &m, &media, 1, PACKED_SECTORS * 512u,
                     0, &batch, landing, sizeof landing, true));
    assert(session.active && session.fault && m.begins == 1);
    assert(v8g_finish(&session, true) && !session.active);

    m = (struct mock){.fail_read = 2, .fail_finish = true};
    load(0, batch.expert, ops, &m);
    assert(!v8g_begin(&session, &backend, &m, &media, 1, PACKED_SECTORS * 512u,
                      0, &batch, landing, sizeof landing, true));
    assert(!v8g_read(&session, &ops[0], &payload) && !v8g_release(&session, &ops[0]));
    assert(v8g_read(&session, &ops[1], &payload) && !payload);
    assert(v8g_read(&session, &ops[1], &payload) && m.reads == 2);
    assert(v8g_finish(&session, false) && !m.finishes && session.active);
    assert(v8g_finish(&session, true) && m.finishes == 1 && session.active);
    m.fail_finish = false;
    assert(v8g_finish(&session, true) && m.finishes == 2 && !session.active);

    m = (struct mock){0};
    load(0, batch.expert, ops, &m);
    assert(!v8g_begin(&session, &backend, &m, &media, 1, PACKED_SECTORS * 512u,
                      0, &batch, landing, sizeof landing, true));
    assert(!v8g_read(&session, &ops[0], &payload));
    assert(v8g_read(&session, &ops[1], &payload) && !payload && m.reads == 1);
    assert(v8g_finish(&session, true) && !session.active);
    return 0;
}
/* Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · Codex GPT-6 · trial-dlq.12.45.24 */
