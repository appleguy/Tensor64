#include "v8_staged_file.h"

#include <assert.h>
#include <string.h>

struct mock {
    uint32_t lba[4], sectors[4];
    unsigned calls, fail_call;
    size_t copies;
    size_t direct_bytes;
    void *last_landing;
};

static uint8_t byte_at(uint32_t lba, unsigned index)
{
    return (uint8_t)(lba * 13u + index * 7u);
}

static int read_sectors(void *ctx, uint32_t lba, uint32_t sectors, void *landing)
{
    struct mock *m = ctx;
    assert(m->calls < 4 && sectors <= 128);
    m->lba[m->calls] = lba;
    m->last_landing = landing;
    m->sectors[m->calls++] = sectors;
    if (m->calls == m->fail_call) return -1;
    uint8_t *p = landing;
    for (uint32_t i = 0; i < sectors * 512; ++i)
        p[i] = byte_at(lba + i / 512, i % 512);
    return 0;
}

static void copied(void *ctx, size_t bytes)
{
    ((struct mock *)ctx)->copies += bytes;
}

static void direct_ready(void *ctx, void *dst, size_t bytes)
{
    struct mock *m = ctx;
    assert(dst == m->last_landing);
    m->direct_bytes += bytes;
}

static void test_native_router_view(void)
{
    enum { ROUTER = 73728, BACKING = 74240, PREFIX = 224 };
    static const uint32_t offsets[] = {
        34966240, 51954400, 68942560, 88363744, 105351904, 122340064,
        141761248, 158749408, 175737568, 195158752, 214579936, 234001120,
    };
    static _Alignas(16) uint8_t scratch[65536], baseline[ROUTER];
    static _Alignas(16) uint8_t landing[BACKING + 32];
    struct mock m = {0};
    const struct v8_staged_extent native = {0, 15668224, 467552};
    const struct v8_staged_extent packed = {0, 16136448, 480042};
    const struct v8_staged_file n = {239386336, &native, 1, scratch,
                                    sizeof scratch, 128, &m, read_sectors, copied};
    const struct v8_staged_file p = {245781504, &packed, 1, scratch,
                                    sizeof scratch, 128, &m, read_sectors, copied};
    const struct v8_staged_grant grant = {landing+16, BACKING, direct_ready};
    const struct v8_staged_grant packed_grant = {landing+16, 28672, direct_ready};
    const struct v8_staged_grant short_grant = {landing+16, ROUTER, direct_ready};
    const struct v8_staged_grant overlap = {scratch, sizeof scratch, direct_ready};
    const void *view = NULL;

    assert(!v8_staged_bind_pair_direct(&n, &p, &packed_grant));
    assert(v8_staged_read_native_view(offsets[0], ROUTER, &short_grant, &view));
    assert(v8_staged_read_native_view(offsets[0], ROUTER, &overlap, &view));
    assert(v8_staged_read_native_view(n.file_bytes-1, 1, &grant, &view));
    assert(!view && m.calls == 0);
    for (size_t i = 0; i < sizeof offsets / sizeof *offsets; ++i) {
        const uint32_t lba = native.lba + offsets[i]/512;
        m = (struct mock){0};
        memset(landing, 0xa5, sizeof landing);
        assert(!v8_staged_read_at(offsets[i], baseline, ROUTER));
        assert(m.copies == ROUTER && m.direct_bytes == 0);
        assert(!v8_staged_read_native_view(offsets[i], ROUTER, &grant, &view));
        assert(m.calls == 4 && m.copies == ROUTER && m.direct_bytes == BACKING);
        assert(m.lba[0] == lba && m.lba[2] == lba);
        assert(m.lba[1] == lba+128 && m.lba[3] == lba+128);
        assert(m.sectors[0] == 128 && m.sectors[1] == 17);
        assert(m.sectors[2] == 128 && m.sectors[3] == 17);
        assert(m.last_landing == landing+16+65536);
        assert(view == landing+16+PREFIX && !memcmp(view, baseline, ROUTER));
        assert(landing[15] == 0xa5 && landing[16+BACKING] == 0xa5);
    }

    m = (struct mock){.fail_call = 2};
    view = NULL;
    assert(v8_staged_read_native_view(offsets[0], ROUTER, &grant, &view));
    assert(!view && m.calls == 2 && m.direct_bytes == 65536 && m.copies == 0);
    assert(v8_staged_read_at(0, baseline, 1));
    assert(v8_staged_read_packed_at(0, landing+16, 512));
    assert(m.calls == 2);
    assert(v8_staged_unbind(false) && !v8_staged_unbind(true));
}

int main(void)
{
    _Alignas(16) uint8_t scratch[1024];
    uint8_t dst[1600];
    struct mock m = {0};
    const struct v8_staged_extent split[] = {{0, 100, 2}, {2, 750, 3}};
    const struct v8_staged_extent native = {0, 15668224, 467552};
    struct v8_staged_file f = {239386336, &native, 1, scratch, sizeof(scratch),
                               2, &m, read_sectors, copied};

    assert(!v8_staged_bind(&f));
    assert(v8_staged_bind(&f));
    assert(!v8_staged_read_at(509, dst+1, 7));
    assert(m.lba[0] == native.lba && m.sectors[0] == 2);
    for (unsigned i = 0; i < 7; ++i)
        assert(dst[i+1] == byte_at(native.lba + (509+i)/512, (509+i)%512));
    assert(!v8_staged_read_at(f.file_bytes-1, dst+1, 1));
    assert(m.lba[1] == native.lba + native.sectors-1 && m.sectors[1] == 1);
    assert(dst[1] == byte_at(m.lba[1], (f.file_bytes-1)%512));
    assert(v8_staged_read_at(f.file_bytes-1, dst, 2));
    assert(!v8_staged_read_at(f.file_bytes, NULL, 0));
    assert(v8_staged_read_at(0, scratch, 1));
    assert(m.calls == 2 && m.copies == 8);
    assert(v8_staged_unbind(false));
    assert(!v8_staged_unbind(true));

    f.extents = split;
    f.extent_count = 2;
    f.file_bytes = 2500;
    m = (struct mock){0};
    assert(!v8_staged_bind(&f));
    memset(dst, 0xa5, sizeof(dst));
    assert(!v8_staged_read_at(1000, dst+1, 1500));
    assert(dst[0] == 0xa5 && dst[1501] == 0xa5 && m.copies == 1500);
    assert(m.calls == 3 && m.lba[0] == 101 && m.lba[1] == 750 && m.lba[2] == 752);
    for (unsigned i = 0; i < 1500; ++i) {
        unsigned pos = 1000+i;
        uint32_t lba = pos < 1024 ? 100 + pos/512 : 750 + (pos-1024)/512;
        assert(dst[1+i] == byte_at(lba, pos%512));
    }

    m = (struct mock){.fail_call = 2};
    assert(v8_staged_read_at(1000, dst+1, 1500));
    assert(m.calls == 2 && m.copies == 24);
    assert(v8_staged_read_at(0, dst, 1) && m.calls == 2);
    assert(v8_staged_unbind(false));
    assert(!v8_staged_unbind(true));

    f.extent_count = 1;
    assert(v8_staged_bind(&f));

    _Alignas(16) uint8_t granted[1536];
    const struct v8_staged_grant grant = {granted, sizeof granted, direct_ready};
    const struct v8_staged_grant bad_grant = {scratch, sizeof scratch, direct_ready};
    f.extent_count = 2;
    m = (struct mock){0};
    assert(v8_staged_bind_direct(&f,&bad_grant));
    assert(!v8_staged_bind_direct(&f,&grant));
    assert(!v8_staged_read_at(512,granted,1536));
    assert(m.calls==2 && m.direct_bytes==1536 && m.copies==0);
    assert(m.last_landing==granted+512 && m.lba[1]==750);
    assert(granted[0]==byte_at(101,0) && granted[512]==byte_at(750,0));
    assert(!v8_staged_read_at(512,granted+1,511));
    assert(m.calls==3 && m.direct_bytes==1536 && m.copies==511);
    assert(m.last_landing==scratch);
    m.fail_call=4;
    assert(v8_staged_read_at(512,granted,512));
    assert(m.last_landing==granted && m.direct_bytes==1536);
    assert(v8_staged_unbind(false));
    assert(!v8_staged_unbind(true));

    const struct v8_staged_extent packed = {0, 16136448, 480042};
    f.extents = &native;
    f.extent_count = 1;
    f.file_bytes = 239386336;
    struct v8_staged_file p = f;
    p.extents = &packed;
    p.file_bytes = 245781504;
    p.context = NULL;
    m = (struct mock){0};
    assert(v8_staged_bind_pair(&f, &p));
    p.context = &m;
    assert(!v8_staged_bind_pair(&f, &p));
    assert(!v8_staged_read_at(0, dst, 1));
    assert(!v8_staged_read_packed_at(0, dst+1, 1));
    assert(m.lba[0] == native.lba && m.lba[1] == packed.lba);
    assert(dst[0] == byte_at(native.lba, 0) && dst[1] == byte_at(packed.lba, 0));
    assert(v8_staged_read_at(p.file_bytes-1, dst, 1));
    assert(!v8_staged_read_packed_at(p.file_bytes-1, dst, 1));
    assert(m.lba[2] == packed.lba + packed.sectors - 1);
    m.fail_call = 4;
    assert(v8_staged_read_packed_at(0, dst, 1));
    assert(v8_staged_read_at(0, dst, 1) && m.calls == 4);
    assert(v8_staged_unbind(false));
    assert(!v8_staged_unbind(true));

    m = (struct mock){.fail_call = 1};
    assert(!v8_staged_bind_pair(&f, &p));
    assert(v8_staged_read_at(0, dst, 1));
    assert(v8_staged_read_packed_at(0, dst, 1) && m.calls == 1);
    assert(!v8_staged_unbind(true));
    assert(!v8_staged_bind(&f));
    assert(v8_staged_read_packed_at(0, dst, 1));
    assert(!v8_staged_unbind(true));

    m = (struct mock){0};
    assert(v8_staged_bind_pair_direct(&f, &p, NULL));
    assert(v8_staged_bind_pair_direct(&f, &p, &bad_grant));
    assert(!v8_staged_bind_pair_direct(&f, &p, &grant));
    assert(!v8_staged_read_at(0, granted, 512) && m.last_landing == scratch);
    assert(!v8_staged_read_packed_at(512, granted, 512) && m.last_landing == granted);
    assert(!v8_staged_read_packed_at(513, granted, 512) && m.last_landing == scratch);
    assert(m.copies == 1024 && m.direct_bytes == 512);
    m.fail_call = 4;
    assert(v8_staged_read_packed_at(512, granted, 512) && m.last_landing == granted);
    assert(m.calls == 4 && m.copies == 1024 && m.direct_bytes == 512);
    assert(v8_staged_read_at(0, dst, 1) && m.calls == 4);
    assert(v8_staged_unbind(false) && !v8_staged_unbind(true));
    test_native_router_view();
    return 0;
}
/* Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · GPT-6.2 Sol · trial-dlq.12.45.24 */
