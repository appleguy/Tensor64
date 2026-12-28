/* Synthetic sector reader for the optional vocabulary suffix. This exercises
 * the exact scalar projection path, including GGUF's unaligned first sector. */
#include <assert.h>
#include <stdint.h>

static void verify(int row, float logit);
#define TB_CAPTURE_LOGIT verify
#define TB_HEAD_CACHE
#include "tinybrain.c"

enum { STRIDE = D / GROUP * BLOCK };
static int calls, emitted, fail_read, revision;
static unsigned received;
static float probe[D] = {1};

static int code(unsigned row) {
    return (int)((row + revision) % 251) - 125;
}

static void verify(int row, float logit) {
    assert(row == emitted++);
    assert(logit == code(row));
}

static int mock(uint32_t offset, void *dst, size_t size) {
    assert(!(offset % SECTOR) && !(size % SECTOR) && !((uintptr_t)dst % 16));
    if (++calls == fail_read) return -1;
    received += size;
    memset(dst, 0, size);
    int64_t start = (int64_t)offset - table;
    int64_t end = start + size;
    for (int64_t i = start > 0 ? start / STRIDE : 0;
         i < TB_VOCAB && i * STRIDE < end; ++i) {
        int64_t j = i * STRIDE - start;
        if (j + 1 >= 0 && j + 1 < (int64_t)size)
            ((uint8_t *)dst)[j+1] = 0x3c; /* binary16 scale 1 */
        if (j + 2 >= 0 && j + 2 < (int64_t)size)
            ((uint8_t *)dst)[j+2] = (uint8_t)code(i);
    }
    return 0;
}

static void scan(int bands, int fault) {
    const struct matvec p = {probe, NULL};
    calls = emitted = received = 0;
    fail_read = fault;
    int best = project(table, D, TB_VOCAB, &p, 1);
    if (fault) {
        assert(best < 0 && calls == fault);
        return;
    }
    assert(best == 250 - revision && emitted == TB_VOCAB);
    assert(calls == bands);
    assert(received == (unsigned)bands * BAND + (table % SECTOR ? SECTOR : 0));
    assert(suffix_ready && reuse_ready);
}

int main(void) {
    for (int skew = 0; skew < 2; ++skew) {
        table = skew ? DATA + D * 4 : SECTOR;
        reader = mock;
        initialized = 1;
        tb_reset();
        scan(250, 219);
        assert(!reuse_ready && !suffix_ready);
        tb_reset();
        scan(250, 245);
        assert(!reuse_ready && !suffix_ready);
        tb_reset();
        scan(250, 0);
        scan(214, 0);
        /* The prefill arena may be completely overwritten between replies. */
        tb_reset();
        memset(tile, 0x5a, sizeof(tile));
        scan(220, 0);
        scan(214, 0);
        /* An interrupted multi-token call must discard its expired-row lease. */
        const int ids[] = {-1, 4};
        assert(tb_prompt_step(ids, 2) < 0 && !reuse_ready && suffix_ready);
        assert(tb_init(NULL) < 0 && !reuse_ready && !suffix_ready);
        ++revision;
    }
    puts("TB_TEST,headcache,PASS");
    return 0;
}
