/* Host-only arithmetic check from the original mapped N1 payload.
 * oracle.py feeds the historical n1.h to the compiler in memory, selecting
 * its paired-row W4 reader for the ROM's already-interleaved dense tiles. */
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <assert.h>
#define N1_TOKEN
#include "n1.h"

static const uint8_t *packed;
static const uint32_t res_off = (N1_CART_END + 15) & ~15u;
static const uint32_t in_off = ((N1_CART_END + 15u) & ~15u) + N1_RESIDENT_BYTES;
static unsigned row_index, remaps;
static uint32_t word(const uint8_t *p) {
    uint32_t u;
    memcpy(&u, p, 4);
    return BE32(u);
}

static void n1_read(void *dst, uint32_t raw, uint32_t bytes) {
    uint32_t o = n1_cart(raw);
    remaps += raw != o;
    assert(o + bytes <= N1_CART_END && (o >= 0x3800200 || o + bytes <= 0x3800000));
    const t64_blk *head = N1_HEAD[0];
    if (o < head[0].cart || o >= head[15].cart + head[15].bytes) {
        memcpy(dst, packed + o, bytes);
        return;
    }
    /* Inverse of the ROM export, for a single requested W8 band or row.
     * The separate routing layers retain their original half-scale layout. */
    unsigned band = (o - head[0].cart) / 66048;
    assert(band < 16 && head[band].bytes == 66048);
    const uint8_t *w = packed + head[band].cart;
    unsigned offset = o - head[band].cart;
    uint8_t *out = dst;
    assert(offset + bytes <= 66048);
    for (unsigned i = 0; i < bytes; ++i) {
        unsigned j = offset + i;
        if (j < 65536) {
            unsigned r = j / 512;
            out[i] = w[4096*(r>>3) + 8*(j%512) + 2*(r&3) + ((r>>2)&1)];
        } else if (j < 65536 + 256) {
            uint32_t bits = word(w + 65536 + 4*((j-65536)/2));
            float f;
            memcpy(&f, &bits, 4);
            _Float16 half = f;
            uint16_t h;
            memcpy(&h, &half, 2);
            assert(n1_half(h) == f);
            out[i] = (j&1) ? h : h >> 8;
        } else {
            out[i] = 0;
        }
    }
}

static void n1_row(uint8_t *d, uint32_t r) {
    const uint8_t *log = packed + in_off + 4096 + row_index * N1_ROW_LOG;
    assert(row_index < 64*8);
    if (word(log) != r) {
        fprintf(stderr, "Engram record %u: file %u, requested %u\n", row_index, word(log), r);
        exit(2);
    }
    memcpy(d, log + 8, N1_ROW_BYTES);
    row_index++;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    int fd = open(argv[1], O_RDONLY);
    struct stat st;
    assert(fd >= 0 && !fstat(fd, &st) && st.st_size == 0x3d07800);
    packed = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    assert(packed != MAP_FAILED);
    close(fd);
    n1_res = (uint8_t *)packed + res_off;
    static uint8_t buf[700000] __attribute__((aligned(16)));
    n1_buf = buf;
    static n1_state s;
    static n1_kvb kb[N1_WIN / 16 * N1_KVN];
    static float y[2048] __attribute__((aligned(16)));
    n1_kv_init(s.kv, N1_KVN, kb);
    const uint8_t *p = packed + in_off;
    assert(word(p) == 1 && word(p+4) == 10 && word(p+8) == 64);
    int next = 0;
    for (int i = 0; i < 64; i++) {
        next = n1_step(&s, i < 10 ? (int)word(p + 12 + 4*i) : next, y);
        if (n1_err) { fprintf(stderr, "%s\n", n1_err); return 2; }
        printf("T 0 %d %d %08x\n", i, next, n1_crcf(y, 2048));
        assert(i < 9 || next);
    }
    printf("ORACLE,rows=%u,remaps=%u\n", row_index, remaps);
    return munmap((void *)packed, st.st_size);
}
