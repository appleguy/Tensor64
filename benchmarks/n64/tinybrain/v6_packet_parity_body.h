/* Host-only arithmetic observer for 64-row V6C Q4_K body bands.
 * Included directly before tinybrain.c project_as in the in-memory probe. */
#include <sys/mman.h>

enum {
    BODY_ROWS = 64, BODY_BANDS = (2*D+KV)/BODY_ROWS,
    BODY_TILE = 1184, BODY_PACKET = BODY_TILE*8*3,
    BODY_RAW = BODY_ROWS*144*3,
};
static const uint8_t *body_packets;
static uint8_t body_checked[LAYERS][3];
static unsigned body_checks;

static float body_scale(const uint8_t *be) {
    unsigned bits = be[0]*256u + be[1];
    if ((bits & 0x7c00) == 0x7c00) abort();
    if (bits < 1024 || bits >= 0x7c00) return from_half(bits);
    return from_bits(0x38000000u + (bits << 13));
}

/* Formula and lane order of consumer.c prepare/model_tile/reduce4. */
static int body_project(uint32_t offset, int cols, int rows,
                        const struct matvec *jobs, int count) {
    int layer = 0, part = -1;
    for (; layer < LAYERS; ++layer) {
        if (offset == layers[layer].q) part = 0;
        if (offset == layers[layer].k) part = 1;
        if (offset == layers[layer].o) part = 2;
        if (part >= 0) break;
    }
    if (part < 0 || cols != D || rows != (part == 1 ? KV : D) || count <= 0)
        abort();
    const int matrix = layer*BODY_BANDS + (part == 0 ? 0 : part == 1 ? D/64 : (D+KV)/64);
    for (int t = 0; t < count; ++t) {
        tb_v8_input q;
        int16_t pair[3][256];
        tb_v8_prepare(jobs[t].in, D, &q);
        for (int s = 0; s < 3; ++s)
            for (int j = 0; j < 256; j += 2) {
                int k = (j/16)*16 + (j/2)%8;
                int x = q.qs[s][j], y = q.qs[s][j+1];
                pair[s][k] = y;
                pair[s][k+8] = 16*x - y;
            }
        float *dst = jobs[t].out;
        memset(dst, 0, rows*sizeof(float));
        for (int b = 0; b < rows/64; ++b) {
            const uint8_t *band = body_packets + (matrix+b)*BODY_PACKET;
            for (int s = 0; s < 3; ++s) {
                for (int ti = 0; ti < 8; ++ti) {
                    const uint8_t *w = band + (8*s+ti)*BODY_TILE;
                    int32_t p[8] = {0}, n[8] = {0};
                    for (int g = 0; g < 8; ++g) {
                        int32_t dot[8] = {0};
                        for (int j = 0; j < 16; ++j) {
                            const int k = 32*g + 16*(j/8) + j%8;
                            for (int lane = 0; lane < 8; ++lane) {
                                int v = w[8*(16*g+j)+lane];
                                dot[lane] += v*pair[s][k] + (v&15)*pair[s][k+8];
                            }
                        }
                        for (int lane = 0; lane < 8; ++lane) {
                            p[lane] += (dot[lane]/16)*w[1024+8*g+lane];
                            n[lane] += q.sums[s][g]*w[1088+8*g+lane];
                        }
                    }
                    for (int lane = 0; lane < 8; ++lane) {
                        float pos = body_scale(w+1152+2*lane)*(float)p[lane];
                        float neg = body_scale(w+1168+2*lane)*(float)n[lane];
                        dst[b*64+ti*8+lane] += q.d[s]*(pos - neg);
                    }
                }
            }
            /* One full vector per matrix per process against GGUF, all rows. */
            if (!body_checked[layer][part]) {
                unsigned start = offset + b*BODY_RAW, skip = start%SECTOR;
                if (tb_read(start-skip,buffer,BODY_RAW+(skip ? SECTOR : 0))) abort();
                for (int j = 0; j < 64; ++j) {
                    float ref = tb_v8_affine(buffer+skip+j*432,&q,D);
                    if (!isfinite(ref) || bits_of(ref) != bits_of(dst[b*64+j])) abort();
                }
            }
        }
        if (!body_checked[layer][part]) {
            body_checked[layer][part] = 1;
            ++body_checks;
        }
    }
    return 0;
}

/* paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.23.2 */
