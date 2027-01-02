/* TinyBrainBot-360M-A75M-v6-Think, V8 mixed or publisher Q8_0.
 * Portable reference path for the VR4300 and host. No heap, no model-sized
 * allocations. All offsets address one file via a synchronous reader. */
#include "tinybrain.h"
#include "vocab.h"
#ifdef TB_MODEL_ROUTER_RSP_260
#include "tb260_router.h"
#endif
#ifdef TB_MODEL_RSP_Q8_PIECES
#include "sd_reader.h"
#include <libdragon.h>
#endif
#ifdef TB_MODEL_RSP_Q8
#include "../v6_value_rsp/q8_matvec.h"
#endif
#ifdef TB_MODEL_RSP_Q8_BANDS
#include "../v6_value_rsp/q8_band.h"
#endif
#ifdef TB_MODEL_RSP_Q8_MATRIX
#include "../v6_value_rsp/q8_matrix_guest.h"
#endif
#ifdef TB_MODEL_RSP_Q8_SCAN
#include "../v6_value_rsp/q8_word_scan.h"
#endif
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#ifdef TB_PACKED_GATE
#include "v8_gate_path.h"
#endif
#ifdef TB_PACKED_EXECUTOR
#include "v8_live_bind.h"
#include "v8x_trace.h"
#endif

enum {
    D = TB_D, LAYERS = TB_LAYERS, HEADS = TB_HEADS,
    KV_HEADS = TB_KV_HEADS, DIM = TB_DIM, KV = KV_HEADS * DIM,
    EXPERTS = TB_EXPERTS, SELECTED = TB_SELECTED,
    HIDDEN = TB_HIDDEN, GROUP = 32, BLOCK = 34, SECTOR = 512,
    PROJECTION_BYTES = 128 * (D / GROUP) * BLOCK,
    ROUTER_BYTES = D * EXPERTS * 4,
    STAGING_BYTES = PROJECTION_BYTES > ROUTER_BYTES ? PROJECTION_BYTES : ROUTER_BYTES,
    BAND = (STAGING_BYTES + SECTOR - 1) / SECTOR * SECTOR,
    F32 = 0, Q8_0 = 8,
    Q4_K = 12, Q6_K = 14,
#ifdef TB_V8
    BODY_TYPE = Q4_K, TABLE_TYPE = Q6_K, VALUE_STRIPE32 = -1
#else
    BODY_TYPE = Q8_0, TABLE_TYPE = Q8_0
#endif
};

static int down_type(int layer) {
#ifdef TB_V8
    return layer < 9 && layer % 3 ? Q4_K : Q6_K;
#else
    (void)layer;
    return Q8_0;
#endif
}

static int row_size(int type, int cols) {
    if (type == F32) return cols * 4;
#ifdef TB_V8
    if (type == VALUE_STRIPE32) type = Q8_0;
#endif
    if (type == Q8_0) return cols / GROUP * BLOCK;
    return cols / 256 * (type == Q4_K ? 144 : 210);
}

_Static_assert(TB_CONTEXT >= 1 && TB_CONTEXT <= 2048, "v6 context");
_Static_assert(sizeof(float) == 4, "requires IEEE float32");
_Static_assert(BAND >= D * EXPERTS * 4, "router staging");
_Static_assert(D == HEADS * DIM && HEADS % KV_HEADS == 0, "attention shape");
_Static_assert(D % GROUP == 0 && HIDDEN % GROUP == 0, "Q8 whole blocks");

struct layer {
    uint32_t k, attn_norm, o, q, v, down, gate, router, ffn_norm, up;
};
static struct layer layers[LAYERS];
static uint32_t table, final_norm;
static uint8_t buffer[BAND + SECTOR] __attribute__((aligned(64)));
static tb_reader reader;
static const char *error;
static int position, initialized;
#ifdef TB_V8
static int value_stripe32;
#endif

static int fail(const char *message) {
    if (!error) error = message;
    return -1;
}

const char *tb_error(void) {
    return error ? error : "";
}

int tb_read(uint32_t offset, void *dst, size_t size) {
    if (!reader || offset > TB_MODEL_FILE_BYTES || size > TB_MODEL_FILE_BYTES - offset)
        return fail("GGUF read outside file");
    if (reader(offset, dst, size)) return fail("GGUF read failed");
    return 0;
}

/* All GGUF fields and block scales are little endian even on the N64. */
static uint32_t u32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}
static float from_bits(uint32_t bits) {
    float x;
    memcpy(&x, &bits, sizeof(x));
    return x;
}
static uint32_t bits_of(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}
static float from_half(uint16_t h) {
    uint32_t mag = h & 32767;
    if (mag < 1024)
        return (int)mag * ((h & 32768) ? -0x1p-24f : 0x1p-24f);
    return from_bits((uint32_t)(h & 32768) << 16 | ((mag << 13) + 0x38000000u));
}

/* Round to nearest, ties to even. Use finite saturation for the KV cache. */
static uint16_t to_half(float x) {
    uint32_t b = bits_of(x), mag = b & 0x7fffffffu;
    uint16_t sign = (uint16_t)((b >> 16) & 0x8000u);
    if (mag >= 0x477fe000u) return sign | 0x7bff;
    if (mag < 0x38800000u) {
        if (mag <= 0x33000000u) return sign;
        int shift = 126 - (int)(mag >> 23);
        uint32_t m = (mag & 0x7fffff) | 0x800000;
        return sign | ((m + ((1u << (shift - 1)) - 1) + ((m >> shift) & 1)) >> shift);
    }
    return sign | ((mag - 0x38000000u + 0xfffu + ((mag >> 13) & 1)) >> 13);
}

/* Bind the selected file. Match the full tensor directory so a
 * differently quantized, untied, or reordered image never runs as this model.
 * Only the GGUF v3 metadata and tensors of this revision are accepted. */
#ifdef TB_MODEL_CONFIG
enum { VOCAB_OFFSET = TB_GGUF_VOCAB_OFFSET, DIRECTORY = TB_GGUF_DIRECTORY_OFFSET,
       DATA = TB_GGUF_DATA_OFFSET };
#else
enum { VOCAB_OFFSET = 909, DIRECTORY = 759477, DATA = 767200 };
#endif
_Static_assert(DATA > DIRECTORY && DATA - DIRECTORY <= BAND, "tensor directory staging");
static unsigned cursor;
static int expect32(uint32_t x) {
    if (cursor + 4 > DATA - DIRECTORY || u32(buffer + cursor) != x) return -1;
    cursor += 4;
    return 0;
}
static int expect64(uint32_t x) {
    return expect32(x) || expect32(0);
}

static int tensor(uint32_t offset, const char *name, int type, int cols, int rows, int experts) {
    unsigned len = (unsigned)strlen(name);
    if (expect64(len) || cursor + len > DATA - DIRECTORY ||
        memcmp(name, buffer + cursor, len)) return -1;
    cursor += len;
    if (expect32(experts ? 3 : rows ? 2 : 1) || expect64(cols) ||
        (rows && expect64(rows)) || (experts && expect64(experts)) ||
        expect32(type) || expect64(offset - DATA)) return -1;
    return 0;
}

#ifdef TB_MODEL_CONFIG
static unsigned tensor_index;
#ifdef TB_MODEL_RSP_Q8_BANDS
static uint32_t packed_data_start;

static int bind_q8_layout(uint32_t *directory)
{
    static const char key[] = "t64.q8_layout";
    static const char layout[] = "rows64-v1 ffn_down=2^21 other=2^22";
    enum { KEY_TYPE = 8 + sizeof key - 1, VALUE_SIZE = KEY_TYPE + 4, VALUE = VALUE_SIZE + 8 };
    if (tb_read(*directory, buffer, VALUE + sizeof layout - 1)) return -1;
    const uint32_t length = u32(buffer + VALUE_SIZE);
    if (u32(buffer) != sizeof key - 1 || u32(buffer + 4) ||
        memcmp(buffer + 8, key, sizeof key - 1) || u32(buffer + KEY_TYPE) != 8 ||
        u32(buffer + VALUE_SIZE + 4) || length < sizeof layout - 1 ||
        length > SECTOR || memcmp(buffer + VALUE, layout, sizeof layout - 1))
        return fail("Missing or invalid packed Q8 layout marker");
    *directory += VALUE + length;

    uint32_t end = *directory;
    for (unsigned i = 0; i < TB_TENSOR_COUNT; ++i)
        end += 8 + strlen(tb_tensors[i].name) + 4 + 8 * tb_tensors[i].ndim + 4 + 8;
    packed_data_start = (end + TB_GGUF_ALIGNMENT - 1) / TB_GGUF_ALIGNMENT * TB_GGUF_ALIGNMENT;
    if (packed_data_start < DATA || packed_data_start >= TB_MODEL_FILE_BYTES ||
        packed_data_start - DATA != TB_MODEL_FILE_BYTES - TB_GGUF_BYTES)
        return fail("Unexpected packed Q8 tensor data extent");
    return 0;
}
#endif

static int bind_tensor(uint32_t *addr, const char *name, int type, int cols, int rows, int experts) {
    if (tensor_index >= TB_TENSOR_COUNT) return -1;
    const tb_tensor_desc_t *d = &tb_tensors[tensor_index++];
    const uint32_t stride = row_size(type, cols);
    const uint64_t bytes = (uint64_t)stride * (rows ? rows : 1) * (experts ? experts : 1);
    if (strcmp(d->name, name) || d->type != (unsigned)type ||
        d->ndim != (experts ? 3u : rows ? 2u : 1u) ||
        d->shape[0] != (unsigned)cols || d->shape[1] != (unsigned)rows ||
        d->shape[2] != (unsigned)experts || d->row_stride != stride ||
        d->length != bytes || d->offset < DATA || d->offset > TB_MODEL_FILE_BYTES ||
        bytes > TB_MODEL_FILE_BYTES - d->offset ||
        tensor((uint32_t)d->offset, name, type, cols, rows, experts))
        return -1;
    *addr = (uint32_t)d->offset;
#ifdef TB_MODEL_RSP_Q8_BANDS
    *addr += packed_data_start - DATA;
    if (*addr > TB_MODEL_FILE_BYTES || bytes > TB_MODEL_FILE_BYTES - *addr) return -1;
#endif
    return 0;
}
#else
static uint32_t next_weight;

static int bind_tensor(uint32_t *addr, const char *name, int type, int cols, int rows, int experts) {
    if (tensor(next_weight, name, type, cols, rows, experts)) return -1;
    *addr = next_weight;
    next_weight += row_size(type, cols)
                   * (rows ? rows : 1) * (experts ? experts : 1);
    return 0;
}
#endif

static int bind_model(void) {
    uint32_t directory = DIRECTORY;
#ifdef TB_MODEL_CONFIG
    static const char model_name[] = TB_MODEL_NAME;
    _Static_assert(TB_MODEL_NAME_OFFSET >= 8 && TB_MODEL_NAME_OFFSET + sizeof(model_name) <= BAND,
                   "model name in header staging");
    if (tb_read(0, buffer, TB_MODEL_NAME_OFFSET + sizeof(model_name) - 1)) return -1;
    if (memcmp(buffer, "GGUF", 4) || u32(buffer + 4) != TB_GGUF_VERSION ||
        u32(buffer + 8) != TB_GGUF_TENSORS || u32(buffer + 12) ||
#ifdef TB_MODEL_RSP_Q8_BANDS
        u32(buffer + 16) != TB_GGUF_KVS + 1 || u32(buffer + 20) ||
#else
        u32(buffer + 16) != TB_GGUF_KVS || u32(buffer + 20) ||
#endif
        u32(buffer + TB_MODEL_NAME_OFFSET - 8) != sizeof(model_name) - 1 ||
        u32(buffer + TB_MODEL_NAME_OFFSET - 4) ||
        memcmp(buffer + TB_MODEL_NAME_OFFSET, model_name, sizeof(model_name) - 1))
        return fail("Unexpected scalar GGUF header");
    if (tb_read(VOCAB_OFFSET - 8, buffer, 8) || u32(buffer) != TB_VOCAB || u32(buffer + 4))
        return fail("Unexpected GGUF vocabulary");
    tensor_index = 0;
#ifdef TB_MODEL_RSP_Q8_BANDS
    if (bind_q8_layout(&directory)) return -1;
#endif
#else
    static const char model_name[] = "TinyBrainBot-360M-A75M-v6-Think";
    if (tb_read(0, buffer, 1024)) return -1;
    int valid_magic = memcmp(buffer, "GGUF", 4) == 0;
#ifdef TB_V8
    const int has_stripe_magic = memcmp(buffer, "V8S1", 4) == 0;
    valid_magic |= has_stripe_magic;
#endif
    if (!valid_magic || u32(buffer+4) != 3 || u32(buffer+8) != 122 ||
        u32(buffer+12) || u32(buffer+16) != 37 || u32(buffer+20) ||
        u32(buffer+130) != sizeof(model_name)-1 || u32(buffer+134) ||
        memcmp(buffer+138, model_name, sizeof(model_name)-1) ||
        memcmp(buffer+872, "tokenizer.ggml.tokens", 21) ||
        u32(buffer+VOCAB_OFFSET-8) != TB_VOCAB || u32(buffer+VOCAB_OFFSET-4))
        return fail("Expected TinyBrainBot v6 Think " TB_WEIGHT_LABEL);
    next_weight = DATA;
#endif
    if (tb_read(directory, buffer, DATA - DIRECTORY)) return -1;
    cursor = 0;
    if (bind_tensor(&final_norm, "output_norm.weight", F32, D, 0, 0) ||
        bind_tensor(&table, "token_embd.weight", TABLE_TYPE, D, TB_VOCAB, 0))
        return fail("Unexpected embedding or output tensor");
    for (int i = 0; i < LAYERS; i++) {
        struct layer *l = &layers[i];
        char name[64];
#define BIND(field, key, type, cols, rows, experts) do { \
    snprintf(name, sizeof(name), "blk.%d." key ".weight", i); \
    if (bind_tensor(&l->field, name, type, cols, rows, experts)) return fail("Unexpected layer tensor"); \
} while (0)
        BIND(k, "attn_k", BODY_TYPE, D, KV, 0);
        BIND(attn_norm, "attn_norm", F32, D, 0, 0);
        BIND(o, "attn_output", BODY_TYPE, D, D, 0);
        BIND(q, "attn_q", BODY_TYPE, D, D, 0);
        BIND(v, "attn_v", Q8_0, D, KV, 0);
        BIND(down, "ffn_down_exps", down_type(i), HIDDEN, D, EXPERTS);
        BIND(gate, "ffn_gate_exps", BODY_TYPE, D, HIDDEN, EXPERTS);
        BIND(router, "ffn_gate_inp", F32, D, EXPERTS, 0);
        BIND(ffn_norm, "ffn_norm", F32, D, 0, 0);
        BIND(up, "ffn_up_exps", BODY_TYPE, D, HIDDEN, EXPERTS);
#undef BIND
    }
#ifdef TB_MODEL_CONFIG
#ifdef TB_MODEL_RSP_Q8_BANDS
    const uint32_t expected_data = packed_data_start;
#else
    const uint32_t expected_data = DATA;
#endif
    if (tensor_index != TB_TENSOR_COUNT ||
        (directory + cursor + TB_GGUF_ALIGNMENT - 1) / TB_GGUF_ALIGNMENT * TB_GGUF_ALIGNMENT != expected_data)
#else
    if (next_weight != TB_MODEL_FILE_BYTES || (DIRECTORY + cursor + 31u) / 32u * 32u != DATA)
#endif
        return fail("GGUF storage layout mismatch");
    if (tb_read(TB_MODEL_FILE_BYTES - 1, buffer, 1)) return -1;
    if (tb_vocab_init(VOCAB_OFFSET)) return fail("GGUF vocabulary error");
#ifdef TB_V8
    value_stripe32 = has_stripe_magic;
#endif
    return 0;
}

/* Keep the residuals, routing, arithmetic and accumulation in FP32. One
 * vector of 32 codes shares one binary16 scale in GGML block_q8_0.
 * The FFN tensors store complete matrices consecutively by expert ID. */
static uint16_t keys[LAYERS][KV_HEADS][TB_CONTEXT][DIM];
static uint16_t values[LAYERS][KV_HEADS][TB_CONTEXT][DIM];
/* A prompt tile shares reads, never sequence state. The two phases
 * reuse the same scratch space. Retain expert outputs by rank so that
 * batching cannot change the order of FP32 additions. */
enum { TILE = 32 };
#ifdef TB_PACKED_GATE
static tb_reader packed_reader;
static uint32_t packed_base, packed_size;
static struct tb_pk_input packed_gate_input[TILE];
static struct tb_pk_sp packed_sp;
int tb_packed_gate_configure(tb_reader read_at, uint32_t base, uint32_t size) {
    if (!read_at || !size || (base & 511u) || (size & 511u)) return -1;
    if (packed_sp.failed && !tb_pk_drain(&packed_sp)) return -1;
    if (packed_sp.failed) return -1;
    packed_reader = read_at; packed_base = base; packed_size = size;
    return 0;
}
#endif
struct token_state {
    float residual[D], x[D];
    union {
        struct { float q[D], k[KV], v[KV], attended[D]; } attn;
        struct {
            float gate[HIDDEN], up[HIDDEN];
            /* Shift the rank planes by one VR4300 D-cache line so rank 2
             * no longer aliases the residual at the same coordinate. */
#if (defined(TB_SHIFT_EXPERT_IDS) && TB_SHIFT_EXPERT_IDS) || defined(TB_V8)
            int ids[SELECTED];
            float result[SELECTED][D];
#else
            float result[SELECTED][D];
            int ids[SELECTED];
#endif
            float prob[SELECTED];
        } ffn;
    };
};
static _Alignas(16) struct token_state tile[TILE];
#ifdef TB_HEAD_CACHE
#ifdef TB_V8
#error The fixed 104448-byte head cache is specific to the Q8 control
#endif
/* Only the final vocabulary scan uses this cache. Its immutable suffix lasts
 * until the next model bind. Rows 1..31 belong to the prompt until the last
 * residual has moved to row 0. Each extent has room for its boundary sector. */
enum { HEAD_ROWS = 128, HEAD_BANDS = TB_VOCAB / HEAD_ROWS,
       KEEP_BANDS = 30, REUSE_BANDS = 6 };
static _Alignas(16) uint8_t suffix[KEEP_BANDS * BAND + SECTOR];
static int suffix_ready, reuse_ready;
_Static_assert(TB_VOCAB == HEAD_BANDS * HEAD_ROWS && HEAD_BANDS == 250,
               "head layout changed");
_Static_assert((TILE - 1) * sizeof(tile[0]) >= REUSE_BANDS * BAND + SECTOR &&
               sizeof(tile[0]) % 16 == 0, "expired prompt rows must fit aligned reads");
#endif
#if defined(TB_V8) && !defined(TB_SCALAR_ATTENTION)
static float scores[3 * TB_CONTEXT];
#else
static float scores[TB_CONTEXT];
#endif
static float phase_cos[DIM / 2], phase_sin[DIM / 2], frequency[DIM / 2];

static inline float scale_of(const uint8_t *p) {
    return from_half(p[0] | (uint16_t)p[1] << 8);
}

#ifdef TB_V8
#include "v8_blocks.h"
#include "v8_affine.h"
#include "v8_value_stripe32.h"
static _Alignas(64) float value_lut[256];
static tb_v8_input gate_input[TILE], down_input[TILE];
#endif

static int embed(int token, float *state) {
    const int row = row_size(TABLE_TYPE, D);
    if (tb_read(table + token * row, buffer, row)) return -1;
#ifdef TB_V8
    for (int i = 0; i < D / 256; ++i)
        tb_v8_decode_q6(buffer + 210 * i, state + 256 * i);
#else
    for (int i = 0; i < D / GROUP; ++i) {
        const uint8_t *b = buffer + i * BLOCK;
        const float d = scale_of(b);
        for (int j = 0; j < GROUP; ++j)
            state[i * GROUP + j] = d * (int8_t)b[2 + j];
    }
#endif
    return 0;
}


static void norm_rows(int count) {
    for (int t = 0; t < count; ++t) {
        const float *state = tile[t].residual;
        float sum = 0;
        for (int i = 0; i < D; ++i) sum += state[i] * state[i];
        float inv = 1.0f / sqrtf(sum / D + TB_RMS_EPS);
        for (int i = 0; i < D; ++i)
            tile[t].x[i] = state[i] * inv * from_bits(u32(buffer + i * 4));
    }
}

static int norm(uint32_t offset, int count) {
    if (tb_read(offset, buffer, D * 4)) return -1;
    norm_rows(count);
    return 0;
}

static float dot(const uint8_t *row, const float *in, int cols) {
    float sum = 0.0f;
    for (int i = 0; i < cols; i += GROUP, row += BLOCK) {
        float a = 0, b = 0, c = 0, d = 0;
        const int8_t *w = (const int8_t *)(row + 2);
        for (int j = 0; j < GROUP; j += 4) {
            a += in[i + j] * w[j];
            b += in[i + j + 1] * w[j+1];
            c += in[i + j + 2] * w[j+2];
            d += in[i + j + 3] * w[j+3];
        }
        sum += ((a + b) + (c + d)) * scale_of(row);
    }
    return sum;
}
#ifdef TB_Q8_SCAN_COMPACT
#include "two_step.h"

static int compact_word_scan(uint32_t offset, const float *in, int ids[2], float scores[2])
{
    enum { stride = D / GROUP * BLOCK, slot_bytes = ((stride + SECTOR - 2) / SECTOR + 1) * SECTOR };
    _Static_assert(TWO_STEP_KEEP * slot_bytes <= TB_Q8_SCAN_LANDINGS * TB_Q8_SCAN_LANDING_BYTES,
                   "Compact scan reuses the landing pool for exact scoring");
    uint16_t rows[TWO_STEP_KEEP];
    const int count = t64_q8_word_shortlist(in, rows);
    if (count < 2) return count < 0 ? -1 : 1;

    uint8_t *landings = tb_sd_scan_landing(0);
    const uint64_t fetch = get_ticks();
    data_cache_hit_writeback_invalidate(landings, count * slot_bytes);
    for (int i = 0; i < count; ++i) {
        const uint32_t row = offset + rows[i] * stride;
        const unsigned skew = row % SECTOR;
        const unsigned span = (skew + stride + SECTOR - 1) / SECTOR * SECTOR;
        if (tb_sd_read_rsp_at(row - skew, landings + i * slot_bytes, span)) return -1;
    }
    const uint64_t gather_end = get_ticks();
#ifdef TB_Q8_SCAN_RESCORE
    uint8_t check[TWO_STEP_KEEP];
    const int filter = count == TWO_STEP_KEEP
        ? t64_q8_word_rescore(in, landings, offset, rows, slot_bytes, check) : 1;
    if (filter < 0) return -1;
#endif
    const uint64_t score_start = get_ticks();
    ids[0] = ids[1] = -1;
    scores[0] = scores[1] = -INFINITY;
    for (int i = 0; i < count; ++i) {
#ifdef TB_Q8_SCAN_RESCORE
        if (!filter && !check[i]) continue;
#endif
        const unsigned skew = (offset + rows[i] * stride) % SECTOR;
        const float score = dot(landings + i * slot_bytes + skew, in, D);
        if (score > scores[0]) {
            ids[1] = ids[0];
            scores[1] = scores[0];
            ids[0] = rows[i];
            scores[0] = score;
        } else if (score > scores[1]) {
            ids[1] = rows[i];
            scores[1] = score;
        }
    }
    t64_q8_word_gather_report(gather_end - fetch, get_ticks() - score_start);
    return 0;
}
#endif
struct matvec {
    const float *in;
    float *out;
#ifdef TB_MODEL_Q8_REUSE
    const struct t64_q8_band_input *prepared;
#endif
#ifdef TB_V8
    const tb_v8_input *packed;
#endif
};

#ifdef TB_V8
_Static_assert((int)D == (int)TB_V8_V_COLS && KV % TB_V8_V_ROWS == 0
               && BAND % TB_V8_V_BYTES == 0, "V stripe32 reader geometry");

static void project_value_stripes(const uint8_t *data, const struct matvec *jobs,
                                  int count, int base, int rows) {
    for (int band = 0; band < rows; band += TB_V8_V_ROWS, data += TB_V8_V_BYTES) {
        const int row = base + band;
        int t = 0;
        for (; t + 1 < count; t += 2)
            tb_v8_value_two(data, value_lut, jobs[t].in, jobs[t+1].in,
                            jobs[t].out + row, jobs[t+1].out + row);
        if (t < count)
            tb_v8_value_one(data, value_lut, jobs[t].in, jobs[t].out + row);
    }
}
#endif

#if defined(TB_PROJECT_AHEAD) && !defined(TB_HEAD_CACHE)
extern int tb_project_ahead(tb_reader source, uint32_t offset, void *dst, size_t size);
#endif

#ifdef TB_MODEL_RSP_Q8
static struct t64_q8_input rsp_inputs[TILE];
static float next_scores[2];
static int next_ids[2];

void tb_next_scores(int ids[2], float scores[2])
{
    memcpy(ids, next_ids, sizeof next_ids);
    memcpy(scores, next_scores, sizeof next_scores);
}
#endif

/* A null destination is used only for the one-vector vocabulary scan. */
#ifdef TB_MODEL_RSP_Q8_BANDS
_Static_assert(TB_MODEL_Q8_ALPHA_LIMIT > 0 && TB_MODEL_Q8_ALPHA_LIMIT <= INT16_MAX,
               "Missing or invalid packed model input scale limit");

#ifdef TB_MODEL_RSP_Q8_MATRIX
enum { MATRIX_MAX_DIM = D > HIDDEN ? D : HIDDEN,
       MATRIX_WEIGHT_BYTES = ((MATRIX_MAX_DIM + 63) / 64) * ((MATRIX_MAX_DIM + 127) / 128) * 8704 };
static _Alignas(64) uint8_t matrix_weights[MATRIX_WEIGHT_BYTES + SECTOR];

#ifdef TB_MODEL_RSP_Q8_PIECES
static struct {
    uint64_t attention, router, activation, scan;
#ifdef TB_MODEL_Q8_REUSE
    uint64_t shared_input;
#endif
} cpu_ticks;

#ifdef TB_MODEL_Q8_REUSE
static struct t64_q8_band_input normalized_input[TILE];

#ifdef TB_Q8_ASYNC_INPUT
static int publish_next_matrix(void);
#endif

static int code_normalized_inputs(int count)
{
    const uint64_t start = get_ticks();
    for (int t = 0; t < count; ++t) {
#ifdef TB_Q8_ASYNC_INPUT
        if (publish_next_matrix() < 0) return -1;
#endif
        t64_q8_band_prepare(&normalized_input[t], tile[t].x, D, TB_MODEL_Q8_ALPHA_LIMIT);
    }
    cpu_ticks.shared_input += get_ticks() - start;
    return 0;
}
#endif

struct matrix_stream {
    uint32_t offset;
    unsigned skip, span, published;
#ifdef TB_Q8_LANDINGS
    unsigned block_bytes;
#ifdef TB_Q8_ASYNC_EXTRAS
    unsigned inflight;
#ifdef TB_Q8_CROSS_CHAIN
    unsigned landing, chain_skip;
    bool carries_successor;
#endif
#endif
#endif
#ifdef TB_MODEL_KEEP_260
#ifndef TB_MODEL_SD_AHEAD_260
    bool read_per_block;
#endif
#endif
};

#ifdef TB_GATE_UP_PREFETCH
static struct {
    uint32_t offset;
    unsigned bytes, landed;
#ifdef TB_Q8_ASYNC_EXTRAS
    unsigned inflight;
#ifdef TB_Q8_CROSS_CHAIN
    unsigned landing, chain_skip, block, blocks;
#endif
#endif
} next_matrix;

#ifdef TB_Q8_ASYNC_EXTRAS
static typeof(next_matrix) matrix_successor;
static uint32_t next_expert_gate;

static void set_matrix_successor(uint32_t offset, unsigned cols)
{
    const unsigned bytes = cols / 128 * 8704;
    matrix_successor = (typeof(matrix_successor)){0};
    if (offset && offset % SECTOR == 0 && bytes <= TB_Q8_LANDING_BYTES)
        matrix_successor = (typeof(matrix_successor)){
            .offset=offset, .bytes=bytes,
#ifdef TB_Q8_CROSS_CHAIN
            .block=bytes, .blocks=1,
#endif
        };
}
#endif

static int publish_next_matrix(void)
{
#ifdef TB_Q8_ASYNC_EXTRAS
    if (next_matrix.inflight) {
        if (!tb_sd_ahead_collect(false))
#ifdef TB_Q8_SERVICE_RSP
            return 1;
#else
            return 0;
#endif
        next_matrix.landed += next_matrix.inflight;
        next_matrix.inflight = 0;
    }
    if (next_matrix.landed == next_matrix.bytes)
#ifdef TB_Q8_SERVICE_RSP
        return 1;
#else
        return 0;
#endif
    uint8_t *dst = tb_sd_landing(
#ifdef TB_Q8_CROSS_CHAIN
        next_matrix.landing
#else
        0
#endif
        );
    const unsigned at = next_matrix.landed;
    const int started = tb_sd_ahead_start_prefix(next_matrix.offset + at, dst + at,
                                                 next_matrix.bytes - at);
    if (started < 0)
        return -1;
    next_matrix.inflight = (unsigned)started;
#ifdef TB_Q8_SERVICE_RSP
    return started > 0 || next_matrix.landed == next_matrix.bytes;
#else
    return 0;
#endif
#else
    void *landing = matrix_weights;
#ifdef TB_Q8_LANDINGS
    if (next_matrix.bytes <= TB_Q8_LANDING_BYTES)
        landing = tb_sd_landing(0);
#endif
    const int rc = tb_sd_ahead_try_read_rsp(next_matrix.offset, landing, next_matrix.bytes);
    if (rc > 0)
        next_matrix.landed = next_matrix.bytes;
    return rc < 0 ? -1 : 0;
#endif
}
#endif

static int publish_matrix(void *ctx, unsigned need
#ifdef TB_Q8_ASYNC_EXTRAS
                          , bool required
#endif
                          )
{
    struct matrix_stream *stream = ctx;
    if (need > stream->span - stream->skip) return -1;
#ifdef TB_Q8_LANDINGS
    if (stream->block_bytes) {
        const unsigned block = stream->block_bytes;
        /* Prime only block zero. Once launched, preserve its slot and
         * opportunistically fill the other free slots from completed pages. */
#ifdef TB_Q8_ASYNC_EXTRAS
        const unsigned window = required ? need : need + (TB_Q8_LANDINGS - 2u) * block;
#else
        const unsigned window = need == block ? need : need + (TB_Q8_LANDINGS - 2u) * block;
#endif
        const unsigned limit = window < stream->span ? window : stream->span;
#ifdef TB_Q8_ASYNC_EXTRAS
        if (stream->inflight) {
#ifdef TB_Q8_MATRIX_CHAIN
            if (required && stream->published < need &&
#ifdef TB_Q8_CROSS_CHAIN
                (need < stream->span || stream->carries_successor) &&
                tb_sd_ahead_chain_ready(stream->chain_skip + need - stream->published, true))
#else
                need < stream->span &&
                tb_sd_ahead_chain_ready(need - stream->published, true))
#endif
                return 0;
#endif
            if (!tb_sd_ahead_collect(required && stream->published < need))
#ifdef TB_Q8_SERVICE_RSP
                return stream->published + stream->inflight >= need;
#else
                return 0;
#endif
            stream->published += stream->inflight;
            stream->inflight = 0;
#ifdef TB_Q8_CROSS_CHAIN
            stream->chain_skip = 0;
#endif
        }
#endif
        while (stream->published < limit) {
            const unsigned within = stream->published % block;
            uint8_t *dst = tb_sd_landing(stream->published / block
#ifdef TB_Q8_CROSS_CHAIN
                                         + stream->landing
#endif
                                         );
            const uint32_t off = stream->offset + stream->published;
            const unsigned left = block - within;
            int got;
            if (stream->published < need
#ifdef TB_Q8_ASYNC_EXTRAS
                && required
#endif
                )
                got = tb_sd_read_rsp_at(off, dst + within, left) ? -1 : (int)left;
            else {
#ifdef TB_Q8_ASYNC_EXTRAS
#ifdef TB_Q8_MATRIX_CHAIN
                const unsigned blocks = (limit - stream->published) / block;
#ifdef TB_Q8_CROSS_CHAIN
                if (!within && blocks && limit == stream->span && window > limit &&
                    next_matrix.bytes && !next_matrix.landed && !next_matrix.inflight) {
                    const unsigned room = (window - limit) / block;
                    const unsigned next = room < next_matrix.blocks ? room : next_matrix.blocks;
                    const struct tb_sd_ready_span ready[] = {
                        {off, block, blocks, stream->landing + stream->published / block},
                        {next_matrix.offset, next_matrix.block, next, next_matrix.landing},
                    };
                    got = tb_sd_ahead_start_ready(ready, sizeof ready / sizeof ready[0]);
                    if (got < 0) return -1;
                    if (got > 0) {
                        const unsigned current = limit - stream->published;
                        stream->inflight = (unsigned)got < current ? (unsigned)got : current;
                        if ((unsigned)got > current) {
                            next_matrix.inflight = got - current;
                            next_matrix.bytes = next_matrix.inflight;
                            next_matrix.chain_skip = current;
                            stream->carries_successor = true;
                        }
                        break;
                    }
                }
#endif
                if (!within && blocks >= 2) {
                    got = tb_sd_ahead_start_chain_at(off, block, blocks, stream->published / block
#ifdef TB_Q8_CROSS_CHAIN
                                                       + stream->landing
#endif
                                                       );
                    if (got < 0) return -1;
                    if (got > 0) {
                        stream->inflight = (unsigned)got;
                        break;
                    }
                }
#endif
                got = tb_sd_ahead_start_prefix(off, dst + within, left);
                if (got < 0) return -1;
                stream->inflight = (unsigned)got;
                break;
#else
                got = tb_sd_ahead_try_read_prefix(off, dst + within, left);
#endif
            }
            if (got < 0) return -1;
            if (!got) break;
            stream->published += (unsigned)got;
        }
#ifdef TB_Q8_SERVICE_RSP
        return !required && stream->published + stream->inflight >= need;
#else
        return 0;
#endif
    }
#endif
#ifdef TB_Q8_ASYNC_EXTRAS
    if (!required)
        return 0;
#endif
    while (stream->published < stream->skip + need) {
        const unsigned remaining = stream->span - stream->published;
        unsigned limit = TB_SD_PIECE_SECTORS * SECTOR;
#ifdef TB_MODEL_KEEP_260
#ifndef TB_MODEL_SD_AHEAD_260
        if (stream->read_per_block || tb_sd_keeps_sector(stream->offset + stream->published))
#endif
            limit = (stream->skip + need + SECTOR - 1) / SECTOR * SECTOR - stream->published;
#endif
        const unsigned size = remaining < limit ? remaining : limit;
        if (tb_sd_read_rsp_at(stream->offset + stream->published,
                              matrix_weights + stream->published, size)) return -1;
        stream->published += size;
    }
    return 0;
}

void tb_cpu_report(unsigned token)
{
#ifdef TB_Q8_REQUIRED_TIMING
    tb_sd_required_report(token);
#endif
    uint64_t input = t64_q8_matrix_prepare_ticks();
#ifdef TB_MODEL_Q8_REUSE
    input += cpu_ticks.shared_input;
#endif
#ifdef TB_MODEL_RSP_Q8_SCAN
    input += t64_q8_scan_prepare_ticks();
#endif
    debugf("TB_CPU,%u,input=%llu,attention=%llu,router=%llu,activation=%llu,word_scan=%llu\n",
           token, (unsigned long long)input, (unsigned long long)cpu_ticks.attention,
           (unsigned long long)cpu_ticks.router, (unsigned long long)cpu_ticks.activation,
           (unsigned long long)cpu_ticks.scan);
    memset(&cpu_ticks, 0, sizeof cpu_ticks);
}
#endif

static unsigned q8_matrix_bytes(unsigned cols, unsigned rows)
{
    return ((rows + 63) / 64) * (cols / 128) * 8704;
}

static int project_q8_bands(uint32_t offset, int cols, int rows, const struct matvec *jobs,
                            int count, unsigned weight_shift, unsigned alpha_limit)
{
    const unsigned bytes = q8_matrix_bytes(cols, rows);
    const unsigned skip = offset % SECTOR;
    const unsigned span = (skip + bytes + SECTOR - 1) / SECTOR * SECTOR;
    if (bytes > MATRIX_WEIGHT_BYTES || skip % 16)
        return fail("Invalid whole Q8 matrix staging geometry");
    const uint8_t *weights = matrix_weights + skip;
#ifdef TB_MODEL_RSP_Q8_PIECES
    struct matrix_stream stream = {
        .offset=offset-skip, .skip=skip, .span=span,
#ifdef TB_Q8_LANDINGS
        .block_bytes=!skip && q8_matrix_bytes(cols, 64) <= TB_Q8_LANDING_BYTES ?
                     q8_matrix_bytes(cols, 64) : 0,
#endif
#if defined(TB_MODEL_KEEP_260) && !defined(TB_MODEL_SD_AHEAD_260)
        .read_per_block=count >= 3,
#endif
    };
#ifdef TB_GATE_UP_PREFETCH
    const bool consuming_next = next_matrix.bytes && offset == next_matrix.offset;
    if (consuming_next) {
#ifdef TB_Q8_ASYNC_EXTRAS
        if (publish_next_matrix() < 0)
            return fail("Q8 successor read failed");
#endif
        stream.published = next_matrix.landed;
#ifdef TB_Q8_ASYNC_EXTRAS
        stream.inflight = next_matrix.inflight;
#ifdef TB_Q8_CROSS_CHAIN
        stream.landing = next_matrix.landing;
        stream.chain_skip = next_matrix.chain_skip;
#endif
#endif
    }
#ifdef TB_Q8_ASYNC_EXTRAS
    next_matrix = matrix_successor;
#ifdef TB_Q8_CROSS_CHAIN
    tb_sd_matrix_landing_set(stream.landing);
    if (stream.block_bytes)
        next_matrix.landing = (stream.landing + span / stream.block_bytes) % TB_Q8_LANDINGS;
#endif
    matrix_successor = (typeof(matrix_successor)){0};
#endif
#endif
#ifdef TB_Q8_LANDINGS
    if (stream.block_bytes)
        weights = tb_sd_landing(0);
#endif
#else
    /* A multi-block command can prefetch any block in its extent. */
    if (tb_read(offset - skip, matrix_weights, span)) return -1;
#endif
    const float *input[TILE];
    float *output[TILE];
#ifdef TB_MODEL_Q8_REUSE
    const struct t64_q8_band_input *prepared[TILE];
#endif
    for (int t = 0; t < count; ++t) {
        input[t] = jobs[t].in;
        output[t] = jobs[t].out;
#ifdef TB_MODEL_Q8_REUSE
        prepared[t] = jobs[t].prepared;
#endif
    }
    if (t64_q8_matrix_project(weights, rows, cols, weight_shift,
                              alpha_limit, count, input, output
#ifdef TB_MODEL_Q8_REUSE
                              , prepared
#endif
#ifdef TB_MODEL_RSP_Q8_PIECES
                              , publish_matrix, &stream
#endif
#ifdef TB_GATE_UP_PREFETCH
                              , next_matrix.bytes
#ifndef TB_Q8_ASYNC_EXTRAS
                                && !consuming_next
#endif
                                ? publish_next_matrix : NULL
#endif
                              ))
#ifdef TB_MODEL_RSP_Q8_PIECES
        return fail("Q8 matrix projection failed");
#else
        return fail("Whole Q8 matrix projection failed");
#endif
    return 0;
}
#else
static struct t64_q8_band_input band_input[TILE];

static int project_q8_bands(uint32_t offset, int cols, int rows, const struct matvec *jobs,
                            int count, unsigned weight_shift, unsigned alpha_limit)
{
    if (cols < 256 || cols > 768 || cols % 128 || offset % 8)
        return fail("Invalid Q8 band geometry");
    const unsigned block_bytes = T64_Q8_BAND_ROWS * row_size(Q8_0, cols);
    const unsigned blocks_per_read = BAND / block_bytes;
    if (!blocks_per_read || !alpha_limit)
        return fail("Invalid Q8 band size or scale cap");

    for (int t = 0; t < count; ++t)
        t64_q8_band_prepare(&band_input[t], jobs[t].in, cols, alpha_limit);
    int best = -1, second = -1;
    float maximum = 0.0f, runner_up = 0.0f;
    const unsigned skip = offset % SECTOR;
    offset -= skip;
    unsigned retained = 0;
    for (unsigned base = 0; base < (unsigned)rows;) {
        const unsigned left = ((unsigned)rows - base + T64_Q8_BAND_ROWS - 1) / T64_Q8_BAND_ROWS;
        const unsigned blocks = left < blocks_per_read ? left : blocks_per_read;
        const unsigned bytes = blocks * block_bytes;
        unsigned span = bytes + (skip ? SECTOR : 0);
        if (span > TB_MODEL_FILE_BYTES - offset) span = TB_MODEL_FILE_BYTES - offset;
        if (span < skip + bytes) return fail("Short Q8 band");
        if (tb_read(offset + retained, buffer + retained, span - retained)) return -1;
        if (span % SECTOR)
            t64_q8_band_publish(buffer + span / SECTOR * SECTOR, span % SECTOR);
        for (unsigned b = 0; b < blocks; ++b, base += T64_Q8_BAND_ROWS) {
            unsigned n = rows - base;
            if (n > T64_Q8_BAND_ROWS) n = T64_Q8_BAND_ROWS;
            for (int t = 0; t < count; ++t) {
                float scores[T64_Q8_BAND_ROWS];
                float *out = jobs[t].out ? jobs[t].out + base : scores;
                if (t64_q8_band_project(buffer + skip + b * block_bytes, n, cols, weight_shift,
                                        &band_input[t], out))
                    return fail("Q8 band projection failed");
                if (jobs[t].out) continue;
                for (unsigned r = 0; r < n; ++r) {
#ifdef TB_CAPTURE_LOGIT
                    TB_CAPTURE_LOGIT(base + r, scores[r]);
#endif
                    if (best < 0 || scores[r] > maximum) {
                        second = best;
                        runner_up = maximum;
                        best = base + r;
                        maximum = scores[r];
                    } else if (second < 0 || scores[r] > runner_up) {
                        second = base + r;
                        runner_up = scores[r];
                    }
                }
            }
        }
        offset += bytes;
        if (skip && base < (unsigned)rows) {
            memcpy(buffer, buffer + bytes, SECTOR);
            t64_q8_band_publish(buffer, SECTOR);
            retained = SECTOR;
        }
    }
    if (jobs[0].out) return 0;
    next_ids[0] = best;
    next_ids[1] = second;
    next_scores[0] = maximum;
    next_scores[1] = runner_up;
    return best;
}

#endif

static unsigned q8_band_weight_shift(uint32_t offset, int cols)
{
    if (cols == HIDDEN) {
        for (int i = 0; i < LAYERS; ++i) {
            const uint32_t start = layers[i].down;
            const unsigned bytes = EXPERTS * D * row_size(Q8_0, HIDDEN);
            if (offset >= start && offset - start < bytes)
                return 21;
        }
    }
    return 22;
}
#endif

static int project_as(uint32_t offset, int cols, int rows,
                      const struct matvec *jobs, int count, int type) {
#ifdef TB_MODEL_RSP_Q8_BANDS
#ifdef TB_MODEL_RSP_Q8_SCAN
    if (offset == table && type == Q8_0 && count == 1 && !jobs[0].out) {
        _Static_assert(BAND >= 128 * (D / GROUP) * BLOCK, "Q8 scan staging buffer");
#ifdef TB_Q8_SCAN_COMPACT
        const int compact = compact_word_scan(offset, jobs[0].in, next_ids, next_scores);
#ifdef TB_MODEL_RSP_Q8_MATRIX
        t64_q8_matrix_forget();
#else
        t64_q8_band_forget();
#endif
        if (compact == 0) return next_ids[0];
        if (compact < 0) return -1;
#endif
#ifdef TB_MODEL_RSP_Q8_PIECES
        /* The RSP checks all narrow replays. The CPU touches the buffer only
         * after a normal cache-maintained read on the scalar fallback path. */
        data_cache_hit_writeback_invalidate(buffer, sizeof buffer);
        const int scan = t64_q8_word_scan(buffer, offset, jobs[0].in, tb_sd_read_rsp_at, next_ids, next_scores);
#else
        const int scan = t64_q8_word_scan(buffer, offset, jobs[0].in, tb_read, next_ids, next_scores);
#endif
#ifdef TB_MODEL_RSP_Q8_MATRIX
        t64_q8_matrix_forget();
#else
        t64_q8_band_forget();
#endif
        if (scan == 0) return next_ids[0];
        if (scan < 0) return -1;
    }
#endif
    if (type == Q8_0 && offset != table)
        return project_q8_bands(offset, cols, rows, jobs, count, q8_band_weight_shift(offset, cols),
                                TB_MODEL_Q8_ALPHA_LIMIT);
#endif
    const int stride = row_size(type, cols);
    /* A packed band can end inside a sector. Retain that one sector and
     * advance the byte and sector cursors independently, even on Q6_K. */
    unsigned skip = offset % SECTOR;
    const uint8_t *boundary = NULL;
    offset -= skip;
#ifdef TB_HEAD_CACHE
    const int head = count == 1 && !jobs[0].out && cols == D &&
                     rows == TB_VOCAB && offset + skip == table;
#endif
    int best = -1;
    float maximum = 0;
#ifdef TB_MODEL_RSP_Q8
    bool rsp = type == Q8_0 && jobs[0].out && cols % GROUP == 0 &&
               cols / GROUP <= T64_Q8_MAX_GROUPS;
    float *outputs[TILE];
    int second = -1;
    float runner_up = 0.0f;
    if (rsp)
        for (int t = 0; t < count; ++t)
            t64_q8_prepare(&rsp_inputs[t], jobs[t].in, cols / GROUP);
#endif
    for (int base = 0; base < rows;) {
        int n = BAND / stride;
#ifdef TB_V8
        if (rows == TB_VOCAB) n = 128;
#endif
        if (n > rows - base) n = rows - base;
        unsigned bytes = n * stride;
        unsigned span = (skip + bytes + SECTOR - 1) / SECTOR * SECTOR;
        if (span > TB_MODEL_FILE_BYTES - offset) span = TB_MODEL_FILE_BYTES - offset;
        if (span < skip + bytes) return fail("Short projection band");
        uint8_t *data = buffer;
        int hit = 0;
#ifdef TB_HEAD_CACHE
        if (head && base >= (HEAD_BANDS - KEEP_BANDS - REUSE_BANDS) * HEAD_ROWS) {
            int band = base / HEAD_ROWS - (HEAD_BANDS - KEEP_BANDS);
            if (band >= 0) {
                data = suffix + band * BAND;
                hit = suffix_ready;
            } else {
                data = (uint8_t *)&tile + sizeof(tile[0]) + (band + REUSE_BANDS) * BAND;
                hit = reuse_ready;
            }
        }
#endif
        if (!hit) {
            unsigned retained = boundary ? SECTOR : 0;
            if (boundary && boundary != data) memcpy(data, boundary, SECTOR);
            if (tb_read(offset + retained, data + retained, span - retained))
                return fail("Short projection band");
        }
#if defined(TB_PROJECT_AHEAD) && !defined(TB_HEAD_CACHE)
        if (n < rows - base) {
            int next_rows = BAND / stride;
#ifdef TB_V8
            if (rows == TB_VOCAB) next_rows = 128;
#endif
            if (next_rows > rows - base - n) next_rows = rows - base - n;
            unsigned tail = (skip + bytes) % SECTOR;
            unsigned next_offset = offset + skip + bytes - tail;
            unsigned next_span = (tail + next_rows * stride + SECTOR - 1) / SECTOR * SECTOR;
            unsigned retained = tail ? SECTOR : 0;
            /* Only a complete next read. Keep this band (including its trailing
             * sector) untouched until the ordinary next iteration consumes it. */
            if (next_span > retained && next_offset <= TB_MODEL_FILE_BYTES &&
                next_span <= TB_MODEL_FILE_BYTES - next_offset &&
                tb_project_ahead(reader, next_offset + retained, data + retained,
                                 next_span - retained))
                return fail("Projection lookahead failed");
        }
#endif
#ifdef TB_V8
        if (type == VALUE_STRIPE32)
            project_value_stripes(data + skip, jobs, count, base, n);
        else
#endif
#ifdef TB_MODEL_RSP_Q8
        if (rsp) {
            for (int t = 0; t < count; ++t)
                outputs[t] = jobs[t].out + base;
            t64_q8_project(data + skip, n, cols / GROUP, rsp_inputs, outputs, count);
        } else
#endif
        for (int j = 0; j < n; ++j) {
            const uint8_t *row = data + skip + j * stride;
            for (int t = 0; t < count; ++t) {
                float y;
#ifdef TB_V8
                if (type == Q4_K && jobs[t].packed)
                    y = tb_v8_affine(row, jobs[t].packed, cols);
                else if (type == Q4_K)
                    y = tb_v8_dot_q4(row, jobs[t].in, cols);
                else if (type == Q6_K)
                    y = tb_v8_dot_q6(row, jobs[t].in, cols);
                else
#endif
                    y = dot(row, jobs[t].in, cols);
#ifdef TB_CAPTURE_LOGIT
                if (!jobs[t].out) TB_CAPTURE_LOGIT(base + j, y);
#endif
                if (jobs[t].out) jobs[t].out[base + j] = y;
                else if (best < 0 || y > maximum) {
#ifdef TB_MODEL_RSP_Q8
                    second = best;
                    runner_up = maximum;
#endif
                    maximum = y;
                    best = base + j;
                }
#ifdef TB_MODEL_RSP_Q8
                else if (second < 0 || y > runner_up) {
                    second = base + j;
                    runner_up = y;
                }
#endif
            }
        }
        base += n;
        const unsigned used = skip + bytes;
        skip = used % SECTOR;
        offset += used - skip;
        boundary = base < rows && skip ? data + used - skip : NULL;
    }
#ifdef TB_HEAD_CACHE
    if (head) suffix_ready = reuse_ready = 1;
#endif
#ifdef TB_MODEL_RSP_Q8
    if (!jobs[0].out) {
        next_ids[0] = best;
        next_ids[1] = second;
        next_scores[0] = maximum;
        next_scores[1] = runner_up;
    }
#endif
    return jobs[0].out ? 0 : best;
}

static int project(uint32_t offset, int cols, int rows,
                   const struct matvec *jobs, int count) {
    return project_as(offset, cols, rows, jobs, count, TABLE_TYPE);
}

static void rotate(float *z, int size) {
    /* The publisher GGUF has already permuted Q and K into adjacent pairs. */
    for (int base = 0; base < size; base += DIM) {
        for (int j = 0; j < DIM / 2; ++j) {
            float *pair = z + base + 2 * j;
            float a = pair[0], b = pair[1];
            pair[0] = a * phase_cos[j] - b * phase_sin[j];
            pair[1] = a * phase_sin[j] + b * phase_cos[j];
        }
    }
}

static void softmax(float *p, int count) {
    float high = p[0], sum = 0;
    for (int i = 1; i < count; ++i) if (p[i] > high) high = p[i];
    for (int i = 0; i < count; ++i) {
        float z = p[i] - high;
        p[i] = z < -80.0f ? 0.0f : expf(z);
        sum += p[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < count; ++i) p[i] *= inv;
}

#if defined(TB_V8) && !defined(TB_SCALAR_ATTENTION)
#include "v6_fp16_attention.h"
#endif

/* Only K and V from non-output positions in the final layer can affect a
 * future prediction. The explicit option permits reporting the reduced routes. */
#if (defined(TB_V8) || defined(TB_LAST_PROMPT_ROWS)) && !defined(TB_ALL_PROMPT_ROWS) && !defined(TB_ROUTE) && !defined(TB_CACHE_ATTENTION)
#define TB_LAST_ONLY
#endif

static void append_attention(int layer, int t, int query) {
    const int pos = position + t;
    float *q = tile[t].attn.q, *k = tile[t].attn.k, *v = tile[t].attn.v;
    float *attended = tile[t].attn.attended;
    for (int j = 0; j < DIM / 2; ++j) {
        phase_cos[j] = cosf(pos * frequency[j]);
        phase_sin[j] = sinf(pos * frequency[j]);
    }
    if (query) rotate(q, D);
    rotate(k, KV);
#ifdef TB_CACHE_ATTENTION
    if (TB_CACHE_ATTENTION(layer, pos, q, k, v, attended)) return;
#endif
    for (int h = 0; h < KV_HEADS; ++h)
        for (int i = 0; i < DIM; ++i) {
            keys[layer][h][pos][i] = to_half(k[h * DIM + i]);
            values[layer][h][pos][i] = to_half(v[h * DIM + i]);
        }
    if (!query) return;
#if defined(TB_V8) && !defined(TB_SCALAR_ATTENTION)
    tb_v6_grouped(q, &keys[layer][0][0][0], &values[layer][0][0][0],
                  TB_CONTEXT, pos + 1, attended, scores);
#else
    for (int h = 0; h < HEADS; ++h) {
        const int kv_head = h / (HEADS / KV_HEADS);
        for (int prior = 0; prior <= pos; ++prior) {
            float a = 0;
            for (int i = 0; i < DIM; ++i)
                a += q[h * DIM + i] * from_half(keys[layer][kv_head][prior][i]);
            scores[prior] = a * 0.125f;
        }
        softmax(scores, pos + 1);
        float *dst = attended + h * DIM;
        memset(dst, 0, DIM * sizeof(float));
        for (int prior = 0; prior <= pos; ++prior)
            for (int i = 0; i < DIM; ++i)
                dst[i] += scores[prior] * from_half(values[layer][kv_head][prior][i]);
    }
#endif
}

static void attend(int layer, int t) { append_attention(layer, t, 1); }

#ifdef TB_MODEL_SD_AHEAD_260
static struct tb_sd_span matrix_span(uint32_t offset, unsigned cols, unsigned rows)
{
    unsigned skip = offset % SECTOR;
    unsigned bytes = q8_matrix_bytes(cols, rows);
    return (struct tb_sd_span){
        .offset = offset - skip,
        .bytes = (skip + bytes + SECTOR - 1) / SECTOR * SECTOR,
    };
}
#endif

static int attention_rows(int layer, int count, int first) {
    const struct layer *l = &layers[layer];
    struct matvec jobs[TILE] = {0};
#ifdef TB_Q8_ASYNC_NORM
    if (tb_read(l->attn_norm, buffer, D * 4)) return -1;
#else
    if (norm(l->attn_norm, count)) return -1;
#endif
#ifdef TB_Q8_PIPELINE
    struct tb_sd_span spans[4];
    unsigned spans_used = 0;
    if (first < count)
        spans[spans_used++] = matrix_span(l->q, D, D);
    spans[spans_used++] = matrix_span(l->k, D, KV);
    spans[spans_used++] = matrix_span(l->v, D, KV);
    if (first < count)
        spans[spans_used++] = matrix_span(l->o, D, D);
    const bool queued = tb_sd_ahead_begin_cold_kept(spans, spans_used, TB_SD_PIECE_SECTORS, false);
#endif
#ifdef TB_Q8_ASYNC_INPUT
    set_matrix_successor(first < count ? l->q : l->k, D);
    next_matrix = matrix_successor;
    matrix_successor = (typeof(matrix_successor)){0};
#endif
#ifdef TB_Q8_ASYNC_NORM
    if (publish_next_matrix() < 0) goto read_failed;
    norm_rows(count);
#endif
#ifdef TB_MODEL_Q8_REUSE
    if (code_normalized_inputs(count)) goto read_failed;
#endif
    for (int i = 0; i < count; ++i) {
        jobs[i] = (struct matvec){.in=tile[i].x, .out=tile[i].attn.q};
#ifdef TB_MODEL_Q8_REUSE
        jobs[i].prepared = &normalized_input[i];
#endif
    }
#ifdef TB_Q8_ASYNC_EXTRAS
    set_matrix_successor(first < count ? l->k : l->v, D);
#endif
    if (first < count && project_as(l->q, D, D, jobs+first, count-first, BODY_TYPE)) goto read_failed;
#ifdef TB_Q8_ASYNC_EXTRAS
    set_matrix_successor(l->v, D);
#ifdef TB_Q8_CROSS_CHAIN
    matrix_successor.blocks = KV / 64;
#endif
#endif
    for (int i = 0; i < count; ++i) jobs[i].out = tile[i].attn.k;
    if (project_as(l->k, D, KV, jobs, count, BODY_TYPE)) goto read_failed;
    for (int i = 0; i < count; ++i) jobs[i].out = tile[i].attn.v;
#ifdef TB_Q8_ASYNC_EXTRAS
    set_matrix_successor(
#ifdef TB_Q8_PI_CHAIN
        0,
#else
        first < count ? l->o : 0,
#endif
        D);
#endif
#ifdef TB_V8
    if (value_stripe32) {
        if (project_as(l->v, D, KV, jobs, count, VALUE_STRIPE32)) goto read_failed;
    } else
#endif
    if (project_as(l->v, D, KV, jobs, count, Q8_0)) goto read_failed;
#ifdef TB_Q8_PI_CHAIN
    if (first < count) {
        set_matrix_successor(l->o, D);
        next_matrix = matrix_successor;
        matrix_successor = (typeof(matrix_successor)){0};
        if (next_matrix.bytes && D > 64) {
            unsigned blocks = D / 64;
            if (blocks > TB_Q8_LANDINGS) blocks = TB_Q8_LANDINGS;
            const int started = tb_sd_ahead_start_chain(l->o, next_matrix.bytes, blocks);
            if (started < 0) goto read_failed;
            if (started > 0) {
                next_matrix.bytes = (unsigned)started;
                next_matrix.inflight = (unsigned)started;
            }
        }
    }
#endif
#ifdef TB_MODEL_RSP_Q8_PIECES
    uint64_t attention_start = get_ticks();
#endif
    for (int i = 0; i < first; ++i) append_attention(layer, i, 0);
    if (first == count) {
#ifdef TB_Q8_PIPELINE
        if (queued) tb_sd_ahead_end(true);
#endif
#ifdef TB_MODEL_RSP_Q8_PIECES
        cpu_ticks.attention += get_ticks() - attention_start;
#endif
        return 0;
    }
    for (int i = first; i < count; ++i) {
#ifdef TB_Q8_ASYNC_EXTRAS
        if (publish_next_matrix() < 0) goto read_failed;
#endif
        attend(layer, i);
        jobs[i] = (struct matvec){.in=tile[i].attn.attended, .out=tile[i].attn.q};
    }
#ifdef TB_MODEL_RSP_Q8_PIECES
    cpu_ticks.attention += get_ticks() - attention_start;
#endif
    if (project_as(l->o, D, D, jobs+first, count-first, BODY_TYPE)) goto read_failed;
#ifdef TB_Q8_PIPELINE
    if (queued) tb_sd_ahead_end(true);
#endif
    for (int i = first; i < count; ++i)
        for (int j = 0; j < D; ++j) tile[i].residual[j] += tile[i].attn.q[j];
    return 0;

read_failed:
#ifdef TB_Q8_ASYNC_EXTRAS
    tb_sd_ahead_collect(true);
#endif
#ifdef TB_Q8_PIPELINE
    if (queued) tb_sd_ahead_end(false);
#endif
    return -1;
}

#ifdef TB_MODEL_ROUTER_RSP_260
_Static_assert((int)EXPERTS == (int)TB260_ROUTER_EXPERTS && D == 512 && LAYERS == 12,
               "router packet geometry");
#endif
#ifdef TB_MODEL_ROUTER_TRACE_260
static uint8_t router_ids[LAYERS][TILE][SELECTED], router_counts[LAYERS];
static unsigned router_positions[LAYERS];

void tb_router_report(unsigned token)
{
    for (unsigned layer = 0; layer < LAYERS; ++layer) {
        if (!router_counts[layer]) continue;
        char text[TILE * 16 + 1];
        unsigned used = 0;
        for (unsigned t = 0; t < router_counts[layer]; ++t) {
            const uint8_t *ids = router_ids[layer][t];
            used += snprintf(text + used, sizeof text - used, "%s%u/%u/%u/%u",
                             t ? ";" : "", ids[0], ids[1], ids[2], ids[3]);
        }
        debugf("TB_ROUTER_IDS,%u,layer=%u,start=%u,ids=%s\n",
               token, layer, router_positions[layer], text);
        router_counts[layer] = 0;
    }
}
#endif

static int route(struct token_state *s
#ifdef TB_MODEL_ROUTER_TRACE_260
                 , unsigned layer, unsigned t
#endif
                 ) {
    float weights[EXPERTS];
#ifdef TB_MODEL_ROUTER_RSP_260
    if (!tb260_router_scores(layer, t != 0, s->x, weights)) return fail("RSP router failed");
#else
    for (int e = 0; e < EXPERTS; ++e) {
        float y = 0;
        const uint8_t *w = buffer + e * D * 4;
        for (int i = 0; i < D; ++i) y += s->x[i] * from_bits(u32(w + i * 4));
        weights[e] = y;
    }
#endif
    /* Softmax of the top four logits equals selecting four probabilities
     * and renormalizing. Break ties in ascending expert order. */
    for (int r = 0; r < SELECTED; ++r) {
        int e = 0;
        for (int i = 1; i < EXPERTS; ++i) if (weights[i] > weights[e]) e = i;
        s->ffn.ids[r] = e;
        s->ffn.prob[r] = weights[e];
        weights[e] = -INFINITY;
    }
    softmax(s->ffn.prob, SELECTED);
#ifdef TB_MODEL_ROUTER_TRACE_260
    for (unsigned r = 0; r < SELECTED; ++r)
        router_ids[layer][t][r] = s->ffn.ids[r];
    router_positions[layer] = position;
    router_counts[layer] = t + 1;
#endif
    return 0;
}

static int expert(const struct layer *l, int e, int count) {
    struct matvec jobs[TILE];
    struct token_state *active[TILE];
    int rank[TILE];
#ifdef TB_PACKED_GATE
    int token_index[TILE];
#endif
    int n = 0;
    for (int t = 0; t < count; ++t) {
        for (int r = 0; r < SELECTED; ++r) {
            if (tile[t].ffn.ids[r] != e) continue;
            active[n] = &tile[t];
            rank[n] = r;
#ifdef TB_PACKED_GATE
            token_index[n] = t;
#endif
            jobs[n] = (struct matvec){.in=tile[t].x, .out=tile[t].ffn.gate};
#ifdef TB_MODEL_Q8_REUSE
            jobs[n].prepared = &normalized_input[t];
#endif
#ifdef TB_V8
            jobs[n].packed = &gate_input[t];
#endif
            ++n;
            break;
        }
    }
    if (!n) return 0;
    const int down = down_type((int)(l - layers));
    const uint32_t offset = e * HIDDEN * row_size(BODY_TYPE, D);
#ifdef TB_PACKED_GATE
    if (packed_reader) {
        for (unsigned kind = 0; kind < 2; ++kind) {
            for (unsigned row = 0; row < HIDDEN; row += 64) {
                struct v8_band band;
                const void *payload;
                if (v8_lookup((unsigned)(l - layers), kind ? V8_UP : V8_GATE,
                              (unsigned)e, row, &band) || band.format != V8_Q4 ||
                    band.cols != D || band.rows != 64 ||
                    v8_read_band(packed_reader, packed_base, packed_size, &band,
                                 buffer, sizeof buffer, &payload))
                    return fail("packed gate/up read failed");
                for (int i = 0; i < n; ++i) {
                    float *out = kind ? active[i]->ffn.up : active[i]->ffn.gate;
                    if (!tb_pk_project(&packed_sp, &packed_gate_input[token_index[i]],
                                       payload, band.valid_bytes, 64, out + row)) {
                        tb_pk_drain(&packed_sp);
                        return fail("packed gate/up projection failed");
                    }
                }
            }
        }
        if (!tb_pk_drain(&packed_sp)) return fail("packed gate/up drain failed");
    } else
#endif
    {
#ifdef TB_Q8_ASYNC_EXTRAS
    set_matrix_successor(l->up + offset, D);
#ifdef TB_Q8_CROSS_CHAIN
    matrix_successor.blocks = HIDDEN / 64;
#endif
#elif defined(TB_GATE_UP_PREFETCH)
    const uint32_t up_offset = l->up + offset;
    if (BODY_TYPE == Q8_0 && !(up_offset % SECTOR) && !(l->gate % SECTOR))
        next_matrix = (typeof(next_matrix)){.offset = up_offset, .bytes = q8_matrix_bytes(D, 64)};
#endif
    if (project_as(l->gate + offset, D, HIDDEN, jobs, n, BODY_TYPE)) return -1;
    for (int i = 0; i < n; ++i) jobs[i].out = active[i]->ffn.up;
#ifdef TB_Q8_ASYNC_EXTRAS
    if (down == Q8_0) {
        set_matrix_successor(l->down + e * D * row_size(down, HIDDEN), HIDDEN);
#ifdef TB_Q8_CROSS_CHAIN
        matrix_successor.blocks = D / 64;
#endif
    }
#endif
    if (project_as(l->up + offset, D, HIDDEN, jobs, n, BODY_TYPE)) return -1;
#if defined(TB_GATE_UP_PREFETCH) && !defined(TB_Q8_ASYNC_EXTRAS)
    next_matrix.bytes = next_matrix.landed = 0;
#endif
    }
#ifdef TB_MODEL_RSP_Q8_PIECES
    uint64_t activation_start = get_ticks();
#endif
    for (int j = 0; j < n; ++j) {
        float *gate = active[j]->ffn.gate, *up = active[j]->ffn.up;
        for (int i = 0; i < HIDDEN; ++i) {
#ifdef TB_Q8_ASYNC_EXTRAS
            if (!(i & 31) && publish_next_matrix() < 0)
                return -1;
#endif
            float a = gate[i];
            float t = fabsf(a) > 80.0f ? 0.0f : expf(-fabsf(a));
            float sigmoid = (a >= 0.0f ? 1.0f : t) / (1.0f + t);
            up[i] *= a * sigmoid;
        }
        jobs[j] = (struct matvec){.in=up, .out=active[j]->ffn.result[rank[j]]};
#ifdef TB_V8
        if (down == Q4_K) {
            tb_v8_prepare(up, HIDDEN, &down_input[j]);
            jobs[j].packed = &down_input[j];
        }
#endif
    }
#ifdef TB_MODEL_RSP_Q8_PIECES
    cpu_ticks.activation += get_ticks() - activation_start;
#endif
#ifdef TB_Q8_ASYNC_EXTRAS
    set_matrix_successor(next_expert_gate, D);
#ifdef TB_Q8_CROSS_CHAIN
    matrix_successor.blocks = HIDDEN / 64;
#endif
#endif
    return project_as(l->down + e * D * row_size(down, HIDDEN), HIDDEN, D, jobs, n, down);
}

#ifdef TB_PACKED_EXECUTOR
static struct v8x_storage exec_storage;
static struct v8x_template exec_order = {{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}};
static struct v8xt *exec_trace;
int tb_packed_executor_configure(const uint8_t order[16], struct v8xt *trace) {
    if (!order) return -1;
    unsigned seen = 0;
    for (unsigned i = 0; i < 16; ++i) {
        if (order[i] >= 16 || (seen & (1u << order[i]))) return -1;
        unsigned band = order[i];
        if ((band % 8 && !(seen & (1u << (band - 1)))) ||
            (band >= 8 && !(seen & (1u << (band - 8))))) return -1;
        seen |= 1u << order[i];
    }
    memcpy(exec_order.band, order, 16);
    exec_trace = trace;
    return 0;
}
static struct v8a_route exec_routes[TILE];
static uint32_t exec_positions[TILE];
static bool exec_lookup(void *ctx, unsigned layer, enum v8a_role role, unsigned expert_id, unsigned row, struct v8a_band *out) {
    (void)ctx;
    struct v8_band b;
    if (v8_lookup(layer, role == V8A_GATE ? V8_GATE : V8_UP, expert_id, row, &b)) return false;
    *out = (struct v8a_band){b.sector,b.padded_bytes,b.valid_bytes,b.payload_in_sector,b.cols,b.rows,b.format};
    return true;
}
static bool exec_read(void *ctx, const struct v8x_batch *batch, const struct v8x_op *op, const void **payload) {
    (void)ctx; (void)batch;
    struct v8_band b = {0};
    b.sector = op->image_offset / 512u; b.valid_bytes = op->valid_bytes; b.padded_bytes = op->backing_bytes;
    return !v8_read_band(packed_reader, packed_base, packed_size, &b, buffer, sizeof buffer, payload);
}
static bool exec_project(void *ctx, const struct v8x_batch *batch, const struct v8x_op *op, unsigned i, const void *payload) {
    (void)ctx;
    unsigned t = batch->consumers[i].tile;
    float *out = op->role == V8A_GATE ? tile[t].ffn.gate : tile[t].ffn.up;
    return tb_pk_project(&packed_sp, &packed_gate_input[t], payload, op->valid_bytes, 64, out + op->row_start);
}
static bool exec_release(void *ctx, const struct v8x_op *op) { (void)ctx; (void)op; return true; }
static bool exec_drain(void *ctx, const struct v8x_batch *batch) { (void)ctx; (void)batch; return tb_pk_drain(&packed_sp); }
static bool exec_down(void *ctx, const struct v8x_batch *batch) {
    const struct layer *l = ctx;
    struct matvec jobs[TILE];
    int down = down_type((int)(l - layers));
    for (unsigned j = 0; j < batch->count; ++j) {
        const struct v8x_consumer *c = &batch->consumers[j];
        float *gate = tile[c->tile].ffn.gate, *up = tile[c->tile].ffn.up;
        for (int i = 0; i < HIDDEN; ++i) {
            float a = gate[i], t = fabsf(a) > 80.0f ? 0.0f : expf(-fabsf(a));
            up[i] *= a * ((a >= 0.0f ? 1.0f : t) / (1.0f + t));
        }
        jobs[j] = (struct matvec){.in=up, .out=tile[c->tile].ffn.result[c->rank]};
#ifdef TB_V8
        if (down == Q4_K) { tb_v8_prepare(up, HIDDEN, &down_input[j]); jobs[j].packed = &down_input[j]; }
#endif
    }
    return !project_as(l->down + batch->expert * D * row_size(down, HIDDEN), HIDDEN, D, jobs, batch->count, down);
}
#endif

#ifdef TB_MODEL_SD_AHEAD_260
static struct tb_sd_span expert_reads[EXPERTS * 3];


static int project_experts_ahead(const struct layer *l, int count)
{
    bool wanted[EXPERTS] = {false};
    for (int t = 0; t < count; ++t)
        for (int r = 0; r < SELECTED; ++r)
            wanted[tile[t].ffn.ids[r]] = true;

    unsigned reads = 0;
    for (int e = 0; e < EXPERTS; ++e) {
        if (!wanted[e]) continue;
        const uint32_t input_offset = e * HIDDEN * row_size(BODY_TYPE, D);
        const uint32_t down_offset = e * D * row_size(BODY_TYPE, HIDDEN);
        expert_reads[reads++] = matrix_span(l->gate + input_offset, D, HIDDEN);
        expert_reads[reads++] = matrix_span(l->up + input_offset, D, HIDDEN);
        expert_reads[reads++] = matrix_span(l->down + down_offset, HIDDEN, D);
    }
    tb_sd_ahead_begin(expert_reads, reads);
#ifdef TB_Q8_ASYNC_INPUT
    unsigned first = 0;
    while (!wanted[first]) ++first;
    set_matrix_successor(l->gate + first * HIDDEN * row_size(BODY_TYPE, D), D);
    next_matrix = matrix_successor;
    matrix_successor = (typeof(matrix_successor)){0};
    if (code_normalized_inputs(count)) {
        tb_sd_ahead_end(false);
        return -1;
    }
#endif
    int rc = 0;
    for (int e = 0; e < EXPERTS; ++e) {
        if (!wanted[e]) continue;
#ifdef TB_Q8_ASYNC_EXTRAS
        next_expert_gate = 0;
        for (int next = e + 1; next < EXPERTS; ++next) {
            if (wanted[next]) {
                next_expert_gate = l->gate + next * HIDDEN * row_size(BODY_TYPE, D);
                break;
            }
        }
#endif
        if ((rc = expert(l, e, count)) != 0) break;
    }
    tb_sd_ahead_end(rc == 0);
    return rc;
}
#endif

static int mix(int layer, int count) {
    const struct layer *l = &layers[layer];
    if (norm(l->ffn_norm, count)) return -1;
#ifdef TB_MODEL_ROUTER_RSP_260
    if (!tb260_router_begin()) return fail("Invalid RSP router image");
#else
    if (tb_read(l->router, buffer, EXPERTS * D * 4)) return -1;
#endif
    for (int t = 0; t < count; ++t) {
#ifdef TB_MODEL_RSP_Q8_PIECES
        uint64_t route_start = get_ticks();
#endif
        if (route(&tile[t]
#ifdef TB_MODEL_ROUTER_TRACE_260
                  , layer, t
#endif
                  )) return -1;
#ifdef TB_MODEL_RSP_Q8_PIECES
        cpu_ticks.router += get_ticks() - route_start;
#endif
#ifdef TB_PACKED_GATE
        if (packed_reader && !tb_pk_prepare(&packed_gate_input[t], TB_PK_Q4, tile[t].x, D))
            return fail("packed gate preparation failed");
#endif
#ifdef TB_V8
        /* All four experts' gate/up pairs share this normalized input. */
        tb_v8_prepare(tile[t].x, D, &gate_input[t]);
#endif
#ifdef TB_ROUTE
        TB_ROUTE(position + t, layer, tile[t].ffn.ids, tile[t].ffn.prob);
#endif
    }
#if defined(TB_MODEL_Q8_REUSE) && !defined(TB_Q8_ASYNC_INPUT)
    if (code_normalized_inputs(count)) return -1;
#endif
#ifdef TB_PACKED_EXECUTOR
    if (packed_reader) {
        for (int t = 0; t < count; ++t) {
            exec_routes[t].layer = layer; exec_positions[t] = position + t;
            for (int r = 0; r < SELECTED; ++r) exec_routes[t].expert[r] = tile[t].ffn.ids[r];
        }
        struct v8x_live live = {exec_routes, exec_positions, (unsigned)count, 1};
        struct v8a_ram ram = {buffer, sizeof buffer, true};
        struct v8x_grant grant = {&ram, NULL, 1, 0, packed_size, false};
        struct v8x_callbacks cb = {exec_lookup, exec_read, exec_project, exec_release, exec_drain, exec_down};
        struct v8x_plan plan;
        enum v8x_result rc = v8x_bind_live(&plan, &exec_storage, &exec_order, &live, &grant, 0, (struct v8x_first_ids){1,1,1,1}, &cb, (void *)l);
        if (rc == V8X_OK) {
            rc = exec_trace ? v8xt_execute(exec_trace, &plan, &live, &grant, &cb, (void *)l) : v8x_execute(&plan, &live, &grant, &cb, (void *)l);
            if (rc != V8X_OK) { tb_pk_drain(&packed_sp); return fail("packed executor failed"); }
        } else {
            for (int e = 0; e < EXPERTS; ++e) if (expert(l, e, count)) return -1;
        }
    } else
#endif
#ifdef TB_MODEL_SD_AHEAD_260
    if (project_experts_ahead(l, count)) return -1;
#else
    for (int e = 0; e < EXPERTS; ++e)
        if (expert(l, e, count)) return -1;
#endif
    for (int t = 0; t < count; ++t) {
        struct token_state *s = &tile[t];
        for (int i = 0; i < D; ++i) {
            float sum = 0;
            for (int r = 0; r < SELECTED; ++r)
                sum += s->ffn.prob[r] * s->ffn.result[r][i];
            s->residual[i] += sum;
        }
    }
    return 0;
}

void tb_reset(void) {
    /* All positions through the new cursor are written before use. */
    position = 0;
#ifdef TB_HEAD_CACHE
    reuse_ready = 0;
#endif
    if (initialized) error = NULL;
}

int tb_init(tb_reader read_at) {
#ifdef TB_HEAD_CACHE
    suffix_ready = reuse_ready = 0;
#endif
    reader = read_at;
#ifdef TB_MODEL_RSP_Q8_PIECES
    /* The matrix staging range is DMA-only after initialization. */
    data_cache_hit_writeback_invalidate(matrix_weights, sizeof matrix_weights);
#ifdef TB_Q8_LANDINGS
    data_cache_hit_writeback_invalidate(tb_sd_landing(0), TB_Q8_LANDINGS * TB_Q8_LANDING_BYTES);
#endif
#endif
    initialized = 0;
    error = NULL;
#ifdef TB_V8
    value_stripe32 = 0;
#endif
    if (bind_model()) return -1;
#ifdef TB_V8
    if (value_stripe32) tb_v8_value_lut(value_lut);
#endif
    for (int i = 0; i < DIM / 2; ++i)
        frequency[i] = powf(TB_ROPE_BASE, -2.0f * i / DIM);
    initialized = 1;
    tb_reset();
    return 0;
}

static int forward(const int *ids, int count, int predict) {
    if (!initialized || error) return fail("Decoder not ready");
    if (!ids || count < 1) return fail("Invalid prompt");
    /* Predicting the next ID needs a position beyond the consumed input. */
    if (count > TB_CONTEXT - position - predict) return fail("Context exhausted");
#ifdef TB_HEAD_CACHE
    if (count > 1) reuse_ready = 0;
#endif
    for (int i = 0; i < count; ++i)
        if ((unsigned)ids[i] >= TB_VOCAB) return fail("Invalid token ID");
    int n;
    do {
        n = count < TILE ? count : TILE;
        for (int i = 0; i < n; ++i)
            if (embed(ids[i], tile[i].residual)) return -1;
        for (int i = 0; i < LAYERS; ++i) {
            int first = 0;
#ifdef TB_LAST_ONLY
            if (i == LAYERS-1) first = n - (predict && count == n);
#endif
            if (attention_rows(i, n, first)) return -1;
            if (first == n) continue;
            if (first)
                memcpy(tile[0].residual, tile[first].residual, sizeof(tile[0].residual));
            if (mix(i, n-first)) return -1;
#if defined(TB_LAST_ONLY) && defined(TB_MODEL_ROUTER_TRACE_260)
            router_positions[i] += first;
#endif
        }
        position += n;
        ids += n;
        count -= n;
    } while (count);
    if (!predict) return 0;
#ifndef TB_LAST_ONLY
    if (n > 1) memcpy(tile[0].residual, tile[n-1].residual, sizeof(tile[0].residual));
#endif
    if (norm(final_norm, 1)) return -1;
    const struct matvec scan = {.in=tile[0].x, .out=NULL};
#ifdef TB_MODEL_RSP_Q8_PIECES
    uint64_t scan_start = get_ticks();
    int next = project(table, D, TB_VOCAB, &scan, 1);
    cpu_ticks.scan += get_ticks() - scan_start;
    return next;
#else
    return project(table, D, TB_VOCAB, &scan, 1);
#endif
}

int tb_prefill(int token) { return forward(&token, 1, 0); }
int tb_step(int token) { return forward(&token, 1, 1); }
int tb_prompt_step(const int *tokens, int count) { return forward(tokens, count, 1); }
