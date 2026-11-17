/* Host reference for the D640/G3-packed PleIAs Monad dense Llama checkpoint. */
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LAYERS 64
#define VOCAB 8192
#define D 256
#define HEADS 4
#define HD 64
#define FFN 768
#define MAX_CTX 2048
#define TILE_R 8
#define TILE_C 64
#define MATRIX_COUNT (1 + 7 * LAYERS)

typedef struct {
    const uint8_t *codes;
    const uint8_t *scales;
    int rows;
    int cols;
    int row_tiles;
    int col_groups;
    int scale_exp;
} Matrix;

typedef struct {
    float *attn_norm;
    float *ffn_norm;
    Matrix q, k, v, o, gate, up, down;
} Layer;

typedef struct {
    uint8_t *blob;
    size_t blob_size;
    Matrix embedding;
    Layer layers[LAYERS];
    float *final_norm;
    float eps;
    float rope_theta;
} Model;

typedef struct {
    size_t positions;
    float *keys;
    float *values;
    int8_t *keys_q8;
    int8_t *values_q8;
    float *key_scales;
    float *value_scales;
    float *cosines;
    float *sines;
    int quantized;
} Cache;

static uint32_t read_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static uint16_t read_be16(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}

static float read_be_float(const uint8_t *p) {
    uint32_t bits = read_be32(p);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int load_blob(const char *path, Model *model) {
    FILE *file = fopen(path, "rb");
    long length;
    if (!file) {
        fprintf(stderr, "%s: %s\n", path, strerror(errno));
        return 0;
    }
    if (fseek(file, 0, SEEK_END) != 0 || (length = ftell(file)) < 64 ||
        fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "%s: invalid asset length\n", path);
        fclose(file);
        return 0;
    }
    model->blob = (uint8_t *)malloc((size_t)length);
    if (!model->blob) {
        fclose(file);
        return 0;
    }
    model->blob_size = (size_t)length;
    if (fread(model->blob, 1, model->blob_size, file) != model->blob_size) {
        fprintf(stderr, "%s: short read\n", path);
        fclose(file);
        return 0;
    }
    fclose(file);
    return 1;
}

static const uint8_t *take_bytes(const uint8_t **cursor, const uint8_t *end,
                                size_t count) {
    const uint8_t *result;
    if ((size_t)(end - *cursor) < count) return NULL;
    result = *cursor;
    *cursor += count;
    return result;
}

static float *take_norm(const uint8_t **cursor, const uint8_t *end) {
    const uint8_t *bytes = take_bytes(cursor, end, D * sizeof(float));
    float *norm;
    if (!bytes) return NULL;
    norm = (float *)malloc(D * sizeof(float));
    if (!norm) return NULL;
    for (int i = 0; i < D; ++i) norm[i] = read_be_float(bytes + i * 4);
    return norm;
}

static int take_matrix(const uint8_t **cursor, const uint8_t *end,
                       Matrix *matrix, int rows, int cols) {
    size_t code_bytes, scale_bytes;
    if (rows % TILE_R || cols % TILE_C) return 0;
    matrix->rows = rows;
    matrix->cols = cols;
    matrix->row_tiles = rows / TILE_R;
    matrix->col_groups = cols / TILE_C;
    const uint8_t *exponent = take_bytes(cursor, end, 1);
    if (!exponent || *exponent > 30) return 0;
    matrix->scale_exp = *exponent;
    code_bytes = (size_t)rows * (size_t)cols / 2;
    scale_bytes = (size_t)matrix->row_tiles * (size_t)matrix->col_groups * 2;
    matrix->codes = take_bytes(cursor, end, code_bytes);
    matrix->scales = take_bytes(cursor, end, scale_bytes);
    return matrix->codes != NULL && matrix->scales != NULL;
}

static int parse_model(Model *model) {
    const uint8_t *cursor, *end;
    const uint8_t *h = model->blob;
    static const uint8_t magic[8] = {'T','6','4','M','O','N','1',0};
    if (model->blob_size < 64 || memcmp(h, magic, sizeof(magic)) != 0 ||
        read_be32(h + 8) != 1 || read_be32(h + 12) != LAYERS ||
        read_be32(h + 16) != VOCAB || read_be32(h + 20) != D ||
        read_be32(h + 24) != HEADS || read_be32(h + 28) != HEADS ||
        read_be32(h + 32) != FFN || read_be32(h + 36) != MAX_CTX ||
        read_be32(h + 40) != HD || read_be32(h + 44) != 1 ||
        read_be32(h + 56) != 1 || read_be32(h + 60) != MATRIX_COUNT) {
        fprintf(stderr, "unsupported Monad INT4 asset header\n");
        return 0;
    }
    model->eps = read_be_float(h + 48);
    model->rope_theta = read_be_float(h + 52);
    if (!(model->eps > 0.0f) || !(model->rope_theta > 0.0f)) return 0;
    cursor = h + 64;
    end = h + model->blob_size;
    if (!take_matrix(&cursor, end, &model->embedding, VOCAB, D)) return 0;
    for (int i = 0; i < LAYERS; ++i) {
        Layer *layer = &model->layers[i];
        layer->attn_norm = take_norm(&cursor, end);
        if (!layer->attn_norm) return 0;
        if (!take_matrix(&cursor, end, &layer->q, D, D) ||
            !take_matrix(&cursor, end, &layer->k, D, D) ||
            !take_matrix(&cursor, end, &layer->v, D, D) ||
            !take_matrix(&cursor, end, &layer->o, D, D)) return 0;
        layer->ffn_norm = take_norm(&cursor, end);
        if (!layer->ffn_norm) return 0;
        if (!take_matrix(&cursor, end, &layer->gate, FFN, D) ||
            !take_matrix(&cursor, end, &layer->up, FFN, D) ||
            !take_matrix(&cursor, end, &layer->down, D, FFN)) return 0;
    }
    model->final_norm = take_norm(&cursor, end);
    if (!model->final_norm || cursor != end) {
        fprintf(stderr, "invalid Monad INT4 asset payload size\n");
        return 0;
    }
    return 1;
}

static float scale_at(const Matrix *matrix, int row, int col_group) {
    size_t index = (size_t)col_group * (size_t)matrix->row_tiles +
                   (size_t)row / TILE_R;
    return ldexpf((float)read_be16(matrix->scales + index * 2) *
                  (1.0f / 32768.0f), matrix->scale_exp);
}

static int32_t round_even(float value) {
    float lower = floorf(value);
    float fraction = value - lower;
    int32_t base = (int32_t)lower;
    if (fraction < 0.5f) return base;
    if (fraction > 0.5f) return base + 1;
    return base % 2 == 0 ? base : base + 1;
}

static int64_t floor_div_pow2(int64_t value, unsigned shift) {
    int64_t divisor = INT64_C(1) << shift;
    int64_t quotient = value / divisor;
    int64_t remainder = value % divisor;
    return quotient - (remainder < 0 ? 1 : 0);
}

/* Match the runtime's signed-activation INT4 dot -> Q6 -> float epilogue. */
static int matvec(const Matrix *matrix, const float *x, float *y) {
    int16_t activation[FFN];
    float peak = 1.0e-8f;
    for (int col = 0; col < matrix->cols; ++col) {
        float magnitude = fabsf(x[col]);
        if (!isfinite(magnitude)) return 0;
        if (magnitude > peak) peak = magnitude;
    }
    volatile float activation_scale = peak / 8191.0f;
    volatile float inverse_scale = 1.0f / activation_scale;
    for (int col = 0; col < matrix->cols; ++col) {
        volatile float scaled = x[col] * inverse_scale;
        int32_t code = round_even(scaled);
        if (code > 8191) code = 8191;
        else if (code < -8191) code = -8191;
        activation[col] = (int16_t)code;
    }
    for (int tile = 0; tile < matrix->row_tiles; ++tile) {
        int64_t totals[TILE_R] = {0};
        for (int group = 0; group < matrix->col_groups; ++group) {
            for (int lane = 0; lane < TILE_R; ++lane) {
                int32_t dot = 0;
                for (int j = 0; j < TILE_C; ++j) {
                    size_t word_index = (((size_t)group * (size_t)matrix->row_tiles +
                                          (size_t)tile) * 16 + (size_t)(j / 4)) *
                                        TILE_R + (size_t)lane;
                    uint16_t word = read_be16(matrix->codes + word_index * 2);
                    int code = (int)((word >> ((j % 4) * 4)) & 15u) - 8;
                    dot += code * (int32_t)activation[group * TILE_C + j];
                }
                int64_t product = (int64_t)dot * read_be16(
                    matrix->scales + ((size_t)group * (size_t)matrix->row_tiles +
                                      (size_t)tile) * 2);
                int64_t scaled;
                if (matrix->scale_exp <= 9) {
                    scaled = floor_div_pow2(product, (unsigned)(9 - matrix->scale_exp));
                } else {
                    unsigned shift = (unsigned)(matrix->scale_exp - 9);
                    int64_t factor = INT64_C(1) << shift;
                    if (product > INT64_MAX / factor || product < INT64_MIN / factor)
                        return 0;
                    scaled = product * factor;
                }
                if ((scaled > 0 && totals[lane] > INT64_MAX - scaled) ||
                    (scaled < 0 && totals[lane] < INT64_MIN - scaled)) return 0;
                totals[lane] += scaled;
            }
        }
        for (int lane = 0; lane < TILE_R; ++lane) {
            if (totals[lane] < INT32_MIN || totals[lane] > INT32_MAX) return 0;
            volatile float epilogue = activation_scale / 64.0f;
            volatile float value = (float)(int32_t)totals[lane] * epilogue;
            y[tile * TILE_R + lane] = value == 0.0f ? 0.0f : value;
        }
    }
    return 1;
}

static void embedding_lookup(const Matrix *embedding, int token, float *x) {
    int tile = token / TILE_R;
    int lane = token % TILE_R;
    for (int group = 0; group < embedding->col_groups; ++group) {
        float scale = scale_at(embedding, token, group);
        for (int j = 0; j < 16; ++j) {
            size_t base = (((size_t)group * (size_t)embedding->row_tiles +
                            (size_t)tile) * 16 + (size_t)j) * TILE_R + (size_t)lane;
            uint16_t word = read_be16(embedding->codes + base * 2);
            for (int k = 0; k < 4; ++k) {
                int code = (int)((word >> (k * 4)) & 15u) - 8;
                x[group * TILE_C + j * 4 + k] = (float)code * scale;
            }
        }
    }
}

static void rms_norm(const float *x, const float *weight, float *out, float eps) {
    float sum = 0.0f;
    for (int i = 0; i < D; ++i) sum = sum + x[i] * x[i];
    float inverse = 1.0f / sqrtf(sum / (float)D + eps);
    for (int i = 0; i < D; ++i) out[i] = (x[i] * inverse) * weight[i];
}

static void rotate_half(float *x, const float *cosine, const float *sine) {
    for (int i = 0; i < HD / 2; ++i) {
        float first = x[i];
        float second = x[i + HD / 2];
        x[i] = first * cosine[i] - second * sine[i];
        x[i + HD / 2] = second * cosine[i] + first * sine[i];
    }
}

static int init_cache(Cache *cache, size_t positions, float theta, int quantized) {
    cache->positions = positions;
    cache->quantized = quantized;
    if (quantized) {
        size_t vectors = (size_t)LAYERS * positions * HEADS;
        size_t elements = vectors * HD;
        cache->keys_q8 = (int8_t *)calloc(elements, sizeof(int8_t));
        cache->values_q8 = (int8_t *)calloc(elements, sizeof(int8_t));
        cache->key_scales = (float *)calloc(vectors, sizeof(float));
        cache->value_scales = (float *)calloc(vectors, sizeof(float));
    } else {
        cache->keys = (float *)calloc((size_t)LAYERS * positions * D, sizeof(float));
        cache->values = (float *)calloc((size_t)LAYERS * positions * D, sizeof(float));
    }
    cache->cosines = (float *)malloc(positions * (HD / 2) * sizeof(float));
    cache->sines = (float *)malloc(positions * (HD / 2) * sizeof(float));
    if ((!quantized && (!cache->keys || !cache->values)) ||
        (quantized && (!cache->keys_q8 || !cache->values_q8 ||
                       !cache->key_scales || !cache->value_scales)) ||
        !cache->cosines || !cache->sines) return 0;
    for (int j = 0; j < HD / 2; ++j) {
        float inv = 1.0f / powf(theta, (float)(2 * j) / (float)HD);
        for (size_t p = 0; p < positions; ++p) {
            float angle = (float)p * inv;
            cache->cosines[p * (HD / 2) + (size_t)j] = cosf(angle);
            cache->sines[p * (HD / 2) + (size_t)j] = sinf(angle);
        }
    }
    return 1;
}

static size_t cache_vector_index(const Cache *cache, int layer, size_t position,
                                int head) {
    return (((size_t)layer * cache->positions + position) * HEADS + (size_t)head);
}

static int cache_store_vector(Cache *cache, int is_key, int layer, size_t position,
                              int head, const float *source) {
    size_t vector_index = cache_vector_index(cache, layer, position, head);
    if (!cache->quantized) {
        float *destination = (is_key ? cache->keys : cache->values) +
            vector_index * HD;
        memcpy(destination, source, HD * sizeof(float));
        return 1;
    }

    int8_t *destination = (is_key ? cache->keys_q8 : cache->values_q8) +
        vector_index * HD;
    float *scales = is_key ? cache->key_scales : cache->value_scales;
    float peak = 0.0f;
    for (int d = 0; d < HD; ++d) {
        float magnitude = fabsf(source[d]);
        if (!isfinite(magnitude)) return 0;
        if (magnitude > peak) peak = magnitude;
    }
    float scale = peak > 0.0f ? peak / 127.0f : 1.0f;
    float inverse_scale = peak > 0.0f ? 1.0f / scale : 0.0f;
    scales[vector_index] = scale;
    for (int d = 0; d < HD; ++d) {
        int32_t code = round_even(source[d] * inverse_scale);
        if (code > 127) code = 127;
        else if (code < -127) code = -127;
        destination[d] = (int8_t)code;
    }
    return 1;
}

static void cache_load_vector(const Cache *cache, int is_key, int layer,
                              size_t position, int head, float *destination) {
    size_t vector_index = cache_vector_index(cache, layer, position, head);
    if (!cache->quantized) {
        const float *source = (is_key ? cache->keys : cache->values) +
            vector_index * HD;
        memcpy(destination, source, HD * sizeof(float));
        return;
    }

    const int8_t *source = (is_key ? cache->keys_q8 : cache->values_q8) +
        vector_index * HD;
    float scale = (is_key ? cache->key_scales : cache->value_scales)[vector_index];
    for (int d = 0; d < HD; ++d) destination[d] = (float)source[d] * scale;
}

static int forward(Model *model, Cache *cache, int token, size_t position,
                   float *logits) {
    float x[D], normalized[D], q[D], k[D], v[D], attention[D], projected[D];
    float gate[FFN], up[FFN], down[D];
    float scores[MAX_CTX];
    if (position >= cache->positions || token < 0 || token >= VOCAB) return 0;
    embedding_lookup(&model->embedding, token, x);
    for (int layer_index = 0; layer_index < LAYERS; ++layer_index) {
        Layer *layer = &model->layers[layer_index];
        rms_norm(x, layer->attn_norm, normalized, model->eps);
        if (!matvec(&layer->q, normalized, q) ||
            !matvec(&layer->k, normalized, k) ||
            !matvec(&layer->v, normalized, v)) return 0;
        for (int head = 0; head < HEADS; ++head) {
            float *qh = q + head * HD;
            float *kh = k + head * HD;
            const float *cosine = cache->cosines + position * (HD / 2);
            const float *sine = cache->sines + position * (HD / 2);
            rotate_half(qh, cosine, sine);
            rotate_half(kh, cosine, sine);
            if (!cache_store_vector(cache, 1, layer_index, position, head, kh) ||
                !cache_store_vector(cache, 0, layer_index, position, head, v + head * HD))
                return 0;
            float max_score = -INFINITY;
            for (size_t past = 0; past <= position; ++past) {
                float kp[HD];
                cache_load_vector(cache, 1, layer_index, past, head, kp);
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) dot = dot + qh[d] * kp[d];
                scores[past] = dot * (1.0f / 8.0f);
                if (scores[past] > max_score) max_score = scores[past];
            }
            float denominator = 0.0f;
            float weighted[HD] = {0};
            for (size_t past = 0; past <= position; ++past) {
                float weight = expf(scores[past] - max_score);
                float vp[HD];
                cache_load_vector(cache, 0, layer_index, past, head, vp);
                denominator = denominator + weight;
                for (int d = 0; d < HD; ++d)
                    weighted[d] = weighted[d] + weight * vp[d];
            }
            for (int d = 0; d < HD; ++d)
                attention[head * HD + d] = weighted[d] / denominator;
        }
        if (!matvec(&layer->o, attention, projected)) return 0;
        for (int d = 0; d < D; ++d) x[d] = x[d] + projected[d];
        rms_norm(x, layer->ffn_norm, normalized, model->eps);
        if (!matvec(&layer->gate, normalized, gate) ||
            !matvec(&layer->up, normalized, up)) return 0;
        for (int d = 0; d < FFN; ++d)
            gate[d] = (gate[d] / (1.0f + expf(-gate[d]))) * up[d];
        if (!matvec(&layer->down, gate, down)) return 0;
        for (int d = 0; d < D; ++d) x[d] = x[d] + down[d];
    }
    rms_norm(x, model->final_norm, normalized, model->eps);
    return matvec(&model->embedding, normalized, logits);
}

static int read_prompt(const char *path, int **tokens_out, size_t *count_out) {
    FILE *file = fopen(path, "r");
    size_t count = 0, capacity = 32;
    int *tokens;
    if (!file) {
        fprintf(stderr, "%s: %s\n", path, strerror(errno));
        return 0;
    }
    tokens = (int *)malloc(capacity * sizeof(int));
    if (!tokens) {
        fclose(file);
        return 0;
    }
    for (;;) {
        int token;
        int result = fscanf(file, "%d", &token);
        if (result == EOF) break;
        if (result != 1 || token < 0 || token >= VOCAB) {
            fprintf(stderr, "%s: malformed or out-of-range token ID\n", path);
            free(tokens);
            fclose(file);
            return 0;
        }
        if (count == capacity) {
            int *next;
            capacity *= 2;
            next = (int *)realloc(tokens, capacity * sizeof(int));
            if (!next) {
                free(tokens);
                fclose(file);
                return 0;
            }
            tokens = next;
        }
        tokens[count++] = token;
    }
    fclose(file);
    *tokens_out = tokens;
    *count_out = count;
    return count > 0;
}

static uint32_t logits_crc32(const float *logits) {
    uint32_t crc = UINT32_MAX;
    for (int i = 0; i < VOCAB; ++i) {
        uint32_t bits;
        memcpy(&bits, logits + i, sizeof(bits));
        for (int byte = 0; byte < 4; ++byte) {
            crc ^= (bits >> (byte * 8)) & 0xffu;
            for (int bit = 0; bit < 8; ++bit)
                crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
        }
    }
    return ~crc;
}

static int argmax(const float *logits) {
    int best = 0;
    for (int i = 1; i < VOCAB; ++i)
        if (logits[i] > logits[best]) best = i;
    return best;
}

int main(int argc, char **argv) {
    Model model = {0};
    Cache cache = {0};
    int *prompt = NULL;
    size_t prompt_count = 0, steps = 128;
    float logits[VOCAB];
    int quantized_kv = 0;
    int saw_steps = 0;
    if (argc < 3 || argc > 5) {
        fprintf(stderr, "usage: %s MONAD_INT4.bin PROMPT_IDS.txt [tokens] [--kv-int8]\n", argv[0]);
        return 2;
    }
    for (int arg = 3; arg < argc; ++arg) {
        if (strcmp(argv[arg], "--kv-int8") == 0) {
            quantized_kv = 1;
        } else if (!saw_steps) {
            char *endptr = NULL;
            unsigned long parsed = strtoul(argv[arg], &endptr, 10);
            if (!endptr || *endptr || parsed == 0 || parsed > MAX_CTX) {
                fprintf(stderr, "invalid token count or option: %s\n", argv[arg]);
                return 2;
            }
            steps = (size_t)parsed;
            saw_steps = 1;
        } else {
            fprintf(stderr, "unexpected option: %s\n", argv[arg]);
            return 2;
        }
    }
    if (!load_blob(argv[1], &model) || !parse_model(&model) ||
        !read_prompt(argv[2], &prompt, &prompt_count) ||
        prompt_count + steps > MAX_CTX ||
        !init_cache(&cache, prompt_count + steps, model.rope_theta, quantized_kv)) {
        fprintf(stderr, "failed to initialize Monad sampler\n");
        return 1;
    }
    for (size_t i = 0; i < prompt_count; ++i) {
        if (!forward(&model, &cache, prompt[i], i, logits)) {
            fprintf(stderr, "prompt inference failed at %zu\n", i);
            return 1;
        }
    }
    for (size_t step = 0; step < steps; ++step) {
        int token = argmax(logits);
        uint32_t crc = logits_crc32(logits);
        printf("{\"step\":%zu,\"token_id\":%d,\"logit_crc32\":\"%08x\"}\n",
               step, token, crc);
        if (step + 1 < steps &&
            !forward(&model, &cache, token, prompt_count + step, logits)) {
            fprintf(stderr, "generation failed at %zu\n", step);
            return 1;
        }
    }
    free(prompt);
    free(cache.keys);
    free(cache.values);
    free(cache.keys_q8);
    free(cache.values_q8);
    free(cache.key_scales);
    free(cache.value_scales);
    free(cache.cosines);
    free(cache.sines);
    free(model.final_norm);
    for (int i = 0; i < LAYERS; ++i) {
        free(model.layers[i].attn_norm);
        free(model.layers[i].ffn_norm);
    }
    free(model.blob);
    return 0;
}
