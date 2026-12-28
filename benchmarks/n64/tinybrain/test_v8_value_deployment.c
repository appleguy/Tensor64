/* Appended to the actual TinyBrain V8 and vocabulary translation units. */
enum { TEST_ROWS = 3, EMBED_BYTES = D / 256 * 210, V_BYTES = 4 * TB_V8_V_BYTES };
static uint8_t meta[DATA], last_byte, embedding[TEST_ROWS][EMBED_BYTES], norm_bytes[D * 4];
static uint8_t tensors[2][V_BYTES];
static const uint8_t *value_bytes;
static uint32_t ids[TEST_ROWS], value_at;
static int test_layer, value_reads;
static float expected[TEST_ROWS][KV];

static int read_exact(void *dst, size_t bytes)
{
    return fread(dst, 1, bytes, stdin) != bytes;
}

static int read_fixture(uint32_t offset, void *dst, size_t bytes)
{
    if (offset == TB_GGUF_BYTES - 1 && bytes == 1) {
        *(uint8_t *)dst = last_byte;
        return 0;
    }
    if (offset <= sizeof meta && bytes <= sizeof meta - offset) {
        memcpy(dst, meta + offset, bytes);
        return 0;
    }
    const struct layer *l = &layers[test_layer];
    if (offset == l->attn_norm && bytes == sizeof norm_bytes) {
        memcpy(dst, norm_bytes, bytes);
        return 0;
    }
    for (int t = 0; t < TEST_ROWS; ++t)
        if (bytes == EMBED_BYTES && offset == table + ids[t] * EMBED_BYTES) {
            memcpy(dst, embedding[t], bytes);
            return 0;
        }
    const uint32_t first = value_at / SECTOR * SECTOR;
    if (offset >= first && offset < value_at + V_BYTES) {
        if ((value_reads == 0 && (offset != first || bytes != BAND + SECTOR)) ||
            (value_reads == 1 && (offset != first + BAND + SECTOR || bytes != BAND)) ||
            value_reads > 1)
            return -1;
        ++value_reads;
        memset(dst, 0, bytes);
        const uint32_t lo = offset < value_at ? value_at : offset;
        const uint32_t hi = offset + bytes > value_at + V_BYTES ?
                            value_at + V_BYTES : offset + bytes;
        memcpy((uint8_t *)dst + lo - offset, value_bytes + lo - value_at, hi - lo);
        return 0;
    }
    if (offset >= l->k / SECTOR * SECTOR &&
        offset + bytes <= (l->k + row_size(BODY_TYPE, D) * KV + SECTOR - 1) / SECTOR * SECTOR) {
        memset(dst, 0, bytes);
        return 0;
    }
    return -1;
}

static int check_layer(int count)
{
    for (int layout = 0; layout < 2; ++layout) {
        memcpy(meta, layout ? "V8S1" : "GGUF", 4);
        value_bytes = tensors[layout];
        if (tb_init(read_fixture) || value_stripe32 != layout || layers[test_layer].v != value_at)
            return 1;
        for (int t = 0; t < count; ++t)
            if (embed(ids[t], tile[t].residual))
                return 2;
        position = TB_CONTEXT - count;
        value_reads = 0;
        if (attention_rows(test_layer, count, count) || value_reads != 2)
            return 3;
        for (int t = 0; t < count; ++t) {
            if (!layout)
                memcpy(expected[t], tile[t].attn.v, sizeof expected[t]);
            if (memcmp(expected[t], tile[t].attn.v, sizeof expected[t]))
                return 4;
            for (int i = 0; i < KV; ++i)
                if (!isfinite(expected[t][i]) ||
                    values[test_layer][i / DIM][position + t][i % DIM] != to_half(expected[t][i]))
                    return 5;
        }
    }
    return 0;
}

static int check_records(void)
{
    for (unsigned band = 0; band < V_BYTES; band += TB_V8_V_BYTES) {
        unsigned at = band;
        for (unsigned s = 0; s < TB_V8_V_ROWS; s += TB_V8_V_STRIPE)
            for (unsigned g = 0; g < TB_V8_V_GROUPS; ++g)
                for (unsigned r = s; r < s + TB_V8_V_STRIPE; ++r, at += TB_V8_V_BLOCK)
                    if (memcmp(tensors[1] + at,
                               tensors[0] + band + (r * TB_V8_V_GROUPS + g) * TB_V8_V_BLOCK,
                               TB_V8_V_BLOCK))
                        return -1;
    }
    return 0;
}

int main(void)
{
    uint8_t words[TEST_ROWS * 4];
    if (read_exact(meta, sizeof meta) || memcmp(meta, "V8S1", 4) ||
        read_exact(&last_byte, 1) || read_exact(words, sizeof words) ||
        read_exact(embedding, sizeof embedding) || read_exact(norm_bytes, sizeof norm_bytes))
        return 1;
    for (int t = 0; t < TEST_ROWS; ++t) {
        ids[t] = u32(words + 4 * t);
        if (ids[t] >= TB_VOCAB) return 2;
    }
    if (tb_init(read_fixture) || !value_stripe32) return 3;
    memcpy(meta, "V8S2", 4);
    if (tb_init(read_fixture) == 0 || value_stripe32 || initialized) return 4;
    memcpy(meta, "V8S1", 4);
    meta[DIRECTORY] ^= 1;
    if (tb_init(read_fixture) == 0 || value_stripe32 || initialized) return 5;
    meta[DIRECTORY] ^= 1;
    for (int fixture = 0; fixture <= LAYERS; ++fixture) {
        test_layer = fixture % LAYERS;
        if (read_exact(words, 4) || read_exact(tensors, sizeof tensors) || check_records())
            return 6;
        value_at = u32(words);
        int code = check_layer(3);
        if (!code && fixture == LAYERS) code = check_layer(2);
        if (!code && fixture == LAYERS) code = check_layer(1);
        if (code) {
            fprintf(stderr, "V8 value parity fixture %d: %d (%s)\n", fixture, code, tb_error());
            return 7;
        }
    }
    if (getchar() != EOF || ferror(stdin)) return 8;
    printf("{\"real_output_words\":%d,\"synthetic_output_words\":%d,\"negative_headers\":2,"
           "\"projection_reads\":%d}\n", LAYERS * TEST_ROWS * KV, (3 + 2 + 1) * KV,
           (LAYERS + 3) * 4);
    return 0;
}
