/* The verifier streams the accepted TinyBrain reader before this test. */
enum { V_INPUTS = 3, EMBED_BYTES = D / 256 * 210, BANDS_PER_V = KV / TB_V8_V_ROWS };
_Static_assert(D == TB_V8_V_COLS && KV == 256, "unexpected V8 geometry");

static uint8_t metadata[DATA], embedding_input[V_INPUTS][EMBED_BYTES], norm_input[D * 4];
static uint8_t final_byte;
static unsigned input_id[V_INPUTS];
static uint8_t native_band[TB_V8_V_BYTES], stripe_band[TB_V8_V_BYTES];
static float lut[256];

static int read_metadata(uint32_t offset, void *dst, size_t size)
{
    if (offset == TB_GGUF_BYTES - 1 && size == 1) {
        *(uint8_t *)dst = final_byte;
        return 0;
    }
    if (offset > sizeof metadata || size > sizeof metadata - offset)
        return -1;
    memcpy(dst, metadata + offset, size);
    return 0;
}

static int read_inputs(uint32_t offset, void *dst, size_t size)
{
    if (size == sizeof norm_input && offset == layers[0].attn_norm) {
        memcpy(dst, norm_input, size);
        return 0;
    }
    if (size != EMBED_BYTES || offset < table || (offset - table) % EMBED_BYTES)
        return -1;
    unsigned row = (offset - table) / EMBED_BYTES;
    for (unsigned t = 0; t < V_INPUTS; ++t) {
        if (row != input_id[t])
            continue;
        memcpy(dst, embedding_input[t], size);
        return 0;
    }
    return -1;
}

static int read_exact(void *dst, size_t size)
{
    return fread(dst, 1, size, stdin) != size;
}

static int verify_band(void)
{
    unsigned k = 0;
    for (unsigned s = 0; s < TB_V8_V_ROWS; s += TB_V8_V_STRIPE)
        for (unsigned g = 0; g < TB_V8_V_GROUPS; ++g)
            for (unsigned r = s; r < s + TB_V8_V_STRIPE; ++r, ++k)
                if (memcmp(stripe_band + k * TB_V8_V_BLOCK,
                           native_band + (r * TB_V8_V_GROUPS + g) * TB_V8_V_BLOCK,
                           TB_V8_V_BLOCK))
                    return 1;

    struct guarded {
        uint32_t before;
        float values[TB_V8_V_ROWS];
        uint32_t after;
    } out[V_INPUTS];
    memset(out, 0xa5, sizeof out);
    tb_v8_value_two(stripe_band, lut, tile[0].x, tile[1].x, out[0].values, out[1].values);
    tb_v8_value_one(stripe_band, lut, tile[2].x, out[2].values);
    for (unsigned t = 0; t < V_INPUTS; ++t) {
        if (out[t].before != 0xa5a5a5a5u || out[t].after != 0xa5a5a5a5u)
            return 2;
        for (unsigned r = 0; r < TB_V8_V_ROWS; ++r) {
            const uint8_t *w = native_band + r * TB_V8_V_GROUPS * TB_V8_V_BLOCK;
            float ref = dot(w, tile[t].x, D);
            if (!isfinite(ref) || bits_of(ref) != bits_of(out[t].values[r]))
                return 3;
        }
    }
    return 0;
}

int main(int argc, char **argv)
{
    const int real = argc == 2 && strcmp(argv[1], "real") == 0;
    if (argc != 1 && !real)
        return 1;
    if (real) {
        uint8_t ids[V_INPUTS * 4];
        if (read_exact(metadata, sizeof metadata) ||
            read_exact(&final_byte, 1) || read_exact(ids, sizeof ids) ||
            read_exact(embedding_input, sizeof embedding_input) ||
            read_exact(norm_input, sizeof norm_input))
            return 2;
        reader = read_metadata;
        if (bind_model()) {
            fprintf(stderr, "native V8 bind: %s\n", tb_error());
            return 3;
        }
        reader = read_inputs;
        for (unsigned t = 0; t < V_INPUTS; ++t) {
            input_id[t] = u32(ids + t * 4);
            if (input_id[t] >= TB_VOCAB || embed(input_id[t], tile[t].residual))
                return 4;
        }
        if (norm(layers[0].attn_norm, V_INPUTS) ||
            !memcmp(tile[0].x, tile[1].x, sizeof tile[0].x) ||
            !memcmp(tile[1].x, tile[2].x, sizeof tile[0].x) ||
            !memcmp(tile[0].x, tile[2].x, sizeof tile[0].x))
            return 5;
    } else {
        for (unsigned t = 0; t < V_INPUTS; ++t) {
            for (unsigned i = 0; i < D; ++i)
                tile[t].x[i] = ((int)((i * (71 + t * 4)) % 1531) - 765) * 0x1p-8f;
            tile[t].x[t] = -0.0f;
        }
    }
    const unsigned bands = real ? LAYERS * BANDS_PER_V : 1;
    tb_v8_value_lut(lut);
    for (unsigned i = 0; i < bands; ++i) {
        uint8_t address[4];
        if (read_exact(address, sizeof address) ||
            read_exact(native_band, sizeof native_band) || read_exact(stripe_band, sizeof stripe_band))
            return 6;
        if (real && u32(address) != layers[i/BANDS_PER_V].v + i%BANDS_PER_V * TB_V8_V_BYTES)
            return 7;
        const int error = verify_band();
        if (error) {
            fprintf(stderr, "band %u: parity error %d\n", i, error);
            return 8;
        }
    }
    if (getchar() != EOF || ferror(stdin))
        return 9;
    printf("{\"bands\":%u,\"blocks\":%u,\"output_words\":%u,\"paired_words\":%u,"
           "\"odd_words\":%u,\"address_matches\":%u}\n",
           bands, bands * TB_V8_V_ROWS * TB_V8_V_GROUPS, bands * TB_V8_V_ROWS * V_INPUTS,
           bands * TB_V8_V_ROWS * 2, bands * TB_V8_V_ROWS, real ? bands : 0);
    return 0;
}
