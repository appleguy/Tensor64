/* Host-only adapter for the trained sustained replay's CPU backend.
 * The model loads exactly the same logical Engram rows for the live history,
 * but there is no PI/SD hardware scheduler or N64 code execution here. */
#include "visitor_backend.h"
#include "visitor_cart_encode.h"
#include "visitor_controls.h"

static visitor_cart oracle_cart;
static const uint8_t *oracle_blob;
static size_t oracle_bytes;
static uint8_t oracle_piece[128];

typedef struct {
    e_model *model;
    e_backend *backend;
} oracle_driver;

static int oracle_read(void *opaque, uint32_t off, void *dst, size_t bytes) {
    (void)opaque;
    if (off > oracle_bytes || bytes > oracle_bytes - off) return 0;
    memcpy(dst, oracle_blob + off, bytes);
    return 1;
}
static unsigned oracle_encode(const uint8_t *text, size_t n, unsigned *out, unsigned cap) {
    return visitor_cart_encode(&oracle_cart, text, n, out, cap);
}
static size_t oracle_token(uint32_t id, const uint8_t **piece) {
    size_t length = 0;
    *piece = NULL;
    if (visitor_cart_piece(&oracle_cart, id, oracle_piece, sizeof oracle_piece, &length))
        *piece = oracle_piece;
    return length;
}
static bool oracle_reset(void *opaque) {
    (void)opaque;
    e_state_reset(g_state);
    return true;
}
static void oracle_cancel(void *opaque) { (void)opaque; }
static bool oracle_step(void *opaque, const unsigned *history, unsigned pos, bool logits,
                        const int32_t **q6) {
    oracle_driver *driver = opaque;
    if (pos >= E_CTX || g_state->pos != pos || history[pos] >= E_VOCAB) return false;
    unsigned id = history[pos];
    sustained_ids[2 * pos] = (uint8_t)(id >> 8);
    sustained_ids[2 * pos + 1] = (uint8_t)id;
    if (!sustained_load_rows(pos)) return false;
    g_tok_pass = 0; g_timed = 0; memset(g_crc, 0, sizeof g_crc); g_rewritten = 0;
    if (e_step(driver->model, g_state, driver->backend, id, logits) < 0) return false;
    if (logits) {
        *q6 = g_state->q6;
        if (fwrite(*q6, sizeof(**q6), E_VOCAB, stderr) != E_VOCAB) return false;
        printf("L %u %u %08x\n", pos, id, e_crc32_be_floats(g_state->logits, E_VOCAB));
    }
    return true;
}
static bool oracle_run(e_model *model, e_backend *backend, const uint8_t *prompt,
                       size_t prompt_n, const char *cart_path, unsigned cap) {
    _Static_assert((unsigned)VISITOR_VOCAB == E_VOCAB, "oracle/model vocabulary mismatch");
    oracle_blob = read_file(cart_path, &oracle_bytes);
    if (!oracle_blob || oracle_bytes > UINT32_MAX ||
        !visitor_cart_init(&oracle_cart, oracle_read, NULL, (uint32_t)oracle_bytes) ||
        oracle_cart.count != E_VOCAB || visitor_cart_base_extent(&oracle_cart) != oracle_bytes)
        return false;
    oracle_driver context = {model, backend};
    const visitor_driver driver = {oracle_reset, oracle_step, oracle_cancel, oracle_token, &context};
    visitor_backend visitor = {0};
    if (!visitor_backend_begin(&visitor, &driver, &visitor_bound_controls, oracle_encode,
                               NULL, 0, prompt, prompt_n, cap)) return false;
    printf("P");
    for (unsigned i = 0; i < visitor.prompt_count; ++i) printf(" %u", visitor.history[i]);
    printf("\n");
    unsigned id;
    char piece[VISITOR_PIECE_MAX];
    for (unsigned step = 0; step <= E_CTX + 1; ++step) {
        int result = visitor_backend_next(&visitor, &id, piece);
        if (result < 0) return false;
        if (result == 1 || result == 2) printf("T %u\n", id);
        if (result >= 2) {
            printf("D %s\n", result == 2 ? "EOS" : "CAP");
            visitor_backend_cancel(&visitor);
            free((void *)oracle_blob);
            return true;
        }
    }
    return false;
}
