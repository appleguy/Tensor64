#include "g3_input_row.h"
static uint8_t *g3_rows, *g3_head;
static bool g3_host_row(void *ctx, unsigned token, float *out) {
    (void)ctx;
    if (!g3_rows || token >= E_VOCAB) return false;
    g3_input_decode(g3_rows + (size_t)token * G3_INPUT_ROW_BYTES, out);
    return true;
}
static bool g3_host_setup(e_model *m) {
    const char *dir = getenv("T64_G3_ASSETS");
    char path[4096]; size_t n;
    if (!dir || snprintf(path, sizeof path, "%s/g3_rows.bin", dir) >= (int)sizeof path) return false;
    g3_rows = read_file(path, &n);
    if (!g3_rows || n != E_VOCAB * G3_INPUT_ROW_BYTES) return false;
    if (snprintf(path, sizeof path, "%s/z3_head.bin", dir) >= (int)sizeof path) return false;
    g3_head = read_file(path, &n);
    if (!g3_head || n != 32768 + 256 + 1048576 + 8192) return false;
    m->g3_head_a = (e_mat){128, 512, g3_head, g3_head + 32768};
    m->g3_head_b = (e_mat){E_VOCAB, 128, g3_head + 33024, g3_head + 1081600};
    m->g3_read_input = g3_host_row; m->g3_input_ctx = NULL;
    return true;
}
