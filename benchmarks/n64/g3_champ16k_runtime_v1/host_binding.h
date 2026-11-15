#include "g3_input_row.h"
#if G3_TRAINED_ROUTER
#include "../e2e_decoder_v1/g3_trained_router.h"
static uint8_t *g3_router_blob;
enum { G3_ROUTER_FLOATS = 2*E_D + E_LAYERS*X5V6_MOE_E*E_D,
       G3_ROUTER_BYTES = 4*G3_ROUTER_FLOATS };
static void g3_router_native(uint8_t *p) {
    for (size_t i=0; i<G3_ROUTER_FLOATS; ++i) {
        uint8_t *b=p+4*i;
        uint32_t x=((uint32_t)b[0]<<24)|((uint32_t)b[1]<<16)|((uint32_t)b[2]<<8)|b[3];
        memcpy(b,&x,4);
    }
}
#endif
static uint8_t *g3_rows, *g3_head;
static bool g3_host_row(void *ctx, unsigned token, float *out) {
    (void)ctx;
    if (!g3_rows || token >= E_VOCAB) return false;
    g3_input_decode(g3_rows + (size_t)token * G3_INPUT_ROW_BYTES, out);
    return true;
}
enum { G3_HEAD_AC = 128 * G3_INPUT_DIM / 2, G3_HEAD_AS = 128 * G3_INPUT_DIM / 256 };
static bool g3_host_setup(e_model *m) {
    const char *dir = getenv("T64_G3_ASSETS");
    char path[4096]; size_t n;
    if (!dir || snprintf(path, sizeof path, "%s/g3_rows.bin", dir) >= (int)sizeof path) return false;
    g3_rows = read_file(path, &n);
    if (!g3_rows || n != E_VOCAB * G3_INPUT_ROW_BYTES) return false;
    if (snprintf(path, sizeof path, "%s/z3_head.bin", dir) >= (int)sizeof path) return false;
    g3_head = read_file(path, &n);
    if (!g3_head || n != G3_HEAD_AC + G3_HEAD_AS + E_VOCAB * 64 + E_VOCAB / 2) return false;
    m->g3_head_a = (e_mat){128, G3_INPUT_DIM, g3_head, g3_head + G3_HEAD_AC};
    m->g3_head_b = (e_mat){E_VOCAB, 128, g3_head + G3_HEAD_AC + G3_HEAD_AS, g3_head + G3_HEAD_AC + G3_HEAD_AS + E_VOCAB * 64};
    m->g3_read_input = g3_host_row; m->g3_input_ctx = NULL;
#if G3_TRAINED_ROUTER
    if (snprintf(path,sizeof path,"%s/g3_router.bin",dir) >= (int)sizeof path) return false;
    g3_router_blob=read_file(path,&n);
    if (!g3_router_blob || n != G3_ROUTER_BYTES) return false;
    g3_router_native(g3_router_blob); m->g3_router_asset=(const float *)g3_router_blob;
#endif
    return true;
}
