/* Private-asset integration check for the trained T64MON1 dense-Llama pack.
 * Compile with the Monad geometry and pass monad57m-int4.bin as argv[1]. */
#include "e2e_core.c"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    assert(argc == 2);
    FILE *file = fopen(argv[1], "rb");
    assert(file && fseek(file, 0, SEEK_END) == 0);
    long length = ftell(file);
    assert(length > 64 && fseek(file, 0, SEEK_SET) == 0);
    uint8_t *blob = malloc((size_t)length);
    e_model *model = malloc(sizeof(*model));
    assert(blob && model && fread(blob, 1, (size_t)length, file) == (size_t)length);
    assert(fclose(file) == 0);
    memset(model, 0xa5, sizeof(*model));
    assert(e_model_load(model, blob, (size_t)length));
    assert(model->rms_norm_eps == 1.0e-5f);
    assert(model->emb.rows == 8192 && model->emb.cols == 256);
    assert(model->w[63][M_WQ].rows == 256 && model->w[63][M_WQ].cols == 256);
    assert(model->w[63][M_WG].rows == 768 && model->w[63][M_WD].cols == 768);
    assert(model->rope_cos[0][0] == 1.0f && model->rope_sin[0][0] == 0.0f);
    for (unsigned i = 0; i < E_STEPS * E_D; ++i) assert(((float *)model->step_embed)[i] == 0.0f);
    unsigned exponent_histogram[2] = {0, 0};
    for (unsigned l = 0; l < E_LAYERS; ++l)
        for (unsigned k = 0; k < E_NMAT; ++k) {
            unsigned e = model->w[l][k].scale_exp;
            assert(e < 2);
            ++exponent_histogram[e];
        }
    ++exponent_histogram[model->emb.scale_exp];
    assert(exponent_histogram[0] == 443 && exponent_histogram[1] == 6);
    printf("T64MON1 load: %ld B, %u layers, eps=%.8g, exp0=%u exp1=%u\n",
           length, E_LAYERS, model->rms_norm_eps,
           exponent_histogram[0], exponent_histogram[1]);
    free(model);
    free(blob);
    return 0;
}
