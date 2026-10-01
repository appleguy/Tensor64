#include <libdragon.h>

#include <errno.h>
#include <fenv.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

#include "model_decoder.h"

void t64_host_set_pack_path(const char *path);

static int read_ids(const char *path, uint16_t *ids, uint32_t capacity,
    uint32_t *count)
{
    FILE *stream = fopen(path, "r");
    if (!stream)
        return -1;
    uint32_t used = 0;
    unsigned value;
    while (fscanf(stream, "%u", &value) == 1) {
        if (used >= capacity || value >= 8192u) {
            fclose(stream);
            return -1;
        }
        ids[used++] = (uint16_t)value;
    }
    int failed = ferror(stream) || used == 0;
    fclose(stream);
    if (failed)
        return -1;
    *count = used;
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage: %s PACK GENERATED_IDS TRACE_END\n", argv[0]);
        return 2;
    }
    char *end = NULL;
    errno = 0;
    unsigned long trace_end = strtoul(argv[3], &end, 10);
    if (errno || !end || *end || trace_end >= 128u) {
        fprintf(stderr, "invalid trace end: %s\n", argv[3]);
        return 2;
    }
    uint16_t generated_ids[128];
    uint32_t generated_count = 0;
    if (read_ids(argv[2], generated_ids, 128u, &generated_count) != 0) {
        fprintf(stderr, "could not read generated token IDs from %s\n", argv[2]);
        return 2;
    }

    uint64_t fpcr = 0;
#if defined(__aarch64__) || defined(__arm64__)
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
#endif
    debugf("T64HOST,FP_ENV,round_mode=%d,round_to_nearest=%u,"
        "fpcr=0x%016" PRIx64 ",flush_to_zero=%u\n", fegetround(),
        (unsigned)(fegetround() == FE_TONEAREST), fpcr,
        (unsigned)((fpcr >> 24) & 1u));

    t64_host_set_pack_path(argv[1]);
    model_runtime_t runtime;
    if (!benchmark_model_residency(&runtime)) {
        fprintf(stderr, "native host failed to load model pack\n");
        return 1;
    }
    if (runtime.variant != MODEL_VARIANT_DENSE_GQA) {
        fprintf(stderr, "expected dense-GQA pack, got variant %u\n",
            runtime.variant);
        model_runtime_release(&runtime);
        return 1;
    }

    bool ok = t64_model_native_trace(&runtime, generated_ids, generated_count,
        (uint32_t)trace_end);
    model_decoder_release();
    model_runtime_release(&runtime);
    return ok ? 0 : 1;
}
