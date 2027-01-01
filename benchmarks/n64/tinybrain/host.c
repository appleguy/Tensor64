/* Host entry for the same reader and forward path as the console ROM.
 * Text on stdout. Per-step diagnostics and token IDs on stderr. */
#include "tinybrain.h"
#ifdef TB_MODEL_CONFIG
#include TB_MODEL_PROMPT_HEADER
static const int tb_prompt[] = TB_MODEL_PROMPT;
enum { TB_PROMPT_COUNT = sizeof(tb_prompt) / sizeof(tb_prompt[0]) };
#else
#include "prompts.h"
#endif
#include "sectors.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FILE *model;
static unsigned long long bytes;
static unsigned calls;
static unsigned long long transfer_bytes;
static unsigned transfers;
enum { TEST_LBA = 2017 };

static int file_sectors(uint32_t lba, void *dst, uint32_t sectors) {
    if (lba < TEST_LBA || !sectors || (uintptr_t)dst % CACHE_LINE) return -1;
    uint64_t offset = (uint64_t)(lba - TEST_LBA) * SECTOR_BYTES;
    size_t size = (size_t)sectors * SECTOR_BYTES;
    if (offset >= TB_GGUF_BYTES || offset + size > TB_GGUF_BYTES + SECTOR_BYTES - 1)
        return -1;
    ++transfers;
    transfer_bytes += size;
#ifdef TB_SECTORS
    TB_SECTORS(sectors);
#endif
    if (offset + size > TB_GGUF_BYTES) {
        memset(dst, 0, size);
        size = TB_GGUF_BYTES - offset;
    }
    return fseek(model, (long)offset, SEEK_SET) || fread(dst, 1, size, model) != size;
}

static int read_card(uint32_t offset, void *dst, size_t count) {
    static struct tb_disk disk = {.read=file_sectors, .base=TEST_LBA, .bytes=TB_GGUF_BYTES};
    ++calls;
    bytes += count;
    return tb_disk_read(&disk, offset, dst, count);
}

static int read_file(uint32_t offset, void *dst, size_t count) {
    ++calls;
    bytes += count;
    return fseek(model, (long)offset, SEEK_SET) || fread(dst, 1, count, model) != count;
}

static int generate(const char *name, const int *prompt, int count, int limit, int serial) {
    tb_reset();
    bytes = transfer_bytes = 0;
    calls = transfers = 0;
    for (int i = 0; i < count; ++i)
        fprintf(stderr, "prompt %s %d %d\n", name, i, prompt[i]);
    if (serial)
        for (int i = 0; i + 1 < count; ++i)
            if (tb_prefill(prompt[i])) return -1;
    if (limit > tb_reply_budget(count)) limit = tb_reply_budget(count);
    int input = prompt[count - 1];
    for (int n = 0; n < limit; ++n) {
        int token = n || serial ? tb_step(input) : tb_prompt_step(prompt, count);
        if (token < 0) return -1;
        fprintf(stderr, "step %s %d %d %llu %u %llu %u\n", name, n, token,
                bytes, calls, transfer_bytes, transfers);
        if (TB_IS_STOP(token)) {
            putchar('\n');
            return 0;
        }
        char piece[96];
        int size = tb_piece(token, piece, sizeof(piece));
        if (size < 0 || fwrite(piece, 1, (size_t)size, stdout) != (size_t)size)
            return -1;
        fflush(stdout);
        input = token;
        bytes = transfer_bytes = 0;
        calls = transfers = 0;
    }
    fprintf(stderr, "limit %s %d\n", name, limit);
    putchar('\n');
    return 0;
}

int main(int argc, char **argv) {
#ifdef TB_MODEL_CONFIG
    const char *choice = argc > 2 ? argv[2] : "control";
    int limit = argc > 3 ? atoi(argv[3]) : TB_MODEL_REPLY_LIMIT;
    const int valid_prompt = !strcmp(choice, "control");
    const char *choices = "control";
#else
    const char *choice = argc > 2 ? argv[2] : "both";
    int limit = argc > 3 ? atoi(argv[3]) : TB_CONTEXT;
    int sky = !strcmp(choice, "sky") || !strcmp(choice, "both");
    int mirror = !strcmp(choice, "mirror") || !strcmp(choice, "both");
    const int valid_prompt = sky || mirror;
    const char *choices = "sky|mirror|both";
#endif
    int serial = argc == 5 && !strcmp(argv[4], "serial");
    if (argc < 2 || argc > 4 + serial || !valid_prompt || limit <= 0 || limit > TB_CONTEXT) {
        fprintf(stderr, "Usage: %s MODEL.gguf [%s] [1..%d] [serial]\n"
                        "Replies are capped at %d minus the formatted prompt length.\n",
                argv[0], choices, TB_CONTEXT, TB_CONTEXT);
        return 2;
    }
    model = fopen(argv[1], "rb");
    if (!model) { perror(argv[1]); return 1; }
    if (fseek(model, 0, SEEK_END) || ftell(model) != TB_GGUF_BYTES) {
        fprintf(stderr, "Expected %u-byte " TB_WEIGHT_LABEL " GGUF\n", TB_GGUF_BYTES);
        fclose(model);
        return 1;
    }
    int err = tb_init(serial ? read_file : read_card);
#ifdef TB_MODEL_CONFIG
    if (!err) err = generate("control", tb_prompt, TB_PROMPT_COUNT, limit, serial);
#else
    if (!err && sky) err = generate("sky", tb_prompt, TB_PROMPT_COUNT, limit, serial);
    if (!err && mirror) err = generate("mirror", tb_mirror, TB_MIRROR_COUNT, limit, serial);
#endif
    if (err) fprintf(stderr, "decoder failure: %s\n", tb_error());
    fclose(model);
    return err != 0;
}
