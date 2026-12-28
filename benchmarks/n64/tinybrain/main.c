#include <libdragon.h>
#include <stdio.h>
#include <unistd.h>

#include "tinybrain.h"
#include "prompts.h"
#include "sd_reader.h"

#ifndef TB_MODEL_PATH
#ifdef TB_V8
#define TB_MODEL_PATH "/T64/TB360V8.GGUF"
#else
#define TB_MODEL_PATH "/T64/TB360.GGUF"
#endif
#endif

enum { EXPANDED_MEMORY = 8 * 1024 * 1024 };
_Static_assert(TB_CONTEXT == 128, "N64 uses 128 total positions");
_Static_assert(TB_PROMPT_COUNT > 0 && TB_PROMPT_COUNT < TB_CONTEXT &&
               TB_MIRROR_COUNT > 0 && TB_MIRROR_COUNT < TB_CONTEXT,
               "Each formatted prompt must leave room for a reply");

static void idle(void)
{
    for (;;)
        wait_ms(20);
}

/* The heap break includes allocator slack. Sample outside the timed step. */
static void heap_sample(const char *stage)
{
    debugf("TB_HEAP,%s,base=0x%08x,brk=0x%08x\n", stage,
           (unsigned)(uintptr_t)HEAP_START_ADDR, (unsigned)(uintptr_t)sbrk(0));
}

static void fail(const char *stage, const char *detail)
{
    if (!detail)
        detail = "unknown error";
    printf("\n%s: %s\n", stage, detail);
    console_render();
    debugf("TB_ERROR,%s,%s\n", stage, detail);
    tb_sd_close();
    idle();
}

static void decoder_failed(const char *stage)
{
    const char *io = tb_sd_error();
    fail(stage, io ? io : tb_error());
}

static const char title[] = "TinyBrainBot 360M v6 Think (" TB_WEIGHT_LABEL ")";
static const char sky_question[] = "Why is the sky blue?";
static const char mirror_question[] =
    "Why does a bathroom mirror fog up after a hot shower? Explain it to a curious child.";

static int choose_prompt(int first)
{
    puts("\nA  Why is the sky blue?\nB  Why does a mirror fog up?");
    if (first) puts("\nStarting A in 5 seconds...");
    console_render();
    uint64_t start = get_ticks();
    do {
        wait_ms(20);
        joypad_poll();
        joypad_buttons_t buttons = joypad_get_buttons_pressed(JOYPAD_PORT_1);
        if (buttons.a) return 0;
        if (buttons.b) return 1;
    } while (!first || get_ticks() - start < TICKS_FROM_MS(5000));
    return 0;
}

static void generate(int mirror)
{
    const int *ids = mirror ? tb_mirror : tb_prompt;
    const int count = mirror ? TB_MIRROR_COUNT : TB_PROMPT_COUNT;
    const char *question = mirror ? mirror_question : sky_question;
    tb_reset();
    console_clear();
    printf("%s\n%s\n\nReading prompt and selected experts...\n", title, question);
    console_render();
    for (int i = 0; i < count; ++i)
        debugf("TB_PROMPT,%d,%d\n", i, ids[i]);

    int token = -1;
    unsigned generated = 0;
    const char *stop = "token limit";
    const unsigned limit = tb_reply_budget(count);
    debugf("TB_BUDGET,prompt=%d,reply=%u\n", count, limit);
    for (; generated < limit; ++generated) {
        uint64_t start = get_ticks();
        token = generated ? tb_step(token) : tb_prompt_step(ids, count);
        uint64_t ticks = get_ticks() - start;
        if (token < 0)
            decoder_failed("Decode");
        debugf("TB_TOKEN,%u,%d,%llu\n", generated, token, (unsigned long long)ticks);
        if (!generated) {
            heap_sample("first");
            console_clear();
            printf("%s\n%s\n\n", title, question);
        }
        if (TB_IS_STOP(token)) {
            stop = "end of reply";
            break;
        }
        char piece[128];
        int bytes = tb_piece(token, piece, sizeof(piece));
        if (bytes < 0 || (size_t)bytes > sizeof(piece))
            decoder_failed("Token text");
        /* Pieces include any model-emitted reasoning tags. */
        fwrite(piece, 1, (size_t)bytes, stdout);
        console_render();
    }
    printf("\n\n[%u tokens, %s]\n", generated, stop);
    console_render();
    debugf("TB_DONE,%u,%s\n", generated, stop);
    heap_sample("done");
}

int main(void)
{
    console_init();
    console_set_render_mode(RENDER_MANUAL);
    debug_init(DEBUG_FEATURE_LOG_EMU | DEBUG_FEATURE_LOG_USB);
    printf("%s\nOpening SD:%s\n", title, TB_MODEL_PATH);
    console_render();
    debugf("TB_ROM,context=%d,prompts=%d/%d,bytes=%u\n",
           TB_CONTEXT, TB_PROMPT_COUNT, TB_MIRROR_COUNT, (unsigned)TB_GGUF_BYTES);
#ifdef TB_HEAD_CACHE
    debugf("TB_CACHE,head=220..249,after_prompt=214..219\n");
#endif
    if (get_memory_size() < EXPANDED_MEMORY)
        fail("Memory", "An Expansion Pak is required");
    heap_sample("boot");
    if (tb_sd_open(TB_MODEL_PATH, TB_GGUF_BYTES) != 0)
        fail("SD", tb_sd_error());
    puts("Reading model metadata...");
    console_render();
    if (tb_init(tb_sd_read_at) != 0)
        decoder_failed("Model init");
    joypad_init();
    heap_sample("ready");
    generate(choose_prompt(1));
    for (;;)
        generate(choose_prompt(0));
}
