#include <libdragon.h>
#include <stdio.h>
#include <unistd.h>
#if defined(TB_DEFER_REPORTS) || defined(TB_INCREMENTAL_REPLY)
#include <stdlib.h>
#include <string.h>
#endif

#ifdef TB_Q8_PIPELINE
#include <malloc.h>
#endif

#include "tinybrain.h"
#include "sd_reader.h"
#ifdef TB_INCREMENTAL_REPLY
#include "reply_display.h"
#endif
#ifdef TB_MODEL_RSP_Q8_BANDS
#include "../v6_value_rsp/q8_band.h"
#endif
#ifdef TB_MODEL_RSP_Q8_MATRIX
#include "../v6_value_rsp/q8_matrix_guest.h"
#endif
#ifdef TB_MODEL_RSP_Q8_SCAN
#include "../v6_value_rsp/q8_word_scan.h"
#endif

#ifdef TB_MODEL_CONFIG
#include "../sc64aux.h"
#include TB_MODEL_PROMPT_HEADER
static const int tb_prompt[] = TB_MODEL_PROMPT;
enum { TB_PROMPT_COUNT = sizeof(tb_prompt) / sizeof(tb_prompt[0]), TB_MIRROR_COUNT = 0 };
_Static_assert(TB_MODEL_REPLY_LIMIT > 0 &&
               TB_MODEL_REPLY_LIMIT <= TB_CONTEXT - TB_PROMPT_COUNT, "scalar reply budget");
#else
#include "prompts.h"
#endif

#ifndef TB_MODEL_PATH
#ifdef TB_V8
#define TB_MODEL_PATH "/T64/TB360V8.GGUF"
#else
#define TB_MODEL_PATH "/T64/TB360.GGUF"
#endif
#endif

enum { EXPANDED_MEMORY = 8 * 1024 * 1024 };
_Static_assert(TB_CONTEXT == 128, "N64 uses 128 total positions");
_Static_assert(TB_PROMPT_COUNT > 0 && TB_PROMPT_COUNT < TB_CONTEXT, "formatted prompt");
#ifndef TB_MODEL_CONFIG
_Static_assert(
               TB_MIRROR_COUNT > 0 && TB_MIRROR_COUNT < TB_CONTEXT,
               "mirror prompt must leave room for a reply");
#endif

#ifdef TB_DEFER_REPORTS
static FILE *report_output;
static char *reply_reports;
static size_t reply_report_bytes;

static bool begin_reply_reports(void)
{
    FILE *stream = open_memstream(&reply_reports, &reply_report_bytes);
    if (!stream)
        return false;
    report_output = stderr;
    stderr = stream;
    return true;
}

static bool end_reply_reports(void)
{
    if (!report_output)
        return true;
    FILE *stream = stderr;
    stderr = report_output;
    report_output = NULL;
    const bool complete = !ferror(stream) && fflush(stream) == 0;
    const bool closed = fclose(stream) == 0;
    const char *line = reply_reports;
    size_t left = reply_report_bytes;
    bool sent = true;
    while (left && sent) {
        const char *newline = memchr(line, '\n', left);
        const size_t bytes = newline ? (size_t)(newline - line) + 1u : left;
        sent = fwrite(line, 1, bytes, stderr) == bytes;
        left -= bytes;
        line += bytes;
    }
    free(reply_reports);
    reply_reports = NULL;
    reply_report_bytes = 0;
    return complete && closed && sent;
}
#endif

#ifdef TB_MODEL_CONFIG

static _Noreturn void finish(uint64_t ticks, int ok)
{
#ifdef TB_Q8_PIPELINE
    if (ok) {
        /* Test the same contiguous allocation C would need, with the
         * framebuffer and the deferred report buffer still live. */
        enum { landing_bytes = 69632 };
        static const unsigned depths[] = {12, 4};
        const unsigned free_bytes = (unsigned)mallinfo().fordblks;
        unsigned tested = 0;
        for (unsigned i = 0; i < sizeof depths / sizeof depths[0]; ++i) {
            void *room = memalign(64, depths[i] * landing_bytes);
            if (room) {
                free(room);
                tested = depths[i];
                break;
            }
        }
        debugf("TB_LANDING_ROOM,ram=%u,heap_free=%u,contiguous_landings=%u\n",
               (unsigned)get_memory_size(), free_bytes, tested);
    }
#endif
    tb_sd_close();
    /* libcart locks the SC64 registers on close. Restore AUX and USB access
       without reopening the card or filesystem. */
    sc64aux_init(NULL);
    set_CART_interrupt(0);
#ifdef TB_DEFER_REPORTS
    if (!end_reply_reports())
        ok = 0;
#endif
    tb_sd_log_io();
    debugf("TB_PI_HANDOFF,resets=%u\n", tb_sd_pi_handoff_resets());
    debugf("TB_SCALAR_END,ticks=%llu,release=1,ok=%d\n", (unsigned long long)ticks, ok);
    for (;;) {
        sc64aux_poll();
        wait_ms(1);
    }
}
#else
static _Noreturn void idle(void)
{
    for (;;)
        wait_ms(20);
}
#endif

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
#ifdef TB_INCREMENTAL_REPLY
    tb_reply_display_restore_console();
#endif
    printf("\n%s: %s\n", stage, detail);
    console_render();
    debugf("TB_ERROR,%s,%s\n", stage, detail);
#ifdef TB_MODEL_CONFIG
    finish(0, 0);
#else
    tb_sd_close();
#ifdef TB_DEFER_REPORTS
    end_reply_reports();
#endif
    idle();
#endif
}

static void decoder_failed(const char *stage)
{
    const char *io = tb_sd_error();
    fail(stage, io ? io : tb_error());
}

#ifdef TB_MODEL_CONFIG
static const char title[] = TB_MODEL_NAME " (" TB_WEIGHT_LABEL ")";
#else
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
#endif

static void generate(const int *ids, int count, const char *question, unsigned limit)
{
    tb_reset();
#ifdef TB_INCREMENTAL_REPLY
    tb_reply_display_begin(title, question);
#else
    console_clear();
    printf("%s\n%s\n\nReading prompt and selected experts...\n", title, question);
    console_render();
#endif
#ifdef TB_DEFER_REPORTS
    if (!begin_reply_reports())
        fail("Reply", "Report buffer unavailable");
#endif
    for (int i = 0; i < count; ++i)
        debugf("TB_PROMPT,%d,%d\n", i, ids[i]);

    int token = -1;
    unsigned generated = 0;
    const char *stop = "token limit";
    debugf("TB_BUDGET,prompt=%d,reply=%u\n", count, limit);
    for (; generated < limit; ++generated) {
#ifdef TB_MODEL_CONFIG
        tb_sd_begin_token(generated);
#endif
        uint64_t start = get_ticks();
        token = generated ? tb_step(token) : tb_prompt_step(ids, count);
#ifdef TB_MODEL_SD_LIST
        tb_sd_end_token();
#endif
        uint64_t ticks = get_ticks() - start;
        if (token < 0)
            decoder_failed("Decode");
        debugf("TB_TOKEN,%u,%d,%llu\n", generated, token, (unsigned long long)ticks);
#ifdef TB_MODEL_RSP_Q8
        int ids[2];
        float scores[2];
        tb_next_scores(ids, scores);
        debugf("TB_SCORE,%u,top1=%d,logit1=%.8g,top2=%d,logit2=%.8g\n",
               generated, ids[0], (double)scores[0], ids[1], (double)scores[1]);
#endif
#ifdef TB_MODEL_RSP_Q8_PIECES
        tb_cpu_report(generated);
#ifdef TB_MODEL_ROUTER_TRACE_260
        tb_router_report(generated);
#endif
#endif
#if defined(TB_MODEL_RSP_Q8_MATRIX)
        t64_q8_matrix_report(generated);
#elif defined(TB_MODEL_RSP_Q8_BANDS)
        t64_q8_band_report(generated);
#endif
#ifdef TB_MODEL_RSP_Q8_SCAN
        t64_q8_word_scan_report(generated);
#endif
        if (!generated)
            heap_sample("first");
#ifndef TB_INCREMENTAL_REPLY
        if (!generated) {
            console_clear();
            printf("%s\n%s\n\n", title, question);
        }
#endif
        if (TB_IS_STOP(token)) {
            stop = "end of reply";
            break;
        }
        char piece[128];
        int bytes = tb_piece(token, piece, sizeof(piece));
        if (bytes < 0 || (size_t)bytes > sizeof(piece))
            decoder_failed("Token text");
        /* Pieces include any model-emitted reasoning tags. */
#ifdef TB_INCREMENTAL_REPLY
        tb_reply_display_queue(piece, bytes);
#else
        fwrite(piece, 1, (size_t)bytes, stdout);
        console_render();
#endif
    }
#ifdef TB_INCREMENTAL_REPLY
    tb_reply_draw_pending();
    char footer[64];
    snprintf(footer, sizeof footer, "\n\n[%u tokens, %s]\n", generated, stop);
    tb_reply_display_text(footer);
    debugf("TB_REPLY_DRAW,ticks=%llu,overlap=%llu\n",
           (unsigned long long)tb_reply_draw_ticks(), (unsigned long long)tb_reply_overlap_ticks());
#else
    printf("\n\n[%u tokens, %s]\n", generated, stop);
    console_render();
#endif
    debugf("TB_DONE,%u,%s\n", generated, stop);
    heap_sample("done");
#if defined(TB_DEFER_REPORTS) && !defined(TB_MODEL_CONFIG)
    if (!end_reply_reports())
        fail("Reply", "Report buffer incomplete");
#endif
}

int main(void)
{
    console_init();
    console_set_render_mode(RENDER_MANUAL);
    debug_init(DEBUG_FEATURE_LOG_EMU | DEBUG_FEATURE_LOG_USB);
    printf("%s\nOpening SD:%s\n", title, TB_MODEL_PATH);
    console_render();
    debugf("TB_ROM,context=%d,prompts=%d/%d,bytes=%u\n",
           TB_CONTEXT, TB_PROMPT_COUNT, TB_MIRROR_COUNT, (unsigned)TB_MODEL_FILE_BYTES);
#ifdef TB_HEAD_CACHE
    debugf("TB_CACHE,head=220..249,after_prompt=214..219\n");
#endif
    if (get_memory_size() < EXPANDED_MEMORY)
        fail("Memory", "An Expansion Pak is required");
    heap_sample("boot");
    if (tb_sd_open(TB_MODEL_PATH, TB_MODEL_FILE_BYTES) != 0)
        fail("SD", tb_sd_error());
    puts("Reading model metadata...");
    console_render();
    if (tb_init(tb_sd_read_at) != 0)
        decoder_failed("Model init");
#ifdef TB_MODEL_CONFIG
    heap_sample("ready");
    const uint64_t start = get_ticks();
    generate(tb_prompt, TB_PROMPT_COUNT, TB_MODEL_QUESTION, TB_MODEL_REPLY_LIMIT);
    finish(get_ticks() - start, 1);
#else
    joypad_init();
    heap_sample("ready");
    int first = 1;
    for (;;) {
        const int mirror = choose_prompt(first);
        const int count = mirror ? TB_MIRROR_COUNT : TB_PROMPT_COUNT;
        first = 0;
        generate(mirror ? tb_mirror : tb_prompt, count,
                 mirror ? mirror_question : sky_question, tb_reply_budget(count));
    }
#endif
}
