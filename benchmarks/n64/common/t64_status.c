#include "t64_status.h"
#include <libdragon.h>
#include <stdio.h>

/* Referenced from init so the upload guard can identify the linked module. */
static volatile const char marker[] __attribute__((used)) = "T64STATUS1";
static surface_t *screen;
static timer_link_t *beat_timer;
static volatile unsigned heartbeat;
static char heading[21];

static void beat(int overflow) {
    (void)overflow;
    ++heartbeat;
}

/* Draw only when the caller is outside a measured window.  A stalled caller
 * leaves the last indicator visible and frozen, even if timer IRQs continue. */
static void draw_beat(void) {
    volatile uint16_t *pixels = UncachedAddr(screen->buffer);
    unsigned stride = screen->stride / 2;
    unsigned n = heartbeat;
    for (unsigned y = 0; y < 8; ++y)
        for (unsigned x = 0; x < 8; ++x)
            pixels[(8 + y) * stride + 144 + x] =
                (y == 3 || ((n & 1u) && x == 3)) ? 0xffff : 0x0001;
}

static void line(unsigned row, const char *text) {
    char padded[21];
    snprintf(padded, sizeof(padded), "%-20.20s", text);
    graphics_draw_text(screen, 0, row * 8, padded);
}

void t64_status_init(const char *rom, const char *sha8) {
    const resolution_t res = {160, 120, false};
    (void)marker[0];
    display_init(res, DEPTH_16_BPP, 1, GAMMA_NONE, FILTERS_RESAMPLE);
    screen = display_get();
    graphics_fill_screen(screen, 0x000000ff);
    graphics_set_default_font();
    graphics_set_color(0xffffffff, 0x000000ff);
    snprintf(heading, sizeof(heading), "%.10s %.8s", rom, sha8);
    line(0, heading);
    line(2, "BOOT");
    display_show(screen);
    timer_init();
    beat_timer = new_timer(TIMER_TICKS(1000000), TF_CONTINUOUS, beat);
}

void t64_status_update(const t64_status_data *d) {
    char s[48];
    draw_beat();
    snprintf(s, sizeof(s), "%.8s %.10s", d->phase, d->reason ? d->reason : ""); line(2, s);
    snprintf(s, sizeof(s), "Tok %u/%u", d->token, d->tokens); line(4, s);
    snprintf(s, sizeof(s), "Prompt %u/%u", d->prompt, d->prompts); line(5, s);
    if (d->measured_tokens) {
        uint64_t last_ms = d->last_ticks * 1000 / TICKS_PER_SECOND;
        uint64_t mean_ms = d->total_ticks * 1000 / TICKS_PER_SECOND / d->measured_tokens;
        uint64_t rate = d->total_ticks ? (uint64_t)d->measured_tokens * TICKS_PER_SECOND * 100 / d->total_ticks : 0;
        snprintf(s, sizeof(s), "ms %llu avg %llu", (unsigned long long)last_ms, (unsigned long long)mean_ms); line(7, s);
        snprintf(s, sizeof(s), "tok/s %llu.%02llu", (unsigned long long)(rate / 100), (unsigned long long)(rate % 100)); line(8, s);
        if (d->pi_bytes) {
            uint64_t mb100 = d->pi_bytes * 100 / 1000000 / d->measured_tokens;
            snprintf(s, sizeof(s), "PI MB/t %llu.%02llu", (unsigned long long)(mb100 / 100), (unsigned long long)(mb100 % 100)); line(9, s);
        } else line(9, "PI MB/t --");
    } else { line(7, "ms -- avg --"); line(8, "tok/s --"); line(9, "PI MB/t --"); }
    snprintf(s, sizeof(s), "Verify %.12s", d->verification ? d->verification : "--"); line(11, s);
    snprintf(s, sizeof(s), "Elapsed %llus", (unsigned long long)heartbeat); line(13, s);
}

void t64_status_close(void) {
    if (beat_timer) { delete_timer(beat_timer); beat_timer = NULL; }
    timer_close();
    display_close();
    screen = NULL;
}
