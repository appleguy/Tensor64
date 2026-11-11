#include "t64_status.h"
#include <libdragon.h>
#include <usb.h>
#include <stdio.h>
#include <string.h>

/* Referenced from init so the upload guard can identify the linked module. */
static volatile const char marker[] __attribute__((used)) = "T64STATUS1";
static surface_t *screen;
static timer_link_t *beat_timer;
static volatile unsigned heartbeat;
static char heading[21];
static char phase[21];
static int usb_ready;
static int screen_ready;
static volatile int screenshot_busy;
static volatile int crash_busy;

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
    graphics_fill_screen(screen, 0);
    graphics_set_default_font();
    graphics_set_color(0xffffffff, 0);
    snprintf(heading, sizeof(heading), "%.10s %.8s", rom, sha8);
    line(0, heading);
    line(2, "BOOT");
    display_show(screen);
    screen_ready = 1;
    timer_init();
    beat_timer = new_timer(TIMER_TICKS(1000000), TF_CONTINUOUS, beat);
    snprintf(phase, sizeof(phase), "BOOT");
#ifndef T64_STATUS_NO_SCREENSHOTS
    usb_ready = debug_init_usblog();
    t64_status_screenshot();
#endif
}

int t64_status_screenshot(void) {
#ifdef T64_STATUS_NO_SCREENSHOTS
    return 0;
#else
    if (!screen_ready || !usb_ready || screenshot_busy || screen->stride != 160 * 2) return 0;
    screenshot_busy = 1;
    /* SC64 deployer debug.rs: four big-endian u32s (datatype, bpp, width, height). */
    static const uint8_t header[16] = {0,0,0,DATATYPE_SCREENSHOT, 0,0,0,2,
                                       0,0,0,160, 0,0,0,120};
    data_cache_hit_writeback(screen->buffer, screen->stride * 120);
    uint32_t start = TICKS_READ();
    usb_write(DATATYPE_HEADER, header, sizeof(header));
    usb_write(DATATYPE_SCREENSHOT, screen->buffer, screen->stride * 120);
    debugf("T64STATUS,SCREEN,phase=%s,ticks=%u,ticks_per_sec=%u\n",
           phase, (unsigned)(TICKS_READ() - start), (unsigned)TICKS_PER_SECOND);
    screenshot_busy = 0;
    return 1;
#endif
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
    if (strncmp(phase, d->phase, sizeof(phase) - 1) != 0) {
        snprintf(phase, sizeof(phase), "%.20s", d->phase);
        t64_status_screenshot();
    }
}

void t64_status_idle(const char *park_time, const char *rom, const char *sha8, const char *result) {
    char s[48];
    if (!screen) return;
    draw_beat();
    line(2, "IDLE");
    snprintf(s, sizeof(s), "Park %.15s", park_time); line(4, s);
    snprintf(s, sizeof(s), "Last %.15s", rom); line(6, s);
    snprintf(s, sizeof(s), "%.8s %.8s", sha8, result); line(7, s);
}

void t64_status_crash(const char *kind, int code, uint32_t epc) {
    char s[32];
    if (!screen_ready || crash_busy) return;
    crash_busy = 1;
    snprintf(phase, sizeof(phase), "FAILED");
    snprintf(s, sizeof(s), "FAILED %.10s", kind ? kind : "UNKNOWN"); line(2, s);
    snprintf(s, sizeof(s), "Code %d", code); line(4, s);
    snprintf(s, sizeof(s), "EPC %08lx", (unsigned long)epc); line(5, s);
    data_cache_hit_writeback(screen->buffer, screen->stride * 120);
    t64_status_screenshot();
    crash_busy = 0;
}

void t64_status_close(void) {
    screen_ready = 0;
    if (beat_timer) { delete_timer(beat_timer); beat_timer = NULL; }
    timer_close();
    display_close();
    screen = NULL;
    usb_ready = 0;
}
