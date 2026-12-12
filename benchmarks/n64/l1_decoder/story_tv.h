/* Single framebuffer. No file reads, no token oracle, no second heap surface.
 * Only actual sampled IDs after a complete verified decode reach this view. */
#pragma once
#include <stdio.h>
#include <usb.h>
#define L1TV_MAX_COLS 34
#define L1TV_MAX_ROWS 13
#include "story_text.h"
static l1tv_t transcript, visible;
/* Retain up to four lines of prompt above a separate rolling answer. */
static char tv_prompt[4][L1TV_MAX_COLS + 1];
static unsigned tv_prompt_count;
static uint64_t tv_ticks;

static void tv_span(surface_t *fb, unsigned x, unsigned y, unsigned width, uint32_t color) {
    uint16_t *p = (uint16_t *)((uint8_t *)fb->buffer + y * fb->stride) + x;
    for (unsigned i = 0; i < width; ++i) p[i] = (uint16_t)color;
}
static void tv_line(surface_t *fb, unsigned y, uint32_t color, const char *s) {
    graphics_set_color(color, 0);
    graphics_draw_text(fb, 24, y, s);
}
static void tv_append(unsigned id) {
    REQUIRE(id < 2048);
    unsigned lo = story_offsets[id], hi = story_offsets[id + 1];
    REQUIRE(lo <= hi && hi <= sizeof(story_pieces));
    l1tv_write(&transcript, (const char *)story_pieces + lo, hi - lo);
}
static void tv_show(unsigned done, bool good) {
    visible = transcript;
    l1tv_flush(&visible);
    surface_t *fb = display_get();
    const uint32_t bg = graphics_make_color(8,17,29,255);
    const uint32_t ink = graphics_make_color(235,238,231,255);
    const uint32_t low = graphics_make_color(135,168,190,255);
    const uint32_t accent = good ? graphics_make_color(86,228,192,255)
                                 : graphics_make_color(255,128,109,255);
    graphics_fill_screen(fb, bg);
    tv_line(fb, 19, accent, "TENSOR64   /   L1    3 PASSES");
    tv_line(fb, 34, low, "8B TRAINING TOKENS    N64 LIVE");
    tv_span(fb,24,48,272,low);
    char line[64];
    unsigned n = l1tv_line_count(&visible);
    for (unsigned j = 0; j < tv_prompt_count; ++j)
        tv_line(fb,57+j*11,accent,tv_prompt[j]);
    for (unsigned j = 0; j < n; ++j) {
        l1tv_get_line(&visible,n-1-j,line,sizeof(line));
        tv_line(fb,60+(j+tv_prompt_count)*11,ink,line);
    }
    tv_span(fb,24,205,272,low);
    tv_span(fb,24,205,272*done/DECODE_COUNT,accent);
    if (!good) tv_line(fb,213,accent,"CHECK FAILED   /   DECODE STOPPED");
    else if (done < L1_PREFIX) tv_line(fb,213,low,"READING PROMPT");
    else {
        unsigned rate = tv_ticks ? (unsigned)(4687500000ULL * done / tv_ticks) : 0;
        snprintf(line, sizeof(line), "%s  %3u NEW   %u.%02u ACTIVE/S",
                 done == DECODE_COUNT ? "FINISHED" : "WRITING ",
                 done + 1 - L1_PREFIX, rate/100, rate%100);
        line[34] = 0;
        tv_line(fb,213,accent,line);
    }
    display_show(fb);
    /* Capture the actual final visible image once. Fits in the 1 MiB USB
       window. The boot screenshot is disabled for this display mode. */
    if (good && done == DECODE_COUNT) {
        REQUIRE(fb->width == 320 && fb->height == 240 && fb->stride == 640);
        uint32_t header[] = { DATATYPE_SCREENSHOT, 2, 320, 240 };
        data_cache_hit_writeback(fb->buffer, 640*240);
        usb_write(DATATYPE_HEADER,header,sizeof(header));
        usb_write(DATATYPE_SCREENSHOT,fb->buffer,640*240);
        debugf("T64STATUS,SCREEN,phase=STORY,width=320,height=240,done=%u\n",done);
    }
}
static void tv_begin(void) {
    l1tv_init(&transcript, L1TV_MAX_COLS, L1TV_MAX_ROWS);
    for (unsigned i = 0; i < L1_PREFIX; ++i) tv_append(story_prompt[i]);
    l1tv_flush(&transcript);
    tv_prompt_count = l1tv_line_count(&transcript);
    REQUIRE(tv_prompt_count <= 4);
    for (unsigned j = 0; j < tv_prompt_count; ++j)
        l1tv_get_line(&transcript,tv_prompt_count-1-j,tv_prompt[j],sizeof(tv_prompt[j]));
    l1tv_init(&transcript, L1TV_MAX_COLS, L1TV_MAX_ROWS - tv_prompt_count);
    tv_show(0,true);
}
