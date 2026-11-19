"""Exercise the status VI window, text wrap, timer and crash paths without console hardware."""
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

LIBDRAGON_H = r'''
#include <stdint.h>
#include <stdbool.h>
typedef struct { void *buffer; unsigned stride; } surface_t;
typedef struct { int width, height, interlaced; } resolution_t;
typedef struct { int unused; } timer_link_t;
#define DEPTH_16_BPP 0
#define GAMMA_NONE 0
#define FILTERS_RESAMPLE 0
#define TF_CONTINUOUS 0
#define TIMER_TICKS(n) (n)
#define TICKS_PER_SECOND 1000000
#define UncachedAddr(p) (p)
#define TICKS_READ() 123u
void display_init(resolution_t, int, int, int, int);
surface_t *display_get(void);
void display_show(surface_t *);
void display_close(void);
void graphics_set_default_font(void);
void graphics_set_color(unsigned, unsigned);
void graphics_draw_text(surface_t *, int, int, const char *);
void timer_init(void);
timer_link_t *new_timer(int, int, void (*)(int));
void delete_timer(timer_link_t *);
int debug_init_usblog(void);
bool debug_init_sdfs(const char *, int);
void debug_close_sdfs(void);
void debugf(const char *, ...);
void data_cache_hit_writeback(void *, unsigned);
void io_write(uint32_t, uint32_t);
uint32_t io_read(uint32_t);
void wait_ms(unsigned);
'''

USB_H = r'''
#define DATATYPE_HEADER 3
#define DATATYPE_SCREENSHOT 4
void usb_write(int, const void *, int);
'''

HARNESS_C = r'''
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "libdragon.h"
#include "t64_status.h"

volatile uint32_t t64_test_vi_regs[14];
static uint16_t pixels[320 * 240];
static surface_t screen = { pixels, 320 * 2 };
static timer_link_t timer;
static void (*tick)(int);
static int packets, shot_w, shot_h, shot_bytes, shows;
static resolution_t last_res;
typedef struct { int x, y; char t[96]; } call_t;
static call_t cur[96], frame[96];
static int ncur, nframe;

void usb_write(int datatype, const void *data, int size) {
    if (packets % 2 == 0) {
        uint32_t h[4];
        assert(datatype == 3 && size == sizeof h);
        memcpy(h, data, sizeof h); /* native-endian words, as the N64 sends them big-endian */
        assert(h[0] == 4 && h[1] == 2);
        shot_w = (int)h[2];
        shot_h = (int)h[3];
    } else {
        assert(datatype == 4 && data == pixels);
        shot_bytes = size;
    }
    packets++;
}
int debug_init_usblog(void) { return 1; }
bool debug_init_sdfs(const char *p, int n) { (void)p; (void)n; return false; }
void debug_close_sdfs(void) {}
void debugf(const char *fmt, ...) { (void)fmt; }
void data_cache_hit_writeback(void *p, unsigned n) { (void)p; (void)n; }
void io_write(uint32_t a, uint32_t v) { (void)a; (void)v; }
uint32_t io_read(uint32_t a) { (void)a; return 0; }
void wait_ms(unsigned n) { (void)n; }
void display_init(resolution_t r, int d, int n, int g, int f) {
    (void)d; (void)n; (void)g; (void)f;
    last_res = r;
    t64_test_vi_regs[10] = 0x002501ff; /* libdragon NTSC progressive preset */
    t64_test_vi_regs[13] = (1024u * r.height + 120u) / 240u; /* what display_init programs */
}
surface_t *display_get(void) { return &screen; }
void display_show(surface_t *s) { (void)s; memcpy(frame, cur, sizeof cur); nframe = ncur; ncur = 0; shows++; }
void display_close(void) {}
void graphics_set_default_font(void) {}
void graphics_set_color(unsigned a, unsigned b) { (void)a; (void)b; }
void graphics_draw_text(surface_t *s, int x, int y, const char *t) {
    (void)s;
    if (ncur < 96) { cur[ncur].x = x; cur[ncur].y = y; snprintf(cur[ncur].t, sizeof cur[0].t, "%s", t); ncur++; }
}
void timer_init(void) {}
timer_link_t *new_timer(int n, int f, void (*cb)(int)) { (void)n; (void)f; tick = cb; return &timer; }
void delete_timer(timer_link_t *t) { (void)t; }

/* Lines drawn in the text area (y >= 46), in draw order. */
static int tail_lines(char out[8][96]) {
    int n = 0;
    for (int i = 0; i < nframe; i++)
        if (frame[i].y >= 46 && n < 8) { assert(frame[i].x == 26); snprintf(out[n++], 96, "%s", frame[i].t); }
    return n;
}

int main(void) {
    t64_status_data data = {.phase = "DECODE"};
    t64_status_crash("CPU", 9, 0x12345678);
    assert(packets == 0);

    /* Workload mode: 320x128 band, 1:1 scanlines, centred, everything else blanked. */
    t64_status_init("test", "12345678");
    assert(last_res.width == 320 && last_res.height == 128);
    assert(t64_status_framebuffer_bytes() == 320 * 128 * 2);
    assert(t64_test_vi_regs[13] == 0x400);
    assert(t64_test_vi_regs[10] == ((274u - 128u) << 16 | (274u + 128u)));
    assert(packets == 2 && shot_w == 320 && shot_h == 128 && shot_bytes == 320 * 2 * 128);

    uint16_t before[320 * 128];
    memcpy(before, pixels, sizeof before);
    tick(0);
    assert(memcmp(before, pixels, sizeof before) == 0);

    t64_status_update(&data);
    assert(packets == 2); /* screenshots only at mid-run / DONE */
    assert(memcmp(before, pixels, sizeof before) != 0 || nframe > 0);
    memcpy(before, pixels, sizeof before);
    tick(0);
    assert(memcmp(before, pixels, sizeof before) == 0);

    /* Short text: top-aligned, one line per paragraph. */
    char lines[8][96];
    data.text = "hello world";
    t64_status_update(&data);
    assert(tail_lines(lines) == 1 && strcmp(lines[0], "hello world") == 0);
    for (int i = 0; i < nframe; i++) if (frame[i].y >= 46) assert(frame[i].y == 46);

    /* Long text: word-wrapped to the 33-column ROM font, last 5 lines, newest at the bottom. */
    const char *text =
        "Once upon a time there was a small console that could count tokens.\n"
        "It read a prompt, thought about it for a long while, and then wrote an answer "
        "one word at a time while the television showed every word it had written so far "
        "and the progress bar crept along underneath the header. \xc3\xa9nd.";
    data.text = text;
    t64_status_update(&data);
    int n = tail_lines(lines);
    assert(n == 5);
    char joined[512] = "";
    int prev_y = 0;
    for (int i = 0; i < nframe; i++) {
        if (frame[i].y < 46) continue;
        assert(strlen(frame[i].t) <= 33 && frame[i].t[0] != ' ');
        assert(frame[i].y == 46 + 14 * (i - (nframe - 5)) && frame[i].y > prev_y);
        prev_y = frame[i].y;
    }
    for (int i = 0; i < n; i++) { strcat(joined, lines[i]); strcat(joined, " "); }
    assert(strstr(joined, "underneath the header. ?nd. ") != NULL); /* newest at bottom, UTF-8 -> ? */
    assert(strstr(joined, "Once upon") == NULL); /* oldest lines scrolled off */
    /* no word is split across lines */
    for (int i = 0; i + 1 < n; i++) {
        size_t l = strlen(lines[i]);
        const char *w = lines[i + 1];
        char first[48]; sscanf(w, "%47s", first);
        assert(l + 1 + strlen(first) > 33);
    }

    /* A word longer than a line is split, not dropped. */
    data.text = "aaaaaaaaaabbbbbbbbbbccccccccccddddddddddeeeeeeeeee";
    t64_status_update(&data);
    n = tail_lines(lines);
    assert(n == 2 && strlen(lines[0]) == 33 && strcmp(lines[1], "dddddddeeeeeeeeee") == 0);

    /* No text: metrics row, nothing in the tail area besides y == 47. */
    data.text = NULL;
    t64_status_update(&data);
    int metrics = 0;
    for (int i = 0; i < nframe; i++) if (frame[i].y >= 46) { assert(frame[i].y == 47); metrics++; }
    assert(metrics >= 3);

    /* Crash during a workload run draws the red box and sends one screenshot pair. */
    int p0 = packets;
    t64_status_crash("CPU", 9, 0x12345678);
    assert(packets == p0 + 2);
    t64_status_close();
    t64_status_crash("CPU", 9, 0x12345678);
    assert(packets == p0 + 2);

    /* Park mode: unchanged 320x240 full-height scanout, VI registers untouched. */
    t64_test_vi_regs[10] = 0; t64_test_vi_regs[13] = 0;
    t64_status_init("park", "12345678");
    assert(last_res.height == 240 && t64_status_framebuffer_bytes() == 320 * 240 * 2);
    assert(t64_test_vi_regs[10] == 0x002501ff && t64_test_vi_regs[13] == 1024);
    t64_status_close();
    return 0;
}
'''


class StatusTimerTest(unittest.TestCase):
    def test_timer_does_not_render_until_status_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'libdragon.h').write_text(LIBDRAGON_H)
            (tmp / 'usb.h').write_text(USB_H)
            (tmp / 'harness.c').write_text(HARNESS_C)
            binary = tmp / 'test'
            subprocess.run(['cc', '-std=c11', '-DT64_STATUS_HOST_TEST', '-I', str(tmp), '-I', str(HERE),
                            str(HERE / 't64_status.c'), str(tmp / 'harness.c'),
                            '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == '__main__':
    unittest.main()
