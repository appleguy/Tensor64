"""Exercise the status timer and rendering without console hardware."""
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class StatusTimerTest(unittest.TestCase):
    def test_timer_does_not_render_until_status_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'libdragon.h').write_text('''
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
void graphics_fill_screen(surface_t *, unsigned);
void graphics_set_default_font(void);
void graphics_set_color(unsigned, unsigned);
void graphics_draw_text(surface_t *, int, int, const char *);
void timer_init(void);
timer_link_t *new_timer(int, int, void (*)(int));
void delete_timer(timer_link_t *);
void timer_close(void);
int debug_init_usblog(void);
void debugf(const char *, ...);
void data_cache_hit_writeback(void *, unsigned);
''')
            (tmp / 'usb.h').write_text('''
#define DATATYPE_HEADER 3
#define DATATYPE_SCREENSHOT 4
void usb_write(int, const void *, int);
''')
            (tmp / 'harness.c').write_text('''
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "libdragon.h"
#include "t64_status.h"
static uint16_t pixels[160 * 120];
static surface_t screen = { pixels, 160 * 2 };
static timer_link_t timer;
static void (*tick)(int);
static int packets;
static char lines[15][21];
static int reenter;
void usb_write(int datatype, const void *data, int size) {
    static const unsigned char expected[] = {0,0,0,4, 0,0,0,2, 0,0,0,160, 0,0,0,120};
    if (packets % 2 == 0) {
        assert(datatype == 3 && size == sizeof expected);
        assert(memcmp(data, expected, sizeof expected) == 0);
    } else {
        assert(datatype == 4 && data == pixels && size == sizeof pixels);
    }
    packets++;
    if (reenter) { reenter = 0; t64_status_crash("CPU", 9, 0x12345678); }
}
int debug_init_usblog(void) {return 1;}
void debugf(const char *fmt, ...) {(void)fmt;}
void data_cache_hit_writeback(void *p, unsigned n) {(void)p; assert(n == sizeof pixels);}
void display_init(resolution_t r,int d,int n,int g,int f) {(void)r;(void)d;(void)n;(void)g;(void)f;}
surface_t *display_get(void) {return &screen;}
void display_show(surface_t *s) {(void)s;}
void display_close(void) {}
void graphics_fill_screen(surface_t *s,unsigned c) {(void)s;assert(c == 0);}
void graphics_set_default_font(void) {}
void graphics_set_color(unsigned a,unsigned b) {assert(a == 0xffffffff && b == 0);}
void graphics_draw_text(surface_t *s,int x,int y,const char *t) {(void)s;(void)x;snprintf(lines[y/8],21,"%s",t);}
void timer_init(void) {}
timer_link_t *new_timer(int n,int f,void (*cb)(int)) {(void)n;(void)f;tick=cb;return &timer;}
void delete_timer(timer_link_t *t) {(void)t;}
void timer_close(void) {}
int main(void) {
    t64_status_data data = {.phase="DECODE"};
    t64_status_crash("CPU", 9, 0x12345678);
    assert(packets == 0);
    t64_status_init("test", "12345678");
    assert(packets == 2);
    uint16_t before[160 * 120];
    memcpy(before, pixels, sizeof before);
    tick(0);
    assert(memcmp(before, pixels, sizeof before) == 0);
    t64_status_update(&data);
    assert(packets == 4);
    assert(memcmp(before, pixels, sizeof before) != 0);
    memcpy(before, pixels, sizeof before);
    tick(0);
    assert(memcmp(before, pixels, sizeof before) == 0);
    t64_status_update(&data);
    assert(packets == 4);
    assert(memcmp(before, pixels, sizeof before) != 0);
    reenter = 1;
    t64_status_crash("CPU", 9, 0x12345678);
    assert(packets == 6);
    assert(strncmp(lines[2], "FAILED CPU", 10) == 0);
    assert(strncmp(lines[4], "Code 9", 6) == 0);
    assert(strncmp(lines[5], "EPC 12345678", 12) == 0);
    t64_status_close();
    t64_status_crash("CPU", 9, 0x12345678);
    assert(packets == 6);
}
''')
            binary = tmp / 'test'
            subprocess.run(['cc', '-std=c11', '-I', str(tmp), '-I', str(HERE),
                            str(HERE / 't64_status.c'), str(tmp / 'harness.c'),
                            '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == '__main__':
    unittest.main()
