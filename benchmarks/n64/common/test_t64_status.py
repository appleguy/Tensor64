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
''')
            (tmp / 'harness.c').write_text('''
#include <assert.h>
#include <string.h>
#include "libdragon.h"
#include "t64_status.h"
static uint16_t pixels[160 * 120];
static surface_t screen = { pixels, 160 * 2 };
static timer_link_t timer;
static void (*tick)(int);
void display_init(resolution_t r,int d,int n,int g,int f) {(void)r;(void)d;(void)n;(void)g;(void)f;}
surface_t *display_get(void) {return &screen;}
void display_show(surface_t *s) {(void)s;}
void display_close(void) {}
void graphics_fill_screen(surface_t *s,unsigned c) {(void)s;(void)c;}
void graphics_set_default_font(void) {}
void graphics_set_color(unsigned a,unsigned b) {(void)a;(void)b;}
void graphics_draw_text(surface_t *s,int x,int y,const char *t) {(void)s;(void)x;(void)y;(void)t;}
void timer_init(void) {}
timer_link_t *new_timer(int n,int f,void (*cb)(int)) {(void)n;(void)f;tick=cb;return &timer;}
void delete_timer(timer_link_t *t) {(void)t;}
void timer_close(void) {}
int main(void) {
    t64_status_data data = {.phase="DECODE"};
    t64_status_init("test", "12345678");
    uint16_t before[160 * 120];
    memcpy(before, pixels, sizeof before);
    tick(0);
    assert(memcmp(before, pixels, sizeof before) == 0);
    t64_status_update(&data);
    assert(memcmp(before, pixels, sizeof before) != 0);
    memcpy(before, pixels, sizeof before);
    tick(0);
    assert(memcmp(before, pixels, sizeof before) == 0);
    t64_status_update(&data);
    assert(memcmp(before, pixels, sizeof before) != 0);
    t64_status_close();
}
''')
            binary = tmp / 'test'
            subprocess.run(['cc', '-std=c11', '-I', str(tmp), '-I', str(HERE),
                            str(HERE / 't64_status.c'), str(tmp / 'harness.c'),
                            '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == '__main__':
    unittest.main()
