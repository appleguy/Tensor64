"""Host unit test for Neural Life USB capture header format and sequence."""
import subprocess, tempfile, unittest
from pathlib import Path

SRC = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define DATATYPE_TEXT        0x01
#define DATATYPE_RAWBINARY   0x02
#define DATATYPE_HEADER      0x03
#define DATATYPE_SCREENSHOT  0x04

typedef struct {
    void *buffer;
    int stride;
} surface_t;

#define CachedAddr(x) (x)
static void data_cache_hit_writeback(void *p, unsigned sz) { (void)p; (void)sz; }
static void wait_ms(unsigned ms) { (void)ms; }
static int usb_inited = 0;
static void usb_initialize(void) { usb_inited = 1; }

static int call_count = 0;
static struct {
    int datatype;
    int size;
    uint32_t header[4];
} calls[10];

static void usb_write(int datatype, const void *data, int size) {
    assert(call_count < 10);
    calls[call_count].datatype = datatype;
    calls[call_count].size = size;
    if (datatype == DATATYPE_HEADER && size == 16) {
        memcpy(calls[call_count].header, data, 16);
    }
    call_count++;
}

#define LIFE_USB_CAPTURE 1
#include "life_usb_capture.h"

int main(void) {
    life_usb_capture_init();
    assert(usb_inited == 1);

    uint16_t fb_mem[512 * 480];
    surface_t fb = { .buffer = fb_mem, .stride = 512 * 2 };

    // Non-capture frame: should do nothing
    call_count = 0;
    life_usb_capture_frame(&fb, 512, 480, 10);
    assert(call_count == 0);

    // Frame 64 capture
    call_count = 0;
    life_usb_capture_frame(&fb, 512, 480, 64);
    assert(call_count == 2);
    // 1st packet: DATATYPE_HEADER, 16 bytes
    assert(calls[0].datatype == DATATYPE_HEADER);
    assert(calls[0].size == 16);
    // Header struct must be {DATATYPE_SCREENSHOT, 2, width, height} unswapped
    assert(calls[0].header[0] == DATATYPE_SCREENSHOT);
    assert(calls[0].header[1] == 2);
    assert(calls[0].header[2] == 512);
    assert(calls[0].header[3] == 480);
    // 2nd packet: DATATYPE_SCREENSHOT, 512 * 480 * 2 bytes
    assert(calls[1].datatype == DATATYPE_SCREENSHOT);
    assert(calls[1].size == 512 * 480 * 2);

    // Frame 256 capture
    call_count = 0;
    life_usb_capture_frame(&fb, 512, 480, 256);
    assert(call_count == 2);
    assert(calls[0].datatype == DATATYPE_HEADER);
    assert(calls[0].header[0] == DATATYPE_SCREENSHOT);
    assert(calls[0].header[1] == 2);
    assert(calls[0].header[2] == 512);
    assert(calls[0].header[3] == 480);
    assert(calls[1].datatype == DATATYPE_SCREENSHOT);

    // Frame 864 capture
    call_count = 0;
    life_usb_capture_frame(&fb, 512, 480, 864);
    assert(call_count == 2);
    assert(calls[0].datatype == DATATYPE_HEADER);
    assert(calls[0].header[0] == DATATYPE_SCREENSHOT);

    // Frame 865: should do nothing
    call_count = 0;
    life_usb_capture_frame(&fb, 512, 480, 865);
    assert(call_count == 0);

    printf("PASS\n");
    return 0;
}
"""

class TestUsbCapture(unittest.TestCase):
    def test_header_and_sequence(self):
        here = Path(__file__).parent
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "libdragon.h").write_text("#pragma once\n")
            (p / "usb.h").write_text("#pragma once\n")
            (p / "test.c").write_text(SRC)
            cmd = ["cc", "-O2", f"-I{p}", f"-I{here}", str(p / "test.c"), "-o", str(p / "test")]
            subprocess.run(cmd, check=True)
            res = subprocess.run([str(p / "test")], check=True, capture_output=True, text=True)
            self.assertIn("PASS", res.stdout)

if __name__ == "__main__":
    unittest.main()
