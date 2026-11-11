#ifndef LIFE_USB_CAPTURE_H
#define LIFE_USB_CAPTURE_H
/* Physical framebuffer PNG capture: push complete RGBA16 VI frames over the
   SC64 USB datastream at fixed frames so host tools can compare pixels
   without Ares. Datatype header matches scripts/t64_screen_grab.py
   (DATATYPE_SCREENSHOT, _, width, height; big endian). Off by default. */
#include <libdragon.h>
#include <usb.h>
#include <stdbool.h>
#include <stdint.h>

#ifndef LIFE_USB_CAPTURE
#define LIFE_USB_CAPTURE 0
#endif
#ifndef LIFE_USB_CAPTURE_FRAMES
#define LIFE_USB_CAPTURE_FRAMES "64,256,864"
#endif

#if LIFE_USB_CAPTURE
static bool life_usb_capture_wanted(unsigned frame) {
    return frame==64u || frame==256u || frame==864u;
}

static void life_usb_capture_init(void) {
    usb_initialize();
}

static void life_usb_capture_frame(const surface_t *fb, unsigned width,
                                   unsigned height, unsigned frame) {
    if (!life_usb_capture_wanted(frame)) return;
    const unsigned bytes = fb->stride * height;
    /* Frame buffers may live in cached RDRAM (LIFE_CPU_CACHED_FB); write back
       before the DMA-visible USB read. */
    data_cache_hit_writeback((void *)CachedAddr(fb->buffer), bytes);
    const uint32_t header[4] = {
        DATATYPE_SCREENSHOT,
        2u,
        (uint32_t)width,
        (uint32_t)height
    };
    usb_write(DATATYPE_HEADER, header, sizeof(header));
    usb_write(DATATYPE_SCREENSHOT, fb->buffer, bytes);
    wait_ms(100);
}
#else
static inline bool life_usb_capture_wanted(unsigned frame) { (void)frame; return false; }
static inline void life_usb_capture_init(void) {}
static inline void life_usb_capture_frame(const surface_t *fb, unsigned width,
                                          unsigned height, unsigned frame) {
    (void)fb; (void)width; (void)height; (void)frame;
}
#endif
#endif
