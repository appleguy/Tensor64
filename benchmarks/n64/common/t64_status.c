#include "t64_status.h"
#include <libdragon.h>
#include <usb.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef T64_STATUS_SMALL
#ifndef T64_STATUS_SMALL_W
#define T64_STATUS_SMALL_W 160
#endif
#ifndef T64_STATUS_SMALL_H
#define T64_STATUS_SMALL_H 32
#endif
#endif

/* Workload band: 320 x T64_STATUS_BAND_H, 16 bpp, one framebuffer row per
 * 240p scanline (1:1), centred on the TV. 128 rows = 81,920 B (was 320x64 =
 * 40,960 B; +40,960 B). */
#ifndef T64_STATUS_BAND_H
#define T64_STATUS_BAND_H 128
#endif
#define TAIL_LINES 5
#define TAIL_COLS_MAX 40
#define TAIL_SRC_MAX 768
#define TAIL_PITCH 14

/* Referenced from init so the upload guard can identify the linked module. */
static volatile const char marker[] __attribute__((used)) = "T64STATUS1";

/* Fixed-width workload header patched by scripts/sc64_lock.py / scripts/t64_park_header.py */
typedef struct {
    char magic[8];        /* "T64WORK1" */
    char deploy_time[20]; /* "YYYY-MM-DD HH:MM:SS" */
    char rom_name[24];    /* fixed width padded */
    char sha8[8];         /* git commit sha8 */
    char result[12];      /* "PENDING     " */
} t64_workload_header_t;

#ifdef T64_STATUS_HOST_TEST
#define T64_HDR_SECTION /* mach-o rejects a bare ".data" section name */
#else
#define T64_HDR_SECTION , section(".data")
#endif
static volatile t64_workload_header_t workload_hdr __attribute__((used T64_HDR_SECTION)) = {
    "T64WORK1",
    "2026-11-11 00:00:00",
    "workload",
    "00000000",
    "PENDING"
};

typedef struct {
    char magic[4];
    uint8_t version;
    uint8_t first_char;
    uint8_t num_chars;
    uint8_t cell_width;
    uint8_t cell_height;
    uint8_t bytes_per_row;
    uint8_t bpp;
    uint8_t reserved;
} t64_font_hdr_t;

typedef struct {
    t64_font_hdr_t hdr;
    uint8_t *data;
} t64_font_t;

static surface_t *screen;
static timer_link_t *beat_timer;
static volatile unsigned heartbeat;
static char heading[48];
static char phase_str[24];
static char deploy_stamp[32];
static int usb_ready;
static int screen_ready;
static volatile int screenshot_busy;
static volatile int crash_busy;

static bool mode_is_park;
static unsigned screen_w;
static unsigned screen_h;
static t64_font_t font_reg;
static t64_font_t font_bold;
static bool font_loaded;
static char font_status_msg[64] = "ROM: Default 8x8 font";

/* Palette constants: calm, high-contrast, uncluttered */
#define COLOR_BG          0x0001 /* Deep black */
#define COLOR_TEXT_WHITE  0xffff /* Primary white */
#define COLOR_TEXT_MUTED  0xce79 /* Neutral light grey (~80%) */
#define COLOR_TEXT_DIM    0x94b3 /* Secondary grey (~55%) */
#define COLOR_TRACK_BG    0x2109 /* Subtle dark grey bar track */

/* Accent colours (strictly 1 accent per phase) */
#define ACCENT_PASS       0x07e1 /* Calm soft green */
#define ACCENT_RUN        0xfd20 /* Warm golden amber */
#define ACCENT_FAIL       0xf801 /* Signal red */

static void beat(int overflow) {
    (void)overflow;
    ++heartbeat;
}

/* VI registers 0x04400000 + 4*i: 10 = V_VIDEO (start<<16 | end, half-lines),
 * 13 = Y_SCALE (2.10 fixed, 0x400 = 1:1). */
#ifdef T64_STATUS_HOST_TEST
extern volatile uint32_t t64_test_vi_regs[14];
#define VI_REG(i) (t64_test_vi_regs[i])
#else
#define VI_REG(i) (((volatile uint32_t *)0xA4400000u)[i])
#endif

/* display_init() programs Y_SCALE = 1024*h/240 and leaves V_VIDEO at the full
 * ~237-line active window, so an h-row buffer is stretched over the whole
 * screen (64 rows -> 3.75 scanlines per row). Show the h rows 1:1, one per
 * scanline, in a window centred on the preset's active area; every other
 * scanline stays hardware blanking. */
static void vi_band_1to1(unsigned lines) {
    uint32_t v = VI_REG(10);
    unsigned start = (v >> 16) & 0x3ffu, end = v & 0x3ffu;
    unsigned mid = (start + end) / 2;
    if (lines * 2 > end - start) return;
    VI_REG(10) = ((mid - lines) << 16) | (mid + lines);
    VI_REG(13) = 0x400u;
}

/* libdragon's debug_close_sdfs() only detaches FatFs; the SC64 keeps the card
 * locked to the N64 side until it gets SD_CARD_OP DEINIT (operation 0,
 * SC64 bootloader sc64_sd_card_deinit). Without this the host's
 * `sc64deployer sd ...` fails with "SD card is locked by the N64 side". */
static void park_release_sd_card(void) {
    io_write(0x1FFF0010u, 0x00000000u);          /* KEY: reset */
    io_write(0x1FFF0010u, 0x5F554E4Cu);          /* KEY: unlock 1 */
    io_write(0x1FFF0010u, 0x4F434B5Fu);          /* KEY: unlock 2 */
    io_write(0x1FFF0004u, 0);                    /* DATA0: pi_address (unused) */
    io_write(0x1FFF0008u, 0);                    /* DATA1: operation DEINIT */
    io_write(0x1FFF0000u, 'i');                  /* SR_CMD: SD_CARD_OP */
    for (uint32_t n = 1000000u; (io_read(0x1FFF0000u) & (1u << 31)) && n; n--) {}
}

static bool load_sd_font(const char *path, t64_font_t *font) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    if (fread(&font->hdr, 1, sizeof(t64_font_hdr_t), fp) != sizeof(t64_font_hdr_t)) {
        fclose(fp);
        return false;
    }
    if (memcmp(font->hdr.magic, "T64F", 4) != 0) {
        fclose(fp);
        return false;
    }
    size_t data_size = font->hdr.num_chars * font->hdr.cell_height * font->hdr.bytes_per_row;
    font->data = malloc(data_size);
    if (!font->data) {
        fclose(fp);
        return false;
    }
    if (fread(font->data, 1, data_size, fp) != data_size) {
        free(font->data);
        font->data = NULL;
        fclose(fp);
        return false;
    }
    fclose(fp);
    return true;
}

static inline uint16_t blend_pixel(uint16_t bg, uint16_t fg, unsigned alpha15) {
    if (alpha15 == 0) return bg;
    if (alpha15 >= 15) return fg;
    unsigned inv = 15 - alpha15;
    unsigned r = ((((fg >> 11) & 0x1f) * alpha15 + ((bg >> 11) & 0x1f) * inv + 7) / 15);
    unsigned g = ((((fg >> 6) & 0x1f) * alpha15 + ((bg >> 6) & 0x1f) * inv + 7) / 15);
    unsigned b = ((((fg >> 1) & 0x1f) * alpha15 + ((bg >> 1) & 0x1f) * inv + 7) / 15);
    return (uint16_t)((r << 11) | (g << 6) | (b << 1) | 1);
}

/* Flicker-free redraw: each frame is composed in 16-row strips in cached RAM
 * and copied whole into the single scanned-out framebuffer, so the VI never
 * scans a cleared (blank) region mid-redraw. 10 KB instead of a second buffer. */
#define STRIP_ROWS 16
#ifdef T64_STATUS_SMALL
/* The SD-font strip path is never taken in the small plane: no 10 KB strip buffer. */
static uint16_t strip_buf[8] __attribute__((aligned(16)));
#else
static uint16_t strip_buf[STRIP_ROWS * 320] __attribute__((aligned(16)));
#endif
static int strip_y0 = -1; /* -1: draw straight into the framebuffer */
static int strip_h;

static inline volatile uint16_t *pix(int x, int y) {
    if (x < 0 || x >= (int)screen_w || y < 0 || y >= (int)screen_h) return NULL;
    if (strip_y0 >= 0) {
        if (y < strip_y0 || y >= strip_y0 + strip_h) return NULL;
        return &strip_buf[(y - strip_y0) * screen_w + x];
    }
    return (volatile uint16_t *)UncachedAddr(screen->buffer) + y * (screen->stride / 2) + x;
}

static void draw_glyph(int x, int y, char c, uint16_t color, const t64_font_t *font) {
    if (c < font->hdr.first_char || c >= font->hdr.first_char + font->hdr.num_chars)
        c = ' ';
    unsigned idx = (unsigned)(c - font->hdr.first_char);
    const uint8_t *glyph_src = font->data + idx * font->hdr.cell_height * font->hdr.bytes_per_row;
    if (strip_y0 >= 0 && (y >= strip_y0 + strip_h || y + (int)font->hdr.cell_height <= strip_y0))
        return;
    for (unsigned r = 0; r < font->hdr.cell_height; ++r) {
        int py = y + r;
        if (py < 0 || py >= (int)screen_h) continue;
        const uint8_t *row_src = glyph_src + r * font->hdr.bytes_per_row;
        for (unsigned col = 0; col < font->hdr.cell_width; ++col) {
            unsigned b = row_src[col / 2];
            unsigned a = (col % 2 == 0) ? (b >> 4) : (b & 0x0f);
            if (a > 0) {
                volatile uint16_t *d = pix(x + col, py);
                if (d) *d = blend_pixel(*d, color, a);
            }
        }
    }
}

/* Draws text strictly bounded within title-safe margin (clamp right edge at 294) */
static void draw_text(int x, int y, const char *str, uint16_t color, bool bold) {
    if (!screen || !str) return;
    if (!font_loaded) {
        graphics_set_color(((uint32_t)color << 16) | color, 0);
        graphics_draw_text(screen, x, y, str);
        return;
    }
    const t64_font_t *f = (bold && font_bold.data) ? &font_bold : &font_reg;
    const int max_right = 294;
    int cw = f->hdr.cell_width;
    int cols_avail = (max_right - x) / cw;
    if (cols_avail <= 0) return;
    
    size_t len = strlen(str);
    if ((int)len > cols_avail) {
        int print_chars = (cols_avail > 1) ? cols_avail - 1 : cols_avail;
        for (int i = 0; i < print_chars; ++i) {
            draw_glyph(x, y, str[i], color, f);
            x += cw;
        }
        if (cols_avail > 1) {
            draw_glyph(x, y, '.', color, f);
        }
        return;
    }
    while (*str && (x + cw <= max_right)) {
        draw_glyph(x, y, *str, color, f);
        x += cw;
        str++;
    }
}

static void draw_rect(int x, int y, int w, int h, uint16_t color) {
    for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
            volatile uint16_t *d = pix(x + c, y + r);
            if (d) *d = color;
        }
    }
}

static void draw_bar(int x, int y, int w, int h, unsigned cur, unsigned total, uint16_t fg_col, uint16_t bg_col) {
    draw_rect(x, y, w, h, bg_col);
    if (total > 0 && cur > 0) {
        if (cur > total) cur = total;
        int fill_w = (int)(((uint64_t)w * cur) / total);
        if (fill_w > 0)
            draw_rect(x, y, fill_w, h, fg_col);
    }
}

static uint16_t get_phase_color(const char *ph) {
    if (!ph) return COLOR_TEXT_WHITE;
    if (strstr(ph, "IDLE") || strstr(ph, "PASS") || strstr(ph, "DONE") || strstr(ph, "OK")) return ACCENT_PASS;
    if (strstr(ph, "RUN") || strstr(ph, "VERIFY") || strstr(ph, "DECODE") || strstr(ph, "LOAD")) return ACCENT_RUN;
    if (strstr(ph, "FAIL") || strstr(ph, "ERR") || strstr(ph, "CRASH")) return ACCENT_FAIL;
    return COLOR_TEXT_WHITE;
}

static void draw_beat(void) {
    if (!screen) return;
    unsigned n = heartbeat;
    unsigned bsz = mode_is_park ? 8 : 6;
    unsigned bx = 294 - bsz;
    unsigned by = mode_is_park ? 20 : 5;
    uint16_t col = (n & 1u) ? ACCENT_PASS : COLOR_TRACK_BG;
    for (unsigned y = 0; y < bsz; ++y) {
        for (unsigned x = 0; x < bsz; ++x) {
            volatile uint16_t *d = pix(bx + x, by + y);
            if (d) *d = (y == 0 || y == bsz - 1 || x == 0 || x == bsz - 1 || (n & 1u)) ? col : COLOR_BG;
        }
    }
}

unsigned t64_status_framebuffer_bytes(void) {
#ifdef T64_STATUS_SMALL
    return screen ? (screen->stride * screen_h) : (mode_is_park ? (320 * 240 * 2) : (T64_STATUS_SMALL_W * T64_STATUS_SMALL_H * 2));
#else
    return screen ? (screen->stride * screen_h) : (mode_is_park ? (320 * 240 * 2) : (320 * T64_STATUS_BAND_H * 2));
#endif
}

/* Run layout() once per strip and copy each finished strip into the frame.
 * The ROM 8x8 fallback font draws through libdragon graphics, so it keeps the
 * old direct path. */
static void compose(void (*layout)(const void *), const void *arg) {
    screen = display_get();
    if (!font_loaded) {
        draw_rect(0, 0, screen_w, screen_h, COLOR_BG);
        layout(arg);
        display_show(screen);
        return;
    }
    volatile uint16_t *fb = UncachedAddr(screen->buffer);
    unsigned stride = screen->stride / 2;
    for (int y0 = 0; y0 < (int)screen_h; y0 += STRIP_ROWS) {
        strip_y0 = y0;
        strip_h = ((int)screen_h - y0 < STRIP_ROWS) ? (int)screen_h - y0 : STRIP_ROWS;
        for (int i = 0; i < strip_h * (int)screen_w; ++i) strip_buf[i] = COLOR_BG;
        layout(arg);
        strip_y0 = -1;
        for (int r = 0; r < strip_h; ++r)
            memcpy((void *)(fb + (y0 + r) * stride), &strip_buf[r * screen_w], screen_w * 2);
    }
    display_show(screen);
}

typedef struct { const char *park_time, *rom, *sha8, *result; } park_args_t;

static void park_layout(const void *arg) {
    const park_args_t *a = arg;
    const char *park_time = a->park_time, *rom = a->rom, *sha8 = a->sha8, *result = a->result;
    
    int margin_x = 26;
    /* Header (inside title safe area): Line 1 = Name + SHA8, Line 2 = Full Deploy Date/Time */
    draw_text(margin_x, 20, "T64 PARKED", COLOR_TEXT_WHITE, true);
    if (park_time && park_time[0] && strcmp(park_time, "--") != 0) {
        char dep_buf[32];
        if (strlen(park_time) >= 14 && park_time[6] == ' ') {
            /* Format %y%m%d %H:%M:%S -> Deployed YYYY-MM-DD HH:MM */
            snprintf(dep_buf, sizeof(dep_buf), "Deployed 20%.2s-%.2s-%.2s %.5s",
                     park_time, park_time + 2, park_time + 4, park_time + 7);
        } else {
            snprintf(dep_buf, sizeof(dep_buf), "Deployed %s", park_time);
        }
        draw_text(margin_x, 38, dep_buf, COLOR_TEXT_MUTED, false);
    } else {
        draw_text(margin_x, 38, "Standby", COLOR_TEXT_MUTED, false);
    }
    
    /* Separator rule */
    draw_rect(margin_x, 56, 268, 1, COLOR_TRACK_BG);
    
    /* Section 1: STATUS & UPTIME */
    char s[64];
    draw_text(margin_x, 64, "STATUS", COLOR_TEXT_DIM, true);
    draw_text(margin_x + 72, 64, "IDLE (Standby)", ACCENT_PASS, true);
    
    uint32_t sec = TICKS_READ() / TICKS_PER_SECOND;
    snprintf(s, sizeof(s), "%02u:%02u:%02u (%u s)", (unsigned)(sec / 3600), (unsigned)((sec / 60) % 60), (unsigned)(sec % 60), (unsigned)sec);
    draw_text(margin_x, 82, "Uptime", COLOR_TEXT_DIM, false);
    draw_text(margin_x + 72, 82, s, COLOR_TEXT_MUTED, false);
    
    /* Separator rule */
    draw_rect(margin_x, 102, 268, 1, COLOR_TRACK_BG);
    
    /* Section 2: LAST WORKLOAD RUN */
    bool has_real_run = (rom && rom[0] && strncmp(rom, "--", 2) != 0 && strstr(rom, "IDLE") == NULL && strstr(rom, "park") == NULL);
    draw_text(margin_x, 110, "LAST RUN", COLOR_TEXT_DIM, true);
    if (has_real_run) {
        draw_text(margin_x + 72, 110, rom, COLOR_TEXT_WHITE, true);
        draw_text(margin_x, 128, "Result", COLOR_TEXT_DIM, false);
        const char *res = (result && result[0]) ? result : "UNKNOWN";
        draw_text(margin_x + 72, 128, res, get_phase_color(res), true);
        draw_text(margin_x + 140, 128, "SHA8:", COLOR_TEXT_DIM, false);
        draw_text(margin_x + 185, 128, (sha8 && sha8[0]) ? sha8 : "--", COLOR_TEXT_WHITE, false);
        draw_text(margin_x, 146, "Ended", COLOR_TEXT_DIM, false);
        draw_text(margin_x + 72, 146, (park_time && park_time[0]) ? park_time : "--", COLOR_TEXT_MUTED, false);
        draw_text(margin_x, 164, "Perf", COLOR_TEXT_DIM, false);
        draw_text(margin_x + 72, 164, "--", COLOR_TEXT_MUTED, false);
    } else {
        draw_text(margin_x + 72, 110, "no run recorded", COLOR_TEXT_MUTED, false);
        draw_text(margin_x, 128, "Result", COLOR_TEXT_DIM, false);
        draw_text(margin_x + 72, 128, "--", COLOR_TEXT_MUTED, false);
        draw_text(margin_x, 146, "Ended", COLOR_TEXT_DIM, false);
        draw_text(margin_x + 72, 146, "--", COLOR_TEXT_MUTED, false);
        draw_text(margin_x, 164, "Perf", COLOR_TEXT_DIM, false);
        draw_text(margin_x + 72, 164, "--", COLOR_TEXT_MUTED, false);
    }
    
    /* Separator rule */
    draw_rect(margin_x, 184, 268, 1, COLOR_TRACK_BG);
    
    /* Section 3: ENVIRONMENT & STORAGE */
    draw_text(margin_x, 192, "SYSTEM", COLOR_TEXT_DIM, true);
    draw_text(margin_x + 72, 192, font_status_msg, font_loaded ? ACCENT_PASS : COLOR_TEXT_MUTED, false);
    
    draw_text(margin_x, 210, "Park ROM", COLOR_TEXT_DIM, false);
    draw_text(margin_x + 72, 210, (const char *)marker, COLOR_TEXT_DIM, false);
    draw_text(margin_x + 160, 210, "FB: 153.6KB", COLOR_TEXT_DIM, false);
    
    draw_beat();
}

static void draw_park_full(const char *park_time, const char *rom, const char *sha8, const char *result) {
    park_args_t a = {park_time, rom, sha8, result};
    compose(park_layout, &a);
}

static void boot_layout(const void *arg) {
    (void)arg;
    int margin_x = 26;
    draw_text(margin_x, 5, heading, COLOR_TEXT_WHITE, true);
    const char *time_part = (strlen(deploy_stamp) >= 19) ? deploy_stamp + 11 : deploy_stamp;
    draw_text(margin_x + 195, 5, time_part, COLOR_TEXT_DIM, false);
    draw_text(margin_x, 20, "BOOT", COLOR_TEXT_WHITE, true);
    draw_beat();
}

#ifdef T64_STATUS_SMALL
/* Opt-in 160x32 plane, ROM 8x8 font (20 columns): row 1 state + token index,
 * row 2 ms/token, then a progress bar. Redrawn between tokens only. */
static void small_boot_layout(const void *arg) {
    (void)arg;
    draw_text(2, 1, "BOOT", COLOR_TEXT_WHITE, true);
}

static void small_layout(const void *arg) {
    const t64_status_data *d = arg;
    char s[24];
    draw_text(2, 1, phase_str, get_phase_color(d->phase), true);
    int n = snprintf(s, sizeof(s), "%u/%u", d->token, d->tokens);
    draw_text((int)screen_w - 2 - 8 * n, 1, s, COLOR_TEXT_MUTED, false);
    if (d->measured_tokens > 0 && d->total_ticks > 0) {
        double ms_tok = (double)d->total_ticks / (d->measured_tokens * (TICKS_PER_SECOND / 1000.0));
        snprintf(s, sizeof(s), "%.1f ms/t", ms_tok);
    } else {
        snprintf(s, sizeof(s), "-- ms/t");
    }
    draw_text(2, 11, s, COLOR_TEXT_MUTED, false);
    draw_bar(2, 22, (int)screen_w - 4, 6, d->token, d->tokens, get_phase_color(d->phase), COLOR_TRACK_BG);
}
#endif

void t64_status_init_mode(const char *rom, const char *sha8, bool is_park) {
    (void)marker[0];
    mode_is_park = is_park;
    screen_w = 320;
    screen_h = is_park ? 240 : T64_STATUS_BAND_H;
#ifdef T64_STATUS_SMALL
    if (!is_park) { screen_w = T64_STATUS_SMALL_W; screen_h = T64_STATUS_SMALL_H; }
#endif
    
    /* VI Settings:
     * Full Park mode: standard 320x240 NTSC active field (lines 34..274).
     * Workload mode: 320xT64_STATUS_BAND_H HUD band shown 1:1 (vi_band_1to1):
     * V_VIDEO is narrowed to the band, so scanlines outside it are hardware
     * blanking and no stale memory is ever scanned out.
     */
    const resolution_t res = {screen_w, screen_h, false};
    display_init(res, DEPTH_16_BPP, 1, GAMMA_NONE, FILTERS_RESAMPLE);
    /* libdragon's RSP init calls console_init(), which does
     * display_close() + display_init(640x240, 2 buffers) - 614 KB of heap, and
     * leaves the console rendering every printf into the display.  Take the
     * console off the display: a printf during the run must not re-init it
     * (that allocation no longer fits once the model owns the heap). */
    console_set_render_mode(RENDER_MANUAL);
#ifndef T64_STATUS_SMALL
    if (!is_park) vi_band_1to1(screen_h);
#endif
    
    wait_ms(2000);
#ifdef T64_STATUS_FONTS_ROMFS
    /* Emulator layout checks: fonts come from the ROM's DFS (no SD card in Ares). */
    bool sdfs_ok = dfs_init(DFS_DEFAULT_LOCATION) == DFS_ESUCCESS;
#define T64_FONT_ROOT "rom:/fonts/sf-mono/"
#else
    bool sdfs_ok = debug_init_sdfs("sd:/", -1);
#define T64_FONT_ROOT "sd:/fonts/sf-mono/"
#endif
    
    const char *reg_name = is_park ? T64_FONT_ROOT "sf_mono_regular_8x16.bin" : T64_FONT_ROOT "sf_mono_regular_7x14.bin";
    const char *bold_name = is_park ? T64_FONT_ROOT "sf_mono_semibold_8x16.bin" : T64_FONT_ROOT "sf_mono_semibold_7x14.bin";
    
#ifdef T64_STATUS_SMALL
    if (!is_park) {
        snprintf(font_status_msg, sizeof(font_status_msg), "ROM 8x8 small");
        graphics_set_default_font();
    } else
#endif
    if (sdfs_ok) {
        font_loaded = load_sd_font(reg_name, &font_reg);
        if (font_loaded) {
            load_sd_font(bold_name, &font_bold);
            snprintf(font_status_msg, sizeof(font_status_msg), "SD: SF Mono %s AA", is_park ? "8x16" : "7x14");
        } else {
            snprintf(font_status_msg, sizeof(font_status_msg), "SD: Font file missing");
            graphics_set_default_font();
        }
    } else {
        snprintf(font_status_msg, sizeof(font_status_msg), "SD: Mount failed");
        graphics_set_default_font();
    }
    /* Park mode: fonts are now in RAM; unmount so the SC64 releases the SD
     * card to the host (sc64deployer sd ...). Workload ROMs keep their mount. */
    if (is_park) {
        if (sdfs_ok) debug_close_sdfs();
        park_release_sd_card();
    }

    if (workload_hdr.magic[0] == 'T' && workload_hdr.magic[7] == '1' && workload_hdr.deploy_time[0] != '0') {
        snprintf(deploy_stamp, sizeof(deploy_stamp), "%.19s", workload_hdr.deploy_time);
    } else {
        deploy_stamp[0] = '\0';
    }
    
    snprintf(heading, sizeof(heading), "%.14s  %.8s", rom ? rom : "t64", sha8 ? sha8 : "00000000");
    snprintf(phase_str, sizeof(phase_str), "BOOT");
    
    if (is_park) {
        draw_park_full(deploy_stamp, rom, sha8, "BOOT");
    } else {
#ifdef T64_STATUS_SMALL
        compose(small_boot_layout, NULL);
#else
        compose(boot_layout, NULL);
#endif
    }
    
    screen_ready = 1;
    
    timer_init();
    beat_timer = new_timer(TIMER_TICKS(1000000), TF_CONTINUOUS, beat);
    
#ifndef T64_STATUS_NO_SCREENSHOTS
    usb_ready = debug_init_usblog();
    t64_status_screenshot();
#endif
}

void t64_status_init(const char *rom, const char *sha8) {
    bool is_park = (rom && (strstr(rom, "park") != NULL || strstr(rom, "IDLE") != NULL || strstr(rom, "idle") != NULL));
    t64_status_init_mode(rom, sha8, is_park);
}

int t64_status_screenshot(void) {
#ifdef T64_STATUS_NO_SCREENSHOTS
    return 0;
#else
    if (!screen_ready || !usb_ready || screenshot_busy || !screen) return 0;
    screenshot_busy = 1;
    uint32_t width = screen_w;
    uint32_t height = screen_h;
    uint32_t stride = screen->stride;
    
    uint32_t header[4];
    header[0] = DATATYPE_SCREENSHOT;
    header[1] = 2;
    header[2] = width;
    header[3] = height;
    
    data_cache_hit_writeback(screen->buffer, stride * height);
    uint32_t start = TICKS_READ();
    usb_write(DATATYPE_HEADER, header, sizeof(header));
    usb_write(DATATYPE_SCREENSHOT, screen->buffer, stride * height);
    debugf("T64STATUS,SCREEN,phase=%s,width=%u,height=%u,ticks=%u\n",
           phase_str, (unsigned)width, (unsigned)height, (unsigned)(TICKS_READ() - start));
    screenshot_busy = 0;
    return 1;
#endif
}

/* Word-wrapped tail of d->text: the last TAIL_LINES lines, newest at the bottom.
 * Built once per update (not per strip). Newlines break lines, runs of blanks
 * collapse, UTF-8 and control bytes become '?' / ' '. */
static char tail_ring[TAIL_LINES][TAIL_COLS_MAX + 1];
static unsigned tail_total;

static void tail_flush(char *cur, unsigned *col) {
    memcpy(tail_ring[tail_total % TAIL_LINES], cur, *col);
    tail_ring[tail_total % TAIL_LINES][*col] = '\0';
    tail_total++;
    *col = 0;
}

static void tail_wrap(const char *text, unsigned cols) {
    char src[TAIL_SRC_MAX + 1];
    char cur[TAIL_COLS_MAX + 1];
    unsigned n = 0, col = 0;
    bool pending_space = false;
    tail_total = 0;
    if (!text) return;
    if (cols > TAIL_COLS_MAX) cols = TAIL_COLS_MAX;
    if (cols < 4) return;

    size_t len = strlen(text), start = len > TAIL_SRC_MAX ? len - TAIL_SRC_MAX : 0;
    bool cut = start > 0;
    for (size_t i = start; i < len; ++i) {
        unsigned char c = (unsigned char)text[i];
        if (cut) { /* drop the partial word at the cut */
            if (c != ' ' && c != '\n') continue;
            cut = false;
        }
        if (c >= 0x80 && c < 0xc0) continue; /* UTF-8 continuation */
        if (c >= 0xc0 || c == 0x7f) c = '?';
        else if (c == '\r') continue;
        else if (c != '\n' && c < 0x20) c = ' ';
        src[n++] = (char)c;
    }
    src[n] = '\0';

    for (unsigned i = 0; i < n;) {
        char c = src[i];
        if (c == '\n') { if (col) tail_flush(cur, &col); pending_space = false; i++; continue; }
        if (c == ' ') { if (col) pending_space = true; i++; continue; }
        unsigned w = 0;
        while (i + w < n && src[i + w] != ' ' && src[i + w] != '\n') w++;
        if (col && col + (pending_space ? 1u : 0u) + w > cols) tail_flush(cur, &col);
        if (col && pending_space) cur[col++] = ' ';
        pending_space = false;
        while (w) { /* words longer than a line are split */
            unsigned take = w < cols - col ? w : cols - col;
            memcpy(cur + col, src + i, take);
            col += take; i += take; w -= take;
            if (w) tail_flush(cur, &col);
        }
    }
    if (col) tail_flush(cur, &col);
}

/* Workload band (320 x T64_STATUS_BAND_H, shown 1:1). 7x14 font, 14 px pitch:
 *   y=4   heading (ROM + sha8) + deploy time
 *   y=20  phase, Tokens n / N, ms/t
 *   y=36  progress bar
 *   y=46+ wrapped text tail (TAIL_LINES lines), or the metrics row without text */
static void workload_layout(const void *arg) {
    const t64_status_data *d = arg;
    uint16_t ph_color = get_phase_color(d->phase);
    int margin_x = 26;
    draw_text(margin_x, 4, heading, COLOR_TEXT_WHITE, true);
    const char *time_part = (strlen(deploy_stamp) >= 19) ? deploy_stamp + 11 : deploy_stamp;
    draw_text(margin_x + 195, 4, time_part, COLOR_TEXT_DIM, false);

    char s[64];
    draw_text(margin_x, 20, phase_str, ph_color, true);
    snprintf(s, sizeof(s), "Tokens: %u / %u", d->token, d->tokens);
    draw_text(margin_x + 75, 20, s, COLOR_TEXT_MUTED, false);

    draw_bar(margin_x, 36, 268, 6, d->token, d->tokens, ph_color, COLOR_TRACK_BG);

    bool have_ms = d->measured_tokens > 0 && d->total_ticks > 0;
    double ms_tok = have_ms ? (double)d->total_ticks / (d->measured_tokens * (TICKS_PER_SECOND / 1000.0)) : 0.0;

    if (d->text && d->text[0]) {
        int cw = font_loaded ? (int)font_reg.hdr.cell_width : 8;
        if (have_ms) {
            int n = snprintf(s, sizeof(s), "%.0f ms/t", ms_tok);
            draw_text(294 - n * cw, 20, s, COLOR_TEXT_DIM, false);
        }
        unsigned first = tail_total > TAIL_LINES ? tail_total - TAIL_LINES : 0;
        for (unsigned i = first; i < tail_total; ++i)
            draw_text(margin_x, 46 + (int)(i - first) * TAIL_PITCH, tail_ring[i % TAIL_LINES],
                      i + 1 == tail_total ? COLOR_TEXT_WHITE : COLOR_TEXT_MUTED, false);
        draw_beat();
        return;
    }

    /* No text: metrics row (P:, ms/t, PI MB/t, verification) */
    if (d->prompts > 0) {
        char col_p[16];
        snprintf(col_p, sizeof(col_p), "P:%u/%u", d->prompt, d->prompts);
        draw_text(26, 47, col_p, COLOR_TEXT_MUTED, false);
    }
    char col_ms[16], col_pi[16];
    if (have_ms)
        snprintf(col_ms, sizeof(col_ms), "%.1f ms/t", ms_tok);
    else
        snprintf(col_ms, sizeof(col_ms), "-- ms/t");
    int ms_x = (d->prompts > 0) ? 74 : 26;
    int pi_x = (d->prompts > 0) ? 166 : 135;
    draw_text(ms_x, 47, col_ms, COLOR_TEXT_MUTED, false);

    if (d->pi_bytes > 0 && d->measured_tokens > 0) {
        double pi_mb = (double)d->pi_bytes / (d->measured_tokens * (1024.0 * 1024.0));
        snprintf(col_pi, sizeof(col_pi), "PI:%.1fM", pi_mb);
    } else {
        snprintf(col_pi, sizeof(col_pi), "PI:--");
    }
    draw_text(pi_x, 47, col_pi, COLOR_TEXT_MUTED, false);

    const char *ver = d->verification ? d->verification : "PENDING";
    draw_text(245, 47, ver, get_phase_color(ver), true);

    draw_beat();
}

void t64_status_update(const t64_status_data *d) {
    if (!screen_ready) return;
    
    snprintf(phase_str, sizeof(phase_str), "%.16s", d->phase ? d->phase : "RUN");
    if (mode_is_park) {
        draw_park_full(deploy_stamp, heading, phase_str, d->reason ? d->reason : phase_str);
    } else {
#ifdef T64_STATUS_SMALL
        compose(small_layout, d);
#else
        if (d->text) {
            int cw = font_loaded ? (int)font_reg.hdr.cell_width : 8;
            tail_wrap(d->text, (unsigned)((294 - 26) / cw));
        }
        compose(workload_layout, d);
#endif

#ifndef T64_STATUS_NO_SCREENSHOTS
        static int snap_mid_taken = 0;
        static int snap_done_taken = 0;
        if (!snap_mid_taken && d->tokens > 0 && d->token == (d->tokens / 2)) {
            snap_mid_taken = 1;
            t64_status_screenshot();
        }
        if (!snap_done_taken && (strcmp(phase_str, "DONE") == 0 || strcmp(phase_str, "FAILED") == 0)) {
            snap_done_taken = 1;
            t64_status_screenshot();
        }
#endif
    }
}

void t64_status_idle(const char *park_time, const char *rom, const char *sha8, const char *result) {
    if (!screen_ready)
        t64_status_init_mode("park", sha8 ? sha8 : "00000000", true);
        
    snprintf(phase_str, sizeof(phase_str), "IDLE");
    draw_park_full(park_time, rom, sha8, result);
    
#ifndef T64_STATUS_NO_SCREENSHOTS
    static int idle_snap_count = 0;
    if (idle_snap_count < 2) {
        idle_snap_count++;
        t64_status_screenshot();
    }
#endif
}

void t64_status_crash(const char *kind, int code, uint32_t epc) {
    if (!screen_ready || crash_busy) return;
    crash_busy = 1;
    /* `screen` was already handed to display_show(); showing it again asserts
     * ("display_show called again on the same display") and that second assert
     * replaced the real crash in the USB log. Take a fresh buffer without
     * blocking (we may be in an exception path); if none is free, skip the TV
     * and keep the USB crash record. (t64-lead 2026-12-01) */
    {
        surface_t *fresh = display_try_get();
        if (!fresh) { crash_busy = 0; return; }
        screen = fresh;
        /* display_try_get() hands back the next (unallocated) slot when the
         * only buffer is still being scanned out; drawing into it faults. */
        if (!screen->buffer) { crash_busy = 0; return; }
    }
    snprintf(phase_str, sizeof(phase_str), "CRASH");
    int margin_x = 26;
    int margin_y = mode_is_park ? 20 : 5;
#ifdef T64_STATUS_SMALL
    if (!mode_is_park) { margin_x = 2; margin_y = 0; }
#endif
    
    draw_rect(margin_x, margin_y + 16, screen_w - margin_x - 30, screen_h - margin_y - 18, 0x8001);
    char s[48];
    snprintf(s, sizeof(s), "CRASH: %s code=%d", kind ? kind : "EXC", code);
    draw_text(margin_x + 4, margin_y + 20, s, COLOR_TEXT_WHITE, true);
    snprintf(s, sizeof(s), "EPC: 0x%08X", (unsigned)epc);
    draw_text(margin_x + 4, margin_y + 36, s, COLOR_TEXT_WHITE, false);
    
    display_show(screen);
#ifndef T64_STATUS_NO_SCREENSHOTS
    t64_status_screenshot();
#endif
    crash_busy = 0;
}

void t64_status_close(void) {
    if (!screen_ready) return;
    if (beat_timer) {
        delete_timer(beat_timer);
        beat_timer = NULL;
    }
    if (font_reg.data) {
        free(font_reg.data);
        font_reg.data = NULL;
    }
    if (font_bold.data) {
        free(font_bold.data);
        font_bold.data = NULL;
    }
    display_close();
    screen_ready = 0;
    screen = NULL;
}
