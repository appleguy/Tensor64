#include "t64_status.h"
#include <libdragon.h>
#include <usb.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static volatile t64_workload_header_t workload_hdr __attribute__((used, section(".data"))) = {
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

static void draw_glyph(int x, int y, char c, uint16_t color, const t64_font_t *font) {
    if (c < font->hdr.first_char || c >= font->hdr.first_char + font->hdr.num_chars)
        c = ' ';
    unsigned idx = (unsigned)(c - font->hdr.first_char);
    const uint8_t *glyph_src = font->data + idx * font->hdr.cell_height * font->hdr.bytes_per_row;
    volatile uint16_t *buf = UncachedAddr(screen->buffer);
    unsigned stride = screen->stride / 2;
    
    for (unsigned r = 0; r < font->hdr.cell_height; ++r) {
        int py = y + r;
        if (py < 0 || py >= (int)screen_h) continue;
        const uint8_t *row_src = glyph_src + r * font->hdr.bytes_per_row;
        for (unsigned col = 0; col < font->hdr.cell_width; ++col) {
            int px = x + col;
            if (px < 0 || px >= (int)screen_w) continue;
            unsigned b = row_src[col / 2];
            unsigned a = (col % 2 == 0) ? (b >> 4) : (b & 0x0f);
            if (a > 0) {
                unsigned offset = py * stride + px;
                buf[offset] = blend_pixel(buf[offset], color, a);
            }
        }
    }
}

/* Draws text strictly bounded within title-safe margin (clamp right edge at 294) */
static void draw_text(int x, int y, const char *str, uint16_t color, bool bold) {
    if (!font_loaded) {
        graphics_set_color(((uint32_t)color << 16) | color, 0);
        graphics_draw_text(screen, x, y, str);
        return;
    }
    const t64_font_t *f = (bold && font_bold.data) ? &font_bold : &font_reg;
    const int max_right = 294;
    while (*str) {
        if (x + f->hdr.cell_width > max_right) {
            if (x + f->hdr.cell_width <= (int)screen_w - 6)
                draw_glyph(x, y, '.', color, f);
            break;
        }
        draw_glyph(x, y, *str, color, f);
        x += f->hdr.cell_width;
        str++;
    }
}

static void draw_rect(int x, int y, int w, int h, uint16_t color) {
    volatile uint16_t *buf = UncachedAddr(screen->buffer);
    unsigned stride = screen->stride / 2;
    for (int r = 0; r < h; ++r) {
        int py = y + r;
        if (py < 0 || py >= (int)screen_h) continue;
        for (int c = 0; c < w; ++c) {
            int px = x + c;
            if (px < 0 || px >= (int)screen_w) continue;
            buf[py * stride + px] = color;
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
    if (strstr(ph, "IDLE") || strstr(ph, "PASS") || strstr(ph, "DONE")) return ACCENT_PASS;
    if (strstr(ph, "RUN") || strstr(ph, "VERIFY")) return ACCENT_RUN;
    if (strstr(ph, "FAIL") || strstr(ph, "ERR") || strstr(ph, "CRASH")) return ACCENT_FAIL;
    return COLOR_TEXT_WHITE;
}

static void draw_beat(void) {
    volatile uint16_t *pixels = UncachedAddr(screen->buffer);
    unsigned stride = screen->stride / 2;
    unsigned n = heartbeat;
    unsigned bx = screen_w - (mode_is_park ? 34 : 32);
    unsigned by = mode_is_park ? 22 : 6;
    unsigned bsz = mode_is_park ? 8 : 6;
    uint16_t col = (n & 1u) ? ACCENT_PASS : COLOR_TRACK_BG;
    for (unsigned y = 0; y < bsz; ++y)
        for (unsigned x = 0; x < bsz; ++x)
            pixels[(by + y) * stride + bx + x] =
                (y == 0 || y == bsz - 1 || x == 0 || x == bsz - 1 || (n & 1u)) ? col : COLOR_BG;
}

unsigned t64_status_framebuffer_bytes(void) {
    return screen ? (screen->stride * screen_h) : (mode_is_park ? (320 * 240 * 2) : (320 * 64 * 2));
}

void t64_status_init_mode(const char *rom, const char *sha8, bool is_park) {
    (void)marker[0];
    mode_is_park = is_park;
    screen_w = 320;
    screen_h = is_park ? 240 : 64;
    
    /* VI Settings:
     * Full Park mode: standard 320x240 NTSC active field (lines 34..274).
     * Workload mode: 320x64 compact HUD band. Libdragon configures VI_V_VIDEO
     * to scan only active lines (122..186); scanlines outside the band remain in
     * hardware blanking (0/7.5 IRE pure black), preventing stale memory artifacts on TV.
     */
    const resolution_t res = {screen_w, screen_h, false};
    display_init(res, DEPTH_16_BPP, 1, GAMMA_NONE, FILTERS_RESAMPLE);
    screen = display_get();
    graphics_fill_screen(screen, COLOR_BG);
    
    debug_init_sdfs("sd:/", -1);
    
    const char *reg_name = is_park ? "sd:/fonts/sf-mono/sf_mono_regular_8x16.bin" : "sd:/fonts/sf-mono/sf_mono_regular_7x14.bin";
    const char *bold_name = is_park ? "sd:/fonts/sf-mono/sf_mono_semibold_8x16.bin" : "sd:/fonts/sf-mono/sf_mono_semibold_7x14.bin";
    
    font_loaded = load_sd_font(reg_name, &font_reg);
    if (font_loaded) {
        load_sd_font(bold_name, &font_bold);
    } else {
        graphics_set_default_font();
    }
    
    if (workload_hdr.magic[0] == 'T' && workload_hdr.magic[7] == '1' && workload_hdr.deploy_time[0] != '0') {
        snprintf(deploy_stamp, sizeof(deploy_stamp), "%.19s", workload_hdr.deploy_time);
    } else {
        snprintf(deploy_stamp, sizeof(deploy_stamp), "2026-11-11 14:20:00");
    }
    
    snprintf(heading, sizeof(heading), "%.14s  %.8s", rom, sha8);
    snprintf(phase_str, sizeof(phase_str), "BOOT");
    
    int margin_x = 26;
    int margin_y = is_park ? 20 : 5;
    
    draw_text(margin_x, margin_y, heading, COLOR_TEXT_WHITE, true);
    if (is_park) {
        draw_text(margin_x + 130, margin_y, deploy_stamp, COLOR_TEXT_MUTED, false);
        draw_text(margin_x, margin_y + 26, "STATUS:", COLOR_TEXT_MUTED, false);
        draw_text(margin_x + 64, margin_y + 26, "BOOT", COLOR_TEXT_WHITE, true);
    } else {
        draw_text(margin_x, margin_y + 15, "BOOT", COLOR_TEXT_WHITE, true);
        draw_text(margin_x + 140, margin_y + 15, deploy_stamp, COLOR_TEXT_MUTED, false);
    }
    
    draw_beat();
    display_show(screen);
    screen_ready = 1;
    
    timer_init();
    beat_timer = new_timer(TIMER_TICKS(1000000), TF_CONTINUOUS, beat);
    
#ifndef T64_STATUS_NO_SCREENSHOTS
    usb_ready = debug_init_usblog();
    t64_status_screenshot();
#endif
}

void t64_status_init(const char *rom, const char *sha8) {
    bool is_park = (rom && strstr(rom, "park") != NULL);
    t64_status_init_mode(rom, sha8, is_park);
}

int t64_status_screenshot(void) {
#ifdef T64_STATUS_NO_SCREENSHOTS
    return 0;
#else
    if (!screen_ready || !usb_ready || screenshot_busy) return 0;
    screenshot_busy = 1;
    uint32_t width = screen_w;
    uint32_t height = screen_h;
    uint32_t stride = screen->stride;
    
    uint32_t header[4];
    header[0] = __builtin_bswap32(DATATYPE_SCREENSHOT);
    header[1] = __builtin_bswap32(2);
    header[2] = __builtin_bswap32(width);
    header[3] = __builtin_bswap32(height);
    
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

void t64_status_update(const t64_status_data *d) {
    if (!screen_ready || !screen) return;
    
    snprintf(phase_str, sizeof(phase_str), "%.16s", d->phase ? d->phase : "RUN");
    uint16_t ph_color = get_phase_color(d->phase);
    
    int margin_x = 26;
    
    if (mode_is_park) {
        int margin_y = 20;
        draw_rect(margin_x, margin_y + 24, screen_w - margin_x - 36, screen_h - margin_y - 28, COLOR_BG);
        
        char s[64];
        draw_text(margin_x, margin_y + 26, "STATUS:", COLOR_TEXT_MUTED, false);
        draw_text(margin_x + 64, margin_y + 26, phase_str, ph_color, true);
        if (d->reason && d->reason[0])
            draw_text(margin_x + 160, margin_y + 26, d->reason, COLOR_TEXT_MUTED, false);
            
        snprintf(s, sizeof(s), "Tokens:  %u / %u", d->token, d->tokens);
        draw_text(margin_x, margin_y + 50, s, COLOR_TEXT_WHITE, false);
        draw_bar(margin_x + 160, margin_y + 53, 100, 8, d->token, d->tokens, ph_color, COLOR_TRACK_BG);
        
        snprintf(s, sizeof(s), "Prompts: %u / %u", d->prompt, d->prompts);
        draw_text(margin_x, margin_y + 70, s, COLOR_TEXT_WHITE, false);
        draw_bar(margin_x + 160, margin_y + 73, 100, 8, d->prompt, d->prompts, ph_color, COLOR_TRACK_BG);
        
        if (d->measured_tokens > 0 && d->total_ticks > 0) {
            double ms_tok = (double)d->total_ticks / (d->measured_tokens * (TICKS_PER_SECOND / 1000.0));
            double tok_s = ms_tok > 0 ? (1000.0 / ms_tok) : 0.0;
            snprintf(s, sizeof(s), "Speed:   %.1f ms/tok (%.1f tok/s)", ms_tok, tok_s);
            draw_text(margin_x, margin_y + 98, s, COLOR_TEXT_MUTED, false);
        }
        
        if (d->pi_bytes > 0 && d->measured_tokens > 0) {
            double pi_mb = (double)d->pi_bytes / (d->measured_tokens * (1024.0 * 1024.0));
            snprintf(s, sizeof(s), "PI:      %.2f MB/tok", pi_mb);
            draw_text(margin_x, margin_y + 118, s, COLOR_TEXT_MUTED, false);
        }
        
        if (d->verification && d->verification[0]) {
            uint16_t vcol = get_phase_color(d->verification);
            snprintf(s, sizeof(s), "Verify:  %.24s", d->verification);
            draw_text(margin_x, margin_y + 146, s, vcol, true);
        }
    } else {
        /* Workload 320x64 strip: non-overlapping fixed pitch with dedicated bar row */
        draw_rect(margin_x, 19, screen_w - margin_x - 32, 45, COLOR_BG);
        
        /* Row 1 (y = 20): Phase + Tokens + Deploy time */
        char s[64];
        draw_text(margin_x, 20, phase_str, ph_color, true);
        snprintf(s, sizeof(s), "Tokens %u/%u", d->token, d->tokens);
        draw_text(margin_x + 35, 20, s, COLOR_TEXT_MUTED, false);
        draw_text(margin_x + 140, 20, deploy_stamp, COLOR_TEXT_DIM, false);
        
        /* Row 2 (y = 35): Dedicated full-width progress bar */
        draw_bar(margin_x, 37, 268, 6, d->token, d->tokens, ph_color, COLOR_TRACK_BG);
        
        /* Row 3 (y = 47): Metrics & verify result */
        if (d->measured_tokens > 0 && d->total_ticks > 0) {
            double ms_tok = (double)d->total_ticks / (d->measured_tokens * (TICKS_PER_SECOND / 1000.0));
            double pi_mb = (d->pi_bytes > 0) ? (double)d->pi_bytes / (d->measured_tokens * (1024.0 * 1024.0)) : 0.0;
            snprintf(s, sizeof(s), "P:%u/%u  %.1fms/t  PI:%.1fM/t  %.7s",
                     d->prompt, d->prompts, ms_tok, pi_mb, d->verification ? d->verification : "PENDING");
        } else {
            snprintf(s, sizeof(s), "P:%u/%u  Verify: %.12s",
                     d->prompt, d->prompts, d->verification ? d->verification : "PENDING");
        }
        draw_text(margin_x, 47, s, COLOR_TEXT_MUTED, false);
    }
    
    draw_beat();
    display_show(screen);
}

void t64_status_idle(const char *park_time, const char *rom, const char *sha8, const char *result) {
    if (!screen_ready)
        t64_status_init_mode("park", sha8 ? sha8 : "00000000", true);
        
    snprintf(phase_str, sizeof(phase_str), "IDLE");
    int margin_x = 26;
    int margin_y = mode_is_park ? 20 : 5;
    
    draw_rect(0, 0, screen_w, screen_h, COLOR_BG);
    
    snprintf(heading, sizeof(heading), "%.14s  %.8s", rom ? rom : "park", sha8 ? sha8 : "");
    draw_text(margin_x, margin_y, heading, COLOR_TEXT_WHITE, true);
    if (park_time && park_time[0])
        draw_text(margin_x + 130, margin_y, park_time, COLOR_TEXT_MUTED, false);
    else
        draw_text(margin_x + 130, margin_y, deploy_stamp, COLOR_TEXT_MUTED, false);
        
    draw_text(margin_x, margin_y + 26, "STATUS:", COLOR_TEXT_MUTED, false);
    draw_text(margin_x + 64, margin_y + 26, "IDLE", ACCENT_PASS, true);
    
    char s[48];
    if (result && result[0]) {
        snprintf(s, sizeof(s), "Last Result: %.24s", result);
        draw_text(margin_x, margin_y + 54, s, get_phase_color(result), false);
    }
    draw_text(margin_x, margin_y + 76, "Standby: ready for workload run", COLOR_TEXT_DIM, false);
    
    draw_beat();
    display_show(screen);
#ifndef T64_STATUS_NO_SCREENSHOTS
    t64_status_screenshot();
#endif
}

void t64_status_crash(const char *kind, int code, uint32_t epc) {
    if (!screen_ready || crash_busy) return;
    crash_busy = 1;
    snprintf(phase_str, sizeof(phase_str), "CRASH");
    int margin_x = 26;
    int margin_y = mode_is_park ? 20 : 5;
    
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
