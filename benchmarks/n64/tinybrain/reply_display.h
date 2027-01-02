#ifndef TB_REPLY_DISPLAY_H
#define TB_REPLY_DISPLAY_H

/* This is included only by the guest UI. The I/O paths call the hook after
 * starting work, before entering their normal wait. */
static surface_t *reply_surface;
static char pending_text[128];
static unsigned pending_bytes, reply_x, reply_y;
static uint64_t draw_ticks, overlap_ticks;

static void tb_reply_display_char(char ch)
{
    if (ch == '\n' || reply_x + 8u > 312u) {
        reply_x = 8;
        reply_y += 8;
        if (reply_y + 8u > 232u) {
            graphics_fill_screen(reply_surface, 0);
            reply_y = 8;
        }
        if (ch == '\n')
            return;
    }
    if ((unsigned char)ch >= 32u) {
        graphics_draw_character(reply_surface, reply_x, reply_y, ch);
        reply_x += 8;
    }
}

static void tb_reply_display_text(const char *s)
{
    while (*s)
        tb_reply_display_char(*s++);
}

static void tb_reply_display_restore_console(void)
{
    if (!reply_surface)
        return;
    display_close();
    reply_surface = NULL;
    pending_bytes = 0;
    console_init();
    console_set_render_mode(RENDER_MANUAL);
}

static void tb_reply_display_begin(const char *title, const char *question)
{
    tb_reply_display_restore_console();
    console_close();
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE);
    reply_surface = display_get();
    graphics_fill_screen(reply_surface, 0);
    graphics_set_color(graphics_make_color(255, 255, 255, 255), 0);
    reply_x = reply_y = 8;
    pending_bytes = 0;
    draw_ticks = overlap_ticks = 0;
    tb_reply_display_text(title);
    tb_reply_display_text("\n");
    tb_reply_display_text(question);
    tb_reply_display_text("\n\n");
    display_show(reply_surface);
}

static uint64_t tb_reply_draw_pending(void)
{
    if (!pending_bytes)
        return 0;
    const uint64_t start = get_ticks();
    for (unsigned i = 0; i < pending_bytes; ++i)
        tb_reply_display_char(pending_text[i]);
    pending_bytes = 0;
    const uint64_t elapsed = get_ticks() - start;
    draw_ticks += elapsed;
    return elapsed;
}

void tb_reply_draw_during_io(void)
{
    overlap_ticks += tb_reply_draw_pending();
}

static void tb_reply_display_queue(const char *piece, unsigned bytes)
{
    tb_reply_draw_pending();
    memcpy(pending_text, piece, bytes);
    pending_bytes = bytes;
}

static uint64_t tb_reply_draw_ticks(void) { return draw_ticks; }
static uint64_t tb_reply_overlap_ticks(void) { return overlap_ticks; }

#endif
