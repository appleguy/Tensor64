typedef struct { uint32_t lo, current, hi; } vi_stamp;
typedef struct {
    vi_stamp beam;
    uint32_t origin, control, width, v_start, v_sync, x_scale, y_scale, h_start;
} vi_config;

#define VIDEO_REG(off) (*(volatile uint32_t *)(0xa4400000u + (off)))

static inline vi_stamp vi_sample(void)
{
    vi_stamp s;
    s.lo = count_read();
    s.current = VIDEO_REG(0x10);
    s.hi = count_read();
    return s;
}

/* Bit 0 is field parity. Match the half-line pair with either parity. */
static bool vi_gate(unsigned desired, vi_stamp *last)
{
    const uint32_t start = count_read();
    do {
        *last = vi_sample();
        if ((last->current & 0x3feu) == desired)
            return true;
    } while ((uint32_t)(last->hi - start) < TICKS_FROM_MS(65));
    return false;
}

static vi_config vi_capture(void)
{
    vi_config v;
    v.beam = vi_sample();
    v.origin = VIDEO_REG(0x04);
    v.control = VIDEO_REG(0x00);
    v.width = VIDEO_REG(0x08);
    v.v_start = VIDEO_REG(0x28);
    v.v_sync = VIDEO_REG(0x18);
    v.x_scale = VIDEO_REG(0x30);
    v.y_scale = VIDEO_REG(0x34);
    v.h_start = VIDEO_REG(0x24);
    return v;
}

static void vi_report(const char *name, const char *when, const vi_config *v)
{
    REPORT("MIX,VI_CONFIG,case=%s,when=%s,lo=%lu,current=0x%08lx,hi=%lu,origin=0x%08lx,control=0x%08lx,"
           "width=%lu,v_start=0x%08lx,v_sync=0x%08lx,x_scale=0x%08lx,y_scale=0x%08lx,h_start=0x%08lx\n",
           name, when, (unsigned long)v->beam.lo, (unsigned long)v->beam.current, (unsigned long)v->beam.hi,
           (unsigned long)v->origin, (unsigned long)v->control, (unsigned long)v->width, (unsigned long)v->v_start,
           (unsigned long)v->v_sync, (unsigned long)v->x_scale, (unsigned long)v->y_scale, (unsigned long)v->h_start);
}

static void vi_report_piece(const char *name, unsigned id, unsigned band, vi_stamp start, vi_stamp end)
{
    REPORT("MIX,PI_VI,case=%s,id=%u,band=%u,start_lo=%lu,start_current=0x%08lx,start_hi=%lu,"
           "end_lo=%lu,end_current=0x%08lx,end_hi=%lu\n", name, id, band, (unsigned long)start.lo,
           (unsigned long)start.current, (unsigned long)start.hi, (unsigned long)end.lo,
           (unsigned long)end.current, (unsigned long)end.hi);
}
