"""Emit the opt-in V6 worker after queue, overlap and RSP kernel selection."""
from mixed_direct_build import edit


INTERFACE = r"""
/* Register one foreground step, or NULL. Each call must return within 4 us
 * (188 Count ticks at 46.875 MHz), including its own cache misses. */
typedef void (*tb_yield_fn)(void);
extern tb_yield_fn tb_yield_step;
extern uint32_t tb_yield_sp_start, tb_yield_sp_ticks;
enum { TB_YIELD_PI, TB_YIELD_MIXED, TB_YIELD_SP, TB_YIELD_SITES };
enum { TB_YIELD_SLICE = 188, TB_YIELD_RESERVE = 2 * TB_YIELD_SLICE };
void tb_yield_run(unsigned site, uint32_t since, uint32_t ticks);

static inline bool tb_yield_fits(uint32_t now, uint32_t since, uint32_t ticks)
{
    return ticks > TB_YIELD_RESERVE && now - since < ticks - TB_YIELD_RESERVE;
}
"""

DISPATCH = r"""
tb_yield_fn tb_yield_step;
static struct tb_yield_stats {
    uint32_t ticks[TB_YIELD_SITES], calls[TB_YIELD_SITES], interrupted_ticks[TB_YIELD_SITES];
    uint32_t mixed, interrupted, overruns;
} tb_yield_stats;

void tb_yield_run(unsigned site, uint32_t since, uint32_t ticks)
{
    /* IE set, EXL and ERL clear. Never change interrupt state here. */
    if ((C0_STATUS() & 7u) != 1u) return;
    tb_yield_fn step = tb_yield_step;
    const uint32_t now = v8c_clock();
    if (!step || !tb_yield_fits(now, since, ticks) ||
        (site == TB_YIELD_MIXED && !tb_yield_fits(now, tb_yield_sp_start, tb_yield_sp_ticks))) return;
    const uint32_t irqs = vq.irqs;
    const uint32_t start = v8c_clock();
    step();
    const uint32_t spent = v8c_clock() - start;
    tb_yield_stats.ticks[site] += spent;
    ++tb_yield_stats.calls[site];
    if (vq.irqs != irqs) {
        tb_yield_stats.interrupted_ticks[site] += spent;
        ++tb_yield_stats.interrupted;
    } else tb_yield_stats.overruns += spent > TB_YIELD_SLICE;
}
"""

INTEGER = r"""
static uint32_t tb_yield_result = 1;
static void tb_yield_integer(void)
{
    uint32_t x = tb_yield_result;
    for (unsigned i = 0; i < 28; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
    }
    tb_yield_result = x;
}
"""

MEMORY = r"""
static uint32_t tb_yield_result = 1;
static _Alignas(16) uint32_t tb_yield_buffer[1024];
static unsigned tb_yield_offset;
static void tb_yield_memory(void)
{
    uint32_t x = tb_yield_result;
    unsigned at = tb_yield_offset;
    for (unsigned i = 0; i < 2; ++i, at = (at + 4) & 1023u) {
        x = (x << 5) + x + tb_yield_buffer[at] + 1;
        tb_yield_buffer[at] = x;
    }
    tb_yield_offset = at;
    tb_yield_result = x;
}
"""

REPORT = r"""
static struct tb_yield_stats tb_yield_marks[JP_BOUNDARIES];
static void tb_yield_report(unsigned end)
{
    for (unsigned i = 1; i < end; ++i) {
        const struct tb_yield_stats *a = &tb_yield_marks[i], *b = a + 1;
        debugf(TAG ",YIELD,i=%u,pi=%u,mixed=%u,sp=%u,pi_n=%u,mixed_n=%u,sp_n=%u,"
                   "mixed_wait=%u,pi_irq=%u,mixed_irq=%u,sp_irq=%u,irq_n=%u,over=%u\n", i,
               (unsigned)(b->ticks[0] - a->ticks[0]), (unsigned)(b->ticks[1] - a->ticks[1]), (unsigned)(b->ticks[2] - a->ticks[2]),
               (unsigned)(b->calls[0] - a->calls[0]), (unsigned)(b->calls[1] - a->calls[1]), (unsigned)(b->calls[2] - a->calls[2]),
               (unsigned)(b->mixed - a->mixed),
               (unsigned)(b->interrupted_ticks[0] - a->interrupted_ticks[0]),
               (unsigned)(b->interrupted_ticks[1] - a->interrupted_ticks[1]),
               (unsigned)(b->interrupted_ticks[2] - a->interrupted_ticks[2]),
               (unsigned)(b->interrupted - a->interrupted), (unsigned)(b->overruns - a->overruns));
    }
    debugf(TAG ",YIELD_WORK,result=%08lx\n", (unsigned long)TB_YIELD_RESULT);
}
"""

PI = r"""
/* Estimate the earliest front item: two RCP clocks per 16-bit PI beat.
 * With spans, vq_early can publish part of a transfer. Using vq.since
 * (the whole transfer's start) even then errs toward a shorter window. */
static inline void tb_yield_pi(uint32_t done, unsigned site)
{
    if (!vq.busy) return;   /* A LIST look/kick still needs the foreground. */
    const uint32_t since = vq.since;
    const uint32_t ticks = vq.pi[VQ_AT(done)].bytes * 3u / 4u;
    const uint32_t now = v8c_clock();
    if (vq.pi_done != done || !vq.busy || !tb_yield_fits(now, since, ticks)) return;
    if (site == TB_YIELD_MIXED &&
        !tb_yield_fits(now, tb_yield_sp_start, tb_yield_sp_ticks)) return;
    tb_yield_run(site, since, ticks);
}

"""

MIXED = r"""    if (ov.owed && vq.pi_done==vq.released+1u) {
        const uint32_t mixed_start = v8c_clock();
        bool sp_done = false;
        while (ov.owed && vq.pi_done==vq.released+1u) {
            if ((sp_done = tb_pk_q4f_done())) break;
            vq_poll();
            if (tb_yield_step && vq.pi_done==vq.released+1u && !tb_pk_q4f_done())
                tb_yield_pi(vq.released+1u, TB_YIELD_MIXED);
        }
        tb_yield_stats.mixed += v8c_clock() - mixed_start;
        if (sp_done) ov_flush();
    }
"""

SP_WAIT = r"""static bool wait_sp(unsigned mask, unsigned target)
{
    const uint32_t start = pk_count();
    const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
    for (;;) {
        const unsigned status = *SP_STATUS;
        if ((status & mask) == target) {
            if (target == done) tb_yield_sp_ticks = 0;
            return true;
        }
        const uint32_t now = pk_count();
        if (now - start > TICKS_FROM_MS(250)) {
            if (target == done) tb_yield_sp_ticks = 0;
            return false;
        }
        if (tb_yield_step && target == done && !(status & done) &&
            tb_yield_fits(now, tb_yield_sp_start, tb_yield_sp_ticks))
            tb_yield_run(TB_YIELD_SP, tb_yield_sp_start, tb_yield_sp_ticks);
    }
}
"""

SP_START = r"""
/* At the launch site only. These floors count a subset of vector issue slots in
 * the selected programs, at 3 Count ticks per 4 RSP clocks. DMA and stalls add
 * time. Unknown jobs, standalone DMA and SIG1 waits stay polled. */
static inline void tb_yield_sp_launch(uint32_t rsp_clocks)
{
    if (tb_yield_step) {
        tb_yield_sp_start = pk_count();
        tb_yield_sp_ticks = rsp_clocks * 3u / 4u;
    }
}
"""


def native(data, mode):
    worker = {"none": "", "integer": INTEGER, "memory": MEMORY}[mode]
    result = "0" if mode == "none" else "tb_yield_result"
    where = "/* Wait for PI read i (counted from vq_open) and return its landing. */"
    data = edit(data, where, INTERFACE + DISPATCH + worker + PI + where)
    data = edit(data, "        if (v8c_clock()-t>TICKS_FROM_MS(1000)) v8c_retain(c,297);\n",
                "        if (v8c_clock()-t>TICKS_FROM_MS(1000)) v8c_retain(c,297);\n"
                "        if (tb_yield_step) {\n"
                "            const uint32_t done = vq.pi_done;\n"
                "            if (done <= i) tb_yield_pi(done, TB_YIELD_PI);\n"
                "        }\n")
    mixed = """    while (ov.owed && vq.pi_done==vq.released+1u) {
        if (tb_pk_q4f_done()) ov_flush(); else vq_poll();
    }
"""
    data = edit(data, mixed, MIXED)
    marker = "static void sample(unsigned i)\n{\n"
    start = "" if mode == "none" else f"    if (i == 1) tb_yield_step = tb_yield_{mode};\n"
    data = edit(data, marker, REPORT.replace("TB_YIELD_RESULT", result) + marker +
                "    tb_yield_marks[i] = tb_yield_stats;\n" + start)
    marker = '    debugf(TAG ",IDS,prefill='
    return edit(data, marker, '    tb_yield_report(end);\n' + marker)


def kernels(data, tight):
    marker = "static uint32_t pk_count(void)\n"
    data = edit(data, marker, INTERFACE + "uint32_t tb_yield_sp_start, tb_yield_sp_ticks;\n" + marker)
    pos = data.index("static bool wait_sp(unsigned mask, unsigned target)\n")
    end = data.index("\nstatic bool transfer(", pos)
    wait = SP_WAIT
    if "    ev_wait(target, start);" in data[pos:end]:
        wait = edit(wait, "            return true;\n",
                    "            ev_wait(target, start);\n            return true;\n")
    data = data[:pos] + SP_START + wait + data[end:]
    marker = "static void start_tile(unsigned pc)\n{\n"
    data = edit(data, marker, marker + "    tb_yield_sp_ticks = 0;\n")
    # Set a hint before the launch itself. The plain start clears the hint for other jobs.
    marker = "    start_tile(0);\n    q4o.slot=slot;"
    q4 = "slabs * 8u * 8u * 48u" if tight else "0"
    if "static int vf_begin(" in data:
        data = edit(data, marker + "\n    return (int)slot;\n}\n\n/* Joins", marker.replace(
            "    start_tile(0);", "    start_tile_timed(0, 24u * 8u * 48u);") +
            "\n    return (int)slot;\n}\n\n/* Joins")
    data = edit(data, marker, marker.replace("    start_tile(0);", f"    start_tile_timed(0, {q4});"))
    marker = "static void start_tile(unsigned pc)\n{\n    tb_yield_sp_ticks = 0;\n"
    data = edit(data, marker, "static void start_tile_timed(unsigned pc, uint32_t rsp_clocks)\n{\n")
    marker = "                 SP_WSTATUS_CLEAR_INTR_BREAK | SP_WSTATUS_CLEAR_INTR;\n}\n"
    data = edit(data, marker, marker + """
static void start_tile(unsigned pc) { start_tile_timed(pc, 0); }
""")
    marker = "    *SP_PC = pc;\n    MEMORY_BARRIER();\n"
    data = edit(data, marker, marker + "    tb_yield_sp_launch(rsp_clocks);\n")
    marker = "        *SP_PC = JPD_STRIP_PC;\n        MEMORY_BARRIER();\n"
    down = data.find("bool tb_pk_project_q6_down(struct tb_pk_sp *sp, const struct tb_pk_input *input,\n")
    if down >= 0:
        start = data.index(marker, down) + len(marker)
        data = data[:start] + "        tb_yield_sp_launch(8u * 8u * 64u);\n" + data[start:]
    marker = "    pv_start(blocks, out, 16);\n"
    if marker in data:
        # Only the sixteen-block preview scan, after the streaming head's own chores.
        data = edit(data, marker, "    pv_start_timed(blocks, out, 16, 16u * 16u * 32u);\n")
        begin = "static void pv_start(const void *in, void *out, unsigned count)\n"
        pos = data.index(begin)
        end = data.index("\n}\n", pos) + 3
        body = data[pos:end].replace(begin,
            "static void pv_start_timed(const void *in, void *out, unsigned count, uint32_t rsp_clocks)\n")
        data = data[:pos] + body.replace("start_tile(0)", "start_tile_timed(0, rsp_clocks)") + """
static void pv_start(const void *in, void *out, unsigned count)
{
    pv_start_timed(in, out, count, 0);
}
""" + data[end:]
    return data


def apply(unit, data, mode, tight):
    if unit.name == "native.c":
        return native(data, mode)
    if unit.name == "packed_kernels.c":
        return kernels(data, tight)
    return data


# Author: Codex (GPT-6), thread 01a2cd14-3df7-7532-a0b0-88249729e0d0.
