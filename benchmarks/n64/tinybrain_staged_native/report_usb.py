"""Batch only the terminal guest report, after the final timing boundary.

libdragon usb_sc64_write drops the next call if the previous USB transfer
is still busy. Wait out a reported timeout before handing it more text.
Never replay the in-flight packet: it may already be on the host.
"""
from bounded_usb import link, preflight, verify
import bounded_usb
from mixed_direct_build import edit


REPORT = """
extern char usb_timedout(void);
extern char usb_sc64_execute_cmd(uint8_t, uint32_t *, uint32_t *);
static unsigned report_bytes, report_packet;
/* Last word of the stop record, meaningful only with reason zero. A real
 * stop replaces all eight words. Mark pending, timed out, sent, and done. */
static void report_mark(unsigned state)
{
    stop_wait();
    v8c_write(0x1ffe1f1cu,0x52500000u | (report_packet<<4) | state);
    stop_wait();
}
enum { REPORT_PACKET=4096 };
_Static_assert(REPORT_PACKET<=sizeof scratch.payload, "report exceeds retired scratch");

static void report_flush(void)
{
    if (!report_bytes) return;
    ++report_packet;
    report_mark(1);
    __real_usb_write(1, scratch.payload, report_bytes);
    report_bytes=0;
    if (!usb_timedout()) { report_mark(3); return; }
    report_mark(2);
    const uint32_t start=v8c_clock();
    uint32_t status[2];
    do {
        if (usb_sc64_execute_cmd('U',NULL,status)) v8c_retain(&controller,244);
        if (!(status[0] & 0x80000000u)) { report_mark(3); return; }
    } while (v8c_clock()-start<TICKS_FROM_MS(2000));
    v8c_retain(&controller,245);
}
"""

ACCUMULATE = """
    if (reporting && type==1 && size>0 && size<=REPORT_PACKET) {
        if (report_bytes+(unsigned)size>REPORT_PACKET) report_flush();
        memcpy(scratch.payload+report_bytes,data,size);
        report_bytes+=size;
        return;
    }
    if (reporting) report_flush();
"""


def apply(unit, data):
    data = bounded_usb.apply(unit, data)
    if unit.name != "native.c":
        return data
    decl = "void __wrap_usb_write(int type, const void *data, int size)\n{"
    data = edit(data, decl, REPORT + decl + ACCUMULATE)
    # Keep boot, faults and pre-run traffic immediate. In this one-reply guest
    # neither staged reads nor retained attention can run after release.
    data = edit(data, "    uint64_t finish=get_ticks();",
                "    uint64_t finish=get_ticks();\n    reporting=!bad;")
    data = edit(data, "    t64_status_idle(NULL,TARGET,BUILD,bad?",
                "    report_flush();\n    if (reporting) report_mark(4);\n    reporting=false;\n    t64_status_idle(NULL,TARGET,BUILD,bad?")
    if "    lr_report(first,steps);" in data:
        data = edit(data, "    lr_report(first,steps);\n", "")
        data = edit(data, "    reporting=!bad;", "    reporting=!bad;\n    lr_report(first,steps);")
    return edit(data, "int main(void)\n{", "static void report_flush(void);\nstatic void report_mark(unsigned);\n"
                "static bool reporting;\nint main(void)\n{")


# t64-kernels-astra · Codex GPT-6 · 01a2cdb4-f4e2-7dc1-a290-b1e2b71aa418
