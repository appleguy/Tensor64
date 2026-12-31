"""Batch only the terminal guest report, after the final timing boundary.

The SDK's void write result conflates rejection and an accepted, slow transfer.
Use the SC64 C/U/M protocol directly while the guest owns the idle cart.
See libdragon e356bf3f, src/usb.c, usb_sc64_write.
"""
from bounded_usb import link, preflight, verify
import bounded_usb
from mixed_direct_build import edit


REPORT = """
static unsigned report_bytes, report_packet;
/* Last word of the stop record, meaningful only with reason zero. A real
 * stop replaces all eight words. Mark pending, accepted, sent, and done. */
static void report_mark(unsigned state)
{
    stop_wait();
    v8c_write(0x1ffe1f1cu,0x52500000u | (report_packet<<4) | state);
    stop_wait();
}
enum { REPORT_PACKET=4096 };
_Static_assert(REPORT_PACKET<=sizeof scratch.payload, "report exceeds retired scratch");

/* The command port and the USB pipe are independently busy. A command that
 * times out after submission has unknown custody. Never send that packet twice. */
/* Keep polling out of the hot card reader's inlining decisions. The
 * controller has released the list and restored boot bus timing. */
#if defined(__GNUC__) && !defined(__clang__)
#define REPORT_FN __attribute__((noinline,optimize("Os")))
#else
#define REPORT_FN
#endif
static REPORT_FN void report_pi(void)
{
    stop_wait();
    if (*PI_STATUS&7u) v8c_retain(&controller,251);
}

static REPORT_FN uint32_t report_read(uint32_t address)
{
    report_pi();
    return v8c_read(address);
}

static REPORT_FN void report_write(uint32_t address,uint32_t value)
{
    report_pi();
    v8c_write(address,value);
}

/* Last command at a terminal stop. The first eight stop words and their
 * caller stay unchanged. No communication with the host on the fault path. */
static uint32_t issued,command_age,last_u,last_scr;
static REPORT_FN void report_stop(unsigned reason)
{
    const uint32_t detail[8]={0x55534231u,report_packet,report_bytes,issued,
                              command_age,last_scr,last_u,v8c_clock()};
    for (unsigned i=0;i<8;i++) {
        stop_wait();
        v8c_write(0x1ffe1f20u+4*i,detail[i]);
    }
    stop_wait();
    v8c_retain(&controller,reason);
}

static void report_deadline(uint32_t start,unsigned reason)
{
    if (v8c_clock()-start >= TICKS_FROM_MS(8000)) report_stop(reason);
}

/* Independent per-command timeout. If the packet deadline passes with a U
 * already issued, finish that query before deciding whether the pipe drained. */
static REPORT_FN uint32_t report_ready(unsigned cmd)
{
    for (;;) {
        last_scr=report_read(V8C_CMD);
        command_age=v8c_clock()-issued;
        if (!(last_scr&0x80000000u)) return last_scr;
        if (command_age>=TICKS_FROM_MS(250))
            report_stop(0x1000u|((report_packet&15u)<<8)|cmd);
    }
}

static REPORT_FN bool report_cmd(unsigned cmd,uint32_t a,uint32_t b)
{
    if (cmd!='U') {
        report_write(V8C_ARG0,a);
        report_write(V8C_ARG1,b);
    }
    issued=v8c_clock();
    report_write(V8C_CMD,cmd);
    return !(report_ready(cmd)&0x40000000u);
}

static REPORT_FN void report_idle(uint32_t start,unsigned reason)
{
    for (;;) {
        report_deadline(start,reason);
        if (!report_cmd('U',0,0)) report_stop(244);
        last_u=report_read(V8C_ARG0);
        if (!(last_u&0x80000000u)) return;
        const uint32_t poll=v8c_clock();
        while (v8c_clock()-poll<TICKS_FROM_US(500)) MEMORY_BARRIER();
    }
}

static REPORT_FN void report_flush(void)
{
    if (!report_bytes) return;
    const uint32_t start=v8c_clock();
    ++report_packet;
    report_mark(1);
    issued=start;
    last_u=0xffffffffu;
    report_ready(0);
    report_idle(start,247);
    if (!report_cmd('C',1,1)) report_stop(248);
    const uint32_t restore=report_read(V8C_ARG1);
    const unsigned even=(report_bytes+1u)&~1u;
    if (even!=report_bytes) scratch.payload[report_bytes]=0;
    data_cache_hit_writeback(scratch.payload,even);
    report_pi();
    /* Match the SDK's 512-byte staging bursts, including an even tail. */
    for (unsigned i=0;i<even;i+=512) {
        dma_write_raw_async(scratch.payload+i,0x13800000u+i,even-i<512?even-i:512);
        report_pi();
    }
    if (!report_cmd('C',1,restore)) report_stop(249);
    /* A rejected M has not taken the buffer. Only this case may retry. */
    while (!report_cmd('M',0x13800000u,0x01000000u|report_bytes)) {
        report_deadline(start,250);
        report_idle(start,250);
    }
    report_mark(2);
    report_idle(start,245);
    report_bytes=0;
    report_mark(3);
}
"""

ACCUMULATE = """
    if (reporting && type==1 && size>0) {
        const unsigned char *p=data;
        while (size>0) {
            if (report_bytes+(unsigned)size>REPORT_PACKET) report_flush();
            unsigned n=REPORT_PACKET-report_bytes;
            if (n>(unsigned)size) n=size;
            memcpy(scratch.payload+report_bytes,p,n);
            p+=n;
            report_bytes+=n;
            size-=n;
        }
        return;
    }
    if (reporting) report_flush();
"""


def apply(unit, data):
    data = bounded_usb.apply(unit, data)
    if unit.name != "native.c":
        return data
    decl = "void __wrap_usb_write(int type, const void *data, int size)\n{"
    data = edit(data, decl, REPORT + "REPORT_FN " + decl + ACCUMULATE)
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
