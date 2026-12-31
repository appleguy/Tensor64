"""Start a Q4 band's RSP job before the CPU has finished the band before it.

joint_wave_build.py --overlap applies this. A project call joins the job that runs,
starts its own, and only then turns the finished sums into floats, gives that band's
landing back and queues more reads. tb_pk_drain ends the last job, so callers see
finished rows after the drain they already do. Only a queue landing's release waits;
the older readers finish the job before they release.
"""
from mixed_direct_build import edit
from queue_events import CODES

KERNEL = """
/* One job runs while the CPU finishes the one before it. */
static struct {
    const struct tb_pk_input *input;
    int16_t alpha[4];
    int exponent;
    unsigned slot;
} q4o;

void tb_pk_q4o_reset(void) { q4o.input=NULL; }

/* Joins the running job, if any, and starts this one. Returns its slot, or -1. */
int tb_pk_q4o_start(struct tb_pk_sp *sp,const struct tb_pk_input *input,const void *packet,
                    size_t bytes,bool running)
{
    if (!sp || sp->failed || !input || !packet || (((uintptr_t)input|(uintptr_t)packet)&15) ||
        input->format!=TB_PK_Q4 || (input->cols!=512 && input->cols!=768) ||
        bytes!=tb_pk_band_bytes(TB_PK_Q4,input->cols,64)) return -1;
    const unsigned slabs=input->cols/256,last=q4o.slot,slot=last^1u;
    if (input!=q4o.input) {
        q4o.alpha[3]=q4o.alpha[2]=0;
        q4o.exponent=q4f_alpha(input,slabs,q4o.alpha);
        data_cache_hit_writeback(input->act.q4,slabs*TB_PK_Q4_ACT);
        q4o.input=input;
    }
    q4f_exp[slot]=q4o.exponent;
    data_cache_hit_invalidate(&q4f_return[slot],sizeof q4f_return[slot]);
    const uint32_t a=(uint32_t)(uint16_t)q4o.alpha[0]<<16|(uint16_t)q4o.alpha[1],
                   b=(uint32_t)(uint16_t)q4o.alpha[2]<<16;
    if (running && !tb_pk_q4f_join(sp,last)) return -1;
    if (sp->loaded!=CODE_Q4S && !q4s_load(sp)) return -1;
    SP_DMEM[Q4F_ALPHA/4]=a;
    SP_DMEM[Q4F_ALPHA/4+1]=b;
    SP_DMEM[CONFIG/4]=PhysicalAddr(packet);
    SP_DMEM[CONFIG/4+1]=PhysicalAddr(input->act.q4);
    SP_DMEM[CONFIG/4+2]=PhysicalAddr(&q4f_return[slot]);
    SP_DMEM[CONFIG/4+3]=slabs;
    SP_DMEM[CONFIG/4+4]=0;
    MEMORY_BARRIER();
    start_tile(0);
    q4o.slot=slot;
    return (int)slot;
}
"""

STATE = """
/* The Q4 band whose RSP job may still run, and whose landing (overlap.py). */
struct tb_pk_sp;
struct tb_pk_input;
extern void tb_pk_q4o_reset(void);
extern int tb_pk_q4o_start(struct tb_pk_sp *,const struct tb_pk_input *,const void *,size_t,bool);
extern bool tb_pk_q4f_done(void),tb_pk_q4f_join(struct tb_pk_sp *,unsigned);
extern void tb_pk_q4f_convert(unsigned,float *);
static struct { struct tb_pk_sp *sp; float *out; unsigned slot,bytes; bool on,owed; } ov;
static void vs_give_now(unsigned bytes);
#ifdef OV_EVENT
/* An event build logs each job when its rows are done: how long ago it was
 * started and joined, the wait for it, whether it had already halted, and how
 * long ago its rows were begun. */
extern unsigned vr_on,vr_block(uint16_t *);
void vr_put(unsigned,const uint16_t *,unsigned);
static struct { uint32_t start,joined,wait; bool done; } ov_time[2];
#define OV_NOW() C0_COUNT()
static void ov_clear(void) { uint16_t v[6]; vr_block(v); }
static void ov_log(unsigned slot,uint32_t fold)
{
    if (!vr_on) return;
    const uint32_t now=OV_NOW();
    const uint16_t v[5]={(now-ov_time[slot].start)>>2,(now-ov_time[slot].joined)>>2,ov_time[slot].wait>>2,
                         ov_time[slot].done,(now-fold)>>2};
    vr_put(OV_EVENT,v,5);
}
#endif
#define OV_JOINED (ov.on || MR_SP_JOINED)
static void ov_finish(float *out,unsigned slot,bool owed,unsigned bytes)
{
#ifdef OV_EVENT
    const uint32_t fold=OV_NOW();
    tb_pk_q4f_convert(slot,out);
    ov_log(slot,fold);
#else
    tb_pk_q4f_convert(slot,out);
#endif
    if (owed) vs_give_now(bytes);
}
static void ov_flush(void)
{
    if (!ov.on) return;
#ifdef OV_EVENT
    const uint32_t since=OV_NOW();
    ov_time[ov.slot].done=tb_pk_q4f_done();
#endif
    if (!tb_pk_q4f_join(ov.sp,ov.slot)) v8c_retain(&controller,248);
#ifdef OV_EVENT
    ov_time[ov.slot].joined=OV_NOW();
    ov_time[ov.slot].wait=ov_time[ov.slot].joined-since;
    ov_clear();
#endif
    const bool owed=ov.owed;
    ov.on=ov.owed=false;
    ov_finish(ov.out,ov.slot,owed,ov.bytes);
}
static bool ov_project(struct tb_pk_sp *sp,const struct tb_pk_input *input,
                       const void *packet,size_t bytes,float *out)
{
    const __typeof__(ov) was=ov;
#ifdef OV_EVENT
    const uint32_t since=OV_NOW();
    const bool done=tb_pk_q4f_done();
#endif
    int slot=out && !((uintptr_t)out&3) ? tb_pk_q4o_start(sp,input,packet,bytes,was.on) : -1;
    if (slot<0) return false;
#ifdef OV_EVENT
    const uint32_t now=OV_NOW();
    ov_time[slot].start=now;
    if (was.on) {
        ov_time[was.slot].done=done;
        ov_time[was.slot].joined=now;
        ov_time[was.slot].wait=done ? 0 : now-since;
    }
    ov_clear();
#endif
    ov=(__typeof__(ov)){.sp=sp,.out=out,.slot=(unsigned)slot,.on=true};
    if (was.on) ov_finish(was.out,was.slot,was.owed,was.bytes);
    return true;
}
"""


def native(data, events):
    line = next(i for i in data.splitlines() if i.startswith("#define MR_SP_JOINED "))
    data = edit(data, line + "\n", line + "\n" + (f"#define OV_EVENT {CODES.index('JOB')}u\n" if events else "") + STATE)
    data = edit(data, "page==8u ? tb_pk_project_q4_strip(sp,input,packet,bytes,rows,out) :",
                "page==8u ? ov_project(sp,input,packet,bytes,out) :")
    data = edit(data, "    if (ok && (sp->loaded!=page || !MR_SP_JOINED))\n", "    if (ok && (sp->loaded!=page || !OV_JOINED))\n")
    data = edit(data, "bool __wrap_tb_pk_drain(struct tb_pk_sp *sp)\n{\n    if (!__real_tb_pk_drain(sp)) return false;\n",
                "bool __wrap_tb_pk_drain(struct tb_pk_sp *sp)\n{\n    ov_flush();\n    tb_pk_q4o_reset();\n"
                "    const __typeof__(sp->loaded) resident=sp->loaded;\n    if (!__real_tb_pk_drain(sp)) return false;\n"
                "    if (resident==8u) sp->loaded=resident;   /* every other kernel sets its own */\n")
    data = edit(data, "static bool js_release(void)\n{\n    if (!js.chunk) return false;\n",
                "static bool js_release(void)\n{\n    if (!js.chunk) return false;\n    ov_flush();\n")
    data = edit(data, "    if (js_release()) return;\n    if (!jc.packet) return;\n",
                "    if (js_release()) return;\n    if (!jc.packet) return;\n    ov_flush();\n")
    data = edit(data, "if (vs_running()) vs_attention_release(); else jv_release(NULL);",
                "if (vs_running()) vs_attention_release(); else { ov_flush(); jv_release(NULL); }")
    data = edit(data, "    if (!band || phase_index>=JP_BOUNDARIES || !MR_SP_JOINED || !jpk_guard(band,false))\n        v8c_retain(&controller,232);\n    jd_sample();\n",
                "    if (!band || phase_index>=JP_BOUNDARIES || !OV_JOINED || !jpk_guard(band,false))\n        v8c_retain(&controller,232);\n    jd_sample();\n")
    data = edit(data, """    if (vs.held || !MR_SP_JOINED) v8c_retain(&controller,243);
    vs_skip(true);
    vq_wait(vq.released);
    VQ_EVENT(VR_TAKE);
    vs.held=true;
    return vq.pi[VQ_AT(vq.released)].ram;
""", """    if (vs.held || !OV_JOINED) v8c_retain(&controller,243);
    if (ov.owed && (vq.pi_put==vq.released+1u || ve.dead[VQ_AT(vq.released+1u)])) ov_flush();
    /* Nothing to start yet: finish the last band as soon as the RSP has. */
    while (ov.owed && vq.pi_done==vq.released+1u) {
        if (tb_pk_q4f_done()) ov_flush(); else vq_poll();
    }
    if (!ov.owed) vs_skip(true);
    const uint32_t at=vq.released+ov.owed;
    vq_wait(at);
    VQ_EVENT(VR_TAKE);
    vs.held=true;
    return vq.pi[VQ_AT(at)].ram;
""")
    data = edit(data, "static void vs_give(unsigned bytes)\n{\n    if (!vs.held || !MR_SP_JOINED) v8c_retain(&controller,244);\n",
                """static void vs_give(unsigned bytes)
{
    if (!vs.held || !OV_JOINED || ov.owed) v8c_retain(&controller,244);
    vs.held=false;
    if (ov.on) {
        ov.owed=true;
        ov.bytes=bytes;
    } else vs_give_now(bytes);
}
static void vs_give_now(unsigned bytes)
{
""")
    data = edit(data, "SC_LINE(ram+tile*s->stride+j);\n    vs.held=false;\n    vq_release();\n",
                "SC_LINE(ram+tile*s->stride+j);\n    vq_release();\n")
    data = edit(data, "vs.first+at!=vq.released ||", "vs.first+at!=vq.released+ov.owed ||")
    return data


def apply(unit, data, events=False):
    if unit.name == "native.c":
        return native(data, events)
    if unit.name == "packed_kernels.c":
        return edit(data, "bool tb_pk_project_q4_fold(struct tb_pk_sp *sp, const struct tb_pk_input *input,\n                           const void *packet, size_t bytes, unsigned rows, float *out)\n{\n",
                    KERNEL + "\nbool tb_pk_project_q4_fold(struct tb_pk_sp *sp, const struct tb_pk_input *input,\n                           const void *packet, size_t bytes, unsigned rows, float *out)\n{\n")
    return data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
