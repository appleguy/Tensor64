"""Standalone TBJT instrumentation on the ordinary TBJA early attention path."""
import argparse
from pathlib import Path

import joint_attention_v8 as attention
import joint_guest_build as guest
from resident_frequency_build import edit

HERE = Path(__file__).resolve().parent
TARGET = "tinybrain_joint_trace"
DECL = """
extern unsigned jt_enabled, jt_sp;
extern void jt_enter(const void *), jt_leave(void), jt_kernel_reset(void);
extern void jt_record(unsigned,unsigned,unsigned,unsigned,unsigned,unsigned);
extern void jt_prepare(unsigned,int,unsigned,unsigned);
static inline unsigned jt_tick(void)
{
    unsigned count;
    __asm__ volatile("mfc0 %0,$9" : "=r"(count) :: "memory");
    return count;
}
"""
NATIVE = """
static unsigned jt_clean_begin,jt_clean_end,jt_sent;
static void jt_pi(void *,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned);
static void jt_operator(unsigned,unsigned,unsigned);
static void jt_mark(unsigned,unsigned);
"""


def native(data):
    from joint_clock import ordinary_clock
    data = ordinary_clock(data)
    data = data.replace('TBJA','TBJT').replace('tbja29','tbjt29').replace(
        'tinybrain_joint_attention_active', TARGET)
    # Use the existing first status sample. Never poll the cart while PI is active.
    data = edit(data, '    c->pi_ticks+=v8c_clock()-issued;', """
    if (jt_enabled) { jt_clean_begin=t; jt_clean_end=clean; jt_sent=jt_tick(); }
    c->pi_ticks+=v8c_clock()-issued;""")
    data = edit(data, '    uint32_t status=*PI_STATUS;',
                '    uint32_t poll=jt_enabled ? jt_tick() : 0;\n    uint32_t status=*PI_STATUS;')
    data = edit(data, '    v8c_hp.span=idle-v8c_hp.issued;', """
    if (jt_enabled) jt_pi(ram,sectors*512u,jt_clean_begin,jt_clean_end,
        v8c_hp.issued,jt_sent,poll,idle,!v8c_hp.busy);
    v8c_hp.span=idle-v8c_hp.issued;""")
    data = edit(data, '    uint32_t issued=v8c_clock(), idle=issued, joined=issued;',
                '    unsigned poll=0;\n    uint32_t issued=v8c_clock(), idle=issued, joined=issued;')
    data = edit(data, '        dma_read_raw_async(ram,source,bytes);',
                '        dma_read_raw_async(ram,source,bytes);\n        if (jt_enabled) poll=jt_tick();')
    data = edit(data, '    if (head>=3) mr_join(head,hit,bytes);', """
    if (jt_enabled) jt_pi(ram,bytes,ready,clean,issued,poll,poll,idle,!(c->first_pi&1u));
    if (head>=3) mr_join(head,hit,bytes);""")
    data = edit(data, '    clocks[phase_index][owner].wall+=now-last_tick;',
                '    jt_operator(owner,last_tick,now);\n    clocks[phase_index][owner].wall+=now-last_tick;')
    data = edit(data, '    if (i) clocks[i-1][owner].wall+=tick-last_tick;',
                '    jt_operator(owner,last_tick,tick);\n    jt_mark(i,tick);\n'
                '    if (i) clocks[i-1][owner].wall+=tick-last_tick;')
    data = edit(data, 'static unsigned jva_role;', 'static unsigned jva_role;\n'+
                (HERE/'joint_trace.inc').read_text())
    data = edit(data, '        jva_report(end-1);','        jva_report(end-1);\n        if (steps>=2) jt_report();')
    return DECL+NATIVE+data


def core(data):
    # Trace only the live executor and matrix paths. Preserve K's reuse of Q preparation.
    data = edit(data,'    /* Prepare Q for all inputs once, including K-only positions. */',
                '    unsigned jt_t=jt_enabled && layer<2 ? jt_tick() : 0;')
    data = edit(data,'    if (first==count) return 0; /* K consumes the prepared inputs next. */',
                """    if (jt_enabled && layer<2 && role!=V8_ATTN_K)
        jt_prepare(down ? 6u : role-V8_ATTN_Q,layer,jt_t,jt_tick());
    if (first==count) return 0;""")
    data = edit(data,'    struct tb_pk_head state={0};',
                '    unsigned jt_t=jt_enabled ? jt_tick() : 0;\n    struct tb_pk_head state={0};')
    data = edit(data,'    bool resident=hp_open();',
                '    if (jt_enabled) jt_prepare(7,-1,jt_t,jt_tick());\n    bool resident=hp_open();')
    data = edit(data,'            const void *p=hp_read(i);',
                '            const void *p=hp_read(i);\n            if (jt_enabled) jt_enter(p);')
    data = edit(data,'            hp_release();','            if (jt_enabled) jt_leave();\n            hp_release();')
    data = edit(data,'        tbmt_switch(ROUTER); route(&tile[t]); tbmt_switch(PREP);',
                '        tbmt_switch(ROUTER); route(&tile[t]); tbmt_switch(PREP);\n'
                '        unsigned jt_t=jt_enabled && !layer ? jt_tick() : 0;')
    data = edit(data,'            return fail("packed gate preparation failed");',
                '            return fail("packed gate preparation failed");\n'
                '        if (jt_enabled && !layer) jt_prepare(4,layer,jt_t,jt_tick());')
    data = edit(data,'            if (!tb_pk_project(&packed_sp,&projection_input[i],packet,bytes,64,jobs[i].out+row))\n                goto fault;',
                """            if (jt_enabled) jt_enter(packet);
            if (!tb_pk_project(&packed_sp,&projection_input[i],packet,bytes,64,jobs[i].out+row))
                goto fault;
            if (jt_enabled) jt_leave();""")
    data = edit(data,'    return tb_pk_project(&packed_sp, &packed_gate_input[t], payload, op->valid_bytes, 64, out + op->row_start);',
                """    if (jt_enabled) jt_enter(payload);
    bool ok=tb_pk_project(&packed_sp, &packed_gate_input[t], payload, op->valid_bytes, 64, out + op->row_start);
    if (jt_enabled) jt_leave();
    return ok;""")
    return DECL+data


def kernel(data):
    # The first wait observation is the existing poll. DMA waits immediately
    # after the CPU launch are distinct from the strip's internal DMA.
    data = edit(data, 'static bool wait_sp(unsigned mask, unsigned target)', """
static unsigned jt_run,jt_dma,jt_bytes,jt_out,jt_tile,jt_transfer,jt_fold;
void jt_kernel_reset(void) { jt_tile=jt_transfer=jt_fold=0; }
static bool wait_sp(unsigned mask, unsigned target)""")
    data = edit(data,'    while ((*SP_STATUS & mask) != target) {',
                '    unsigned first=1;\n    while ((*SP_STATUS & mask) != target) {\n        first=0;')
    data = edit(data,'    return true;\n}\n\nstatic bool transfer(', """
    if (jt_sp && target!=SP_STATUS_HALTED) {
        unsigned end=jt_tick();
        if (target==0) {
            jt_record(jt_out ? 7 : 6,jt_transfer,jt_bytes,jt_dma,end,first);
            jt_record(8,jt_transfer++,jt_bytes,start,end,first);
        } else {
            jt_record(4,jt_tile,0,jt_run,end,first);
            jt_record(5,jt_tile++,0,start,end,first);
        }
    }
    return true;
}

static bool transfer(""")
    data = edit(data,'    *SP_DMA_SPADDR = address;',"""    if (jt_sp) {
        jt_out=receive;
        jt_bytes=bytes;
        jt_dma=jt_tick();
    }
    *SP_DMA_SPADDR = address;""")
    launch = '*SP_STATUS = SP_WSTATUS_CLEAR_HALT'
    if data.count(launch)!=2:
        raise ValueError('tile and strip starts required')
    data = data.replace(launch,'if (jt_sp) jt_run=jt_tick();\n    '+launch)
    for stmt,kind in [
        ('reduce(input, previous_slab, previous, raw, previous_out);',2),
        ('fold_q8(input->act.q8.scale + ((i - 1) / 8) * 8,\n'
         '                    packet - (TB_PK_Q8_TILE - V_WEIGHT_BYTES), raw, out + ((i - 1) % 8) * 8);',3),
        ('fold_q8(input->act.q8.scale + 16, packet - (TB_PK_Q8_TILE - V_WEIGHT_BYTES), raw, out + 56);',3),
        ('fold_strip(input, slab - 1, tiles, packet, out);',3),
        ('fold_strip(input, 2, tiles, packet, out);',3)]:
        if data.count(stmt)!=(2 if kind==2 else 1):
            raise ValueError(stmt)
        data=data.replace(stmt,'{ unsigned jt_t=jt_sp ? jt_tick() : 0; '+stmt+
                          ' if (jt_sp) jt_record('+str(kind)+',jt_fold++,0,jt_t,jt_tick(),0); }')
    data = edit(data,'        if (!head_rsp(s))', '        unsigned jt_t=jt_sp ? jt_tick() : 0;\n        if (!head_rsp(s))')
    data = edit(data,'            return false;\n    } else {\n        float maximum;',
                '            return false;\n        if (jt_sp) jt_record(14,0,0,jt_t,jt_tick(),0);\n    } else {\n        float maximum;')
    return DECL+data


def configure(args):
    if (args.attention_arm!='early' or not args.attention_actions or not args.placement
            or args.head_grants!=2 or any((args.homes,args.carry_policy,args.fill_mode,
                                          args.b10_arm,args.pages_arm))):
        raise ValueError("needs two-landing TBJA with fixed placement and early attention")
    cfg=guest.configuration(args)
    actions=args.attention_actions.read_text()
    def adapt(unit,data):
        data=attention.apply(unit,guest.variant(unit,data,**cfg),actions,"early")
        return {"native.c":native,"tinybrain.c":core,"packed_kernels.c":kernel}.get(unit.name,lambda x:x)(data)
    return adapt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    guest.options(parser)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.parent!=Path(guest.head.down.ahead.BASE):
        parser.error('use a fresh SDK directory')
    adapt=configure(args)
    b=guest.build
    b.NAME,b.MAC=TARGET,str(args.output)
    b.build(mixed=True,adapt=adapt)
    nm=b.remote("cat",f"build/{TARGET}.nm",directory=args.output,capture=True)
    print("trace landings",attention.verify_link(nm,args.attention_witness))


if __name__=='__main__':
    main()
