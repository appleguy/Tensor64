"""--pair-q4 after tight_bands. Same logical page 8, separate residency tag."""
from pathlib import Path
from mixed_direct_build import edit

# The public page table stays unchanged. 264 is a private residency tag,
# never an index into jip_dma or jip_bins.
KERNEL = """
_Static_assert(sizeof qp_code <= 4096 && sizeof qp_code % 8 == 0, "paired Q4 page");
int tb_pk_qp_start(struct tb_pk_sp *sp,const struct tb_pk_input *x,const void *packet,
                   size_t bytes,bool running,const struct tb_pk_input *y)
{
    if (!sp || sp->failed || !x || !y || !packet ||
        (((uintptr_t)x|(uintptr_t)y|(uintptr_t)packet)&15) ||
        x->format!=TB_PK_Q4 || y->format!=TB_PK_Q4 || x->cols!=y->cols ||
        (x->cols!=512 && x->cols!=768) || bytes!=tb_pk_band_bytes(TB_PK_Q4,x->cols,64))
        return -1;
    const unsigned slabs=x->cols/256,last=q4o.slot,slot=last^1u;
    int16_t a[4]={0}, b[4]={0};
    q4f_exp[slot]=q4f_alpha(x,slabs,a);
    q4f_exp[slot+2]=q4f_alpha(y,slabs,b);
    data_cache_hit_writeback(x->act.q4,slabs*TB_PK_Q4_ACT);
    data_cache_hit_writeback(y->act.q4,slabs*TB_PK_Q4_ACT);
    data_cache_hit_invalidate(&q4f_return[slot],sizeof q4f_return[slot]);
    data_cache_hit_invalidate(&q4f_return[slot+2],sizeof q4f_return[slot+2]);
    if (running && !tb_pk_q4f_join(sp,last)) return -1;
    if (sp->loaded!=0x108u) {
        const uint32_t began=pk_count();
        if (!transfer(0x1000,qp_code,sizeof qp_code,false) ||
            !transfer(0xfa0,qt_constants,sizeof qt_constants,false)) return -1;
        sp->loaded=0x108u;
        jip_event(CODE_Q4S,1,pk_count()-began);
    }
    SP_DMEM[Q4F_ALPHA/4]=(uint32_t)(uint16_t)a[0]<<16|(uint16_t)a[1];
    SP_DMEM[Q4F_ALPHA/4+1]=(uint32_t)(uint16_t)a[2]<<16;
    SP_DMEM[0xfe0/4]=(uint32_t)(uint16_t)b[0]<<16|(uint16_t)b[1];
    SP_DMEM[0xfe0/4+1]=(uint32_t)(uint16_t)b[2]<<16;
    SP_DMEM[CONFIG/4]=PhysicalAddr(packet);
    SP_DMEM[CONFIG/4+1]=PhysicalAddr(x->act.q4);
    SP_DMEM[CONFIG/4+2]=PhysicalAddr(&q4f_return[slot]);
    SP_DMEM[CONFIG/4+3]=slabs;
    SP_DMEM[CONFIG/4+4]=0;
    SP_DMEM[CONFIG/4+5]=PhysicalAddr(y->act.q4);
    SP_DMEM[CONFIG/4+6]=PhysicalAddr(&q4f_return[slot+2]);
    MEMORY_BARRIER();
    start_tile(0);
    q4o.input=NULL;
    q4o.slot=slot;
    return (int)slot;
}
"""

NATIVE = """
extern int tb_pk_qp_start(struct tb_pk_sp *,const struct tb_pk_input *,const void *,
                          size_t,bool,const struct tb_pk_input *);
static const struct tb_pk_input *qp_input;
static float *qp_out;
static uint32_t qp_after;
void tb_qp_next(const struct tb_pk_input *input,float *out,uint32_t after)
{
    qp_input=input;
    qp_out=out;
    qp_after=after;
}
"""

CORE = """
extern void tb_qp_next(const struct tb_pk_input *,float *,uint32_t);
static bool qp_expert;
/* With an odd fan, start on the resident page. Keep the order of consumers. */
static bool qp_take(unsigned left)
{
    return left>1u && (!(left&1u) || packed_sp.loaded!=8u);
}
"""
MATRIX = """
            const bool pair=(shared || down) && f==TB_PK_Q4 && qp_take(count-i);
            if (pair) {
                const unsigned j=i+1;
                if (shared) {
                    if (!code_input(j)) goto fault;
                } else if (!input_ready[j] && !(input_ready[j]=tb_pk_prepare(&projection_input[j],f,jobs[j].in,cols))) goto fault;
                const uint32_t after=down ? LATE(LATE_SUM,down_tile[j],row/64u,down_rank[j]) :
                    role==V8_ATTN_Q ? LATE(LATE_QUERY,j,row/64u,0) : LATE(LATE_KEY,j,row/64u,layer);
                tb_qp_next(&coded[j],jobs[j].out+row,after);
            }
            inputs.at=i+1u+pair;
"""
EXPERT = """
    if (qp_expert) {
        const unsigned u=batch->consumers[i+1].tile;
        if (!code_input(u)) return false;
        float *other=op->role==V8A_GATE ? tile[u].ffn.gate : tile[u].ffn.up;
        tb_qp_next(&packed_gate_input[u],other+op->row_start,
                   op->role==V8A_GATE ? 0 : LATE(LATE_ACT,u,op->row_start/64u,0));
    }
"""

def core(data):
    key='extern uint32_t ov_after;'
    data=edit(data,key,CORE+key)
    data=edit(data,'            inputs.at=i+1u;\n',MATRIX)
    data=edit(data,'            } else tb_beside();\n',
              '            } else tb_beside();\n            if (pair) ++i;\n')
    data=edit(data,'''            for (unsigned i = 0; i < batch.count; ++i)
                if (!cb->project(ctx, &batch, op, i, payload)) return V8X_PROJECT;''',
              '''            for (unsigned i = 0; i < batch.count;) {
                qp_expert=qp_take(batch.count-i);
                if (!cb->project(ctx, &batch, op, i, payload)) return V8X_PROJECT;
                i+=1u+qp_expert;
            }
            qp_expert=false;''')
    key='    if (!code_input(t)) return false;\n    ov_after ='
    data=edit(data,key,'    if (!code_input(t)) return false;\n'+EXPERT+'    ov_after =')
    return edit(data,'for (unsigned j = i + 1; j < batch->count; ++j)',
                'for (unsigned j = i + 1 + qp_expert; j < batch->count; ++j)')

def native(data):
    key='extern void tb_late(uint32_t);'
    data=edit(data,key,key+NATIVE)
    data=edit(data,'float *out; uint32_t after; unsigned slot,bytes;',
              'float *out,*other; uint32_t after,second; unsigned slot,bytes;')
    data=edit(data,'if (resident==8u) sp->loaded=resident;',
              'if (resident==8u || resident==0x108u) sp->loaded=resident;')
    data=edit(data,'sp->loaded!=page || !OV_JOINED',
              '(sp->loaded!=page && !(page==8u && sp->loaded==0x108u)) || !OV_JOINED')
    data=edit(data,'    int slot=out && !((uintptr_t)out&3) ? tb_pk_q4o_start(sp,input,packet,bytes,was.on) : -1;',
              '''    const struct tb_pk_input *second=qp_input;
    qp_input=NULL;
    int slot=out && !((uintptr_t)out&3) ?
        (second ? (qp_out && !((uintptr_t)qp_out&3) ?
            tb_pk_qp_start(sp,input,packet,bytes,was.on,second) : -1) :
            tb_pk_q4o_start(sp,input,packet,bytes,was.on)) : -1;''')
    data=edit(data,'.after=ov_after,.slot=(unsigned)slot,.on=true};',
              '.after=ov_after,.other=second?qp_out:NULL,.second=second?qp_after:0,.slot=(unsigned)slot,.on=true};')
    # The end check counts a job for each position.
    head='bool __wrap_tb_pk_project(struct tb_pk_sp *sp,const struct tb_pk_input *input,\n'
    data=edit(data,head,'static const struct tb_pk_input *qp_input;\n'+head)
    data=edit(data,'    if (input->format!=TB_PK_Q4 || rows!=64 || bytes!=28416 ||\n',
              '    const unsigned jobs=qp_input ? 2u : 1u;\n    if (input->format!=TB_PK_Q4 || rows!=64 || bytes!=28416 ||\n')
    data=edit(data,'    ++current.projects;\n','    current.projects+=jobs;\n')
    # One join covers both writes. Deliver both before giving the landing back.
    for obj,pad,owed in [('ov','    ','owed'),('was','        ','was.owed')]:
        old=(f'{pad}ov_finish({obj}.out,{obj}.slot,{owed},{obj}.bytes);\n'
             f'{pad}if ({obj}.after) tb_late({obj}.after);')
        new=(f'{pad}ov_finish({obj}.out,{obj}.slot,false,0);\n'
             f'{pad}if ({obj}.after) tb_late({obj}.after);\n'
             f'{pad}if ({obj}.other) {{\n'
             f'{pad}    tb_pk_q4f_convert({obj}.slot+2,{obj}.other);\n'
             f'{pad}    if ({obj}.second) tb_late({obj}.second);\n'
             f'{pad}}}\n{pad}if ({owed}) vs_give_now({obj}.bytes);')
        data=edit(data,old,new)
    return data

def kernels(data,name='q4_pair_words.inc'):
    words=(Path(__file__).resolve().parent.parent/'tinybrain_packed_kernels'/name).read_text()
    data=edit(data,'TB_PK_Q4F_SLOTS=2','TB_PK_Q4F_SLOTS=4')
    # --check-value's reference arrays cover only Q8 slots 0 and 1.
    if '    vf_compare(slot,out);' in data:
        data=edit(data,'    vf_compare(slot,out);','    if (slot<2) vf_compare(slot,out);')
    key='void tb_pk_q4o_reset(void) { q4o.input=NULL; }'
    return edit(data,key,key+'\n'+words+KERNEL)

def apply(unit,data,fast=False):
    if fast and unit.name=='packed_kernels.c':
        data = kernels(data, 'q4_pair79_words.inc')
        import os
        if os.environ.get("T64_Q4_EXP") == "1":
            from q4_exponent import gather
            data = gather(data)
        if os.environ.get("T64_QP_READY") == "1":
            from qp_ready import apply as ready
            data = ready(data)
        return data
    transform={'tinybrain.c':core,'packed_kernels.c':kernels,'native.c':native}.get(unit.name)
    return transform(data) if transform else data

# Codex GPT-6 · 01a2cd0c-fa26-7232-9af5-dc53c40c7162
