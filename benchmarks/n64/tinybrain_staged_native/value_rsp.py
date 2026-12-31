"""Sum a whole Q8 band of the attention's V on the RSP, one job behind the CPU.

joint_wave_build.py --value-rsp applies this after overlap.py. Program: value_rsp.S (IMEM page 4).
The band in RDRAM and the 12-bit input codes stay as they are. The half-float scales of these
weights lie between 2^-12 and 2^-7, so 2^22 times a scale is an exact 16-bit integer. The input's 24
group scales become 15-bit integers with one common exponent (relative error 2^-15 at the largest). The sums return
in the slots of the Q4 bands, so tb_pk_q4f_join, tb_pk_q4f_convert and the ov_ code of overlap.py
serve both formats.
"""
from pathlib import Path

from mixed_direct_build import edit

KERNEL = Path(__file__).resolve().parent.parent / "tinybrain_packed_kernels"

START = """
enum { VF_ALPHA=0xf90 };
/* tb_pk_q4o_start for a Q8 band: 768 input codes, 24 tiles, 64 sums. */
static int vf_begin(struct tb_pk_sp *sp,const struct tb_pk_input *input,const void *packet,
                    size_t bytes,bool running)
{
    static uint32_t alpha[12];
    if (input->cols!=768 || bytes!=52224u) return -1;
    const unsigned last=q4o.slot,slot=last^1u;
    if (input!=q4o.input) {
        uint32_t peak=0;
        for (unsigned g=0;g<24;++g) {
            uint32_t bits;
            memcpy(&bits,input->act.q8.scale+g,sizeof bits);
            if (bits>peak) peak=bits;
        }
        const int e=peak ? 141-(int)(peak>>23) : 0;
        const uint32_t half_bits=(uint32_t)(127+e/2)<<23, rest_bits=(uint32_t)(127+e-e/2)<<23;
        float half, rest;
        memcpy(&half,&half_bits,sizeof half);
        memcpy(&rest,&rest_bits,sizeof rest);
        for (unsigned g=0;g<24;g+=2) {
            const int a=(int)(input->act.q8.scale[g]*half*rest+0.5f), b=(int)(input->act.q8.scale[g+1]*half*rest+0.5f);
            alpha[g/2]=(uint32_t)(a<32767 ? a : 32767)<<16|(uint32_t)(b<32767 ? b : 32767);
        }
        /* sum = value * 2^(e - 1), and tb_pk_q4f_convert takes off exponent - 29 */
        q4o.exponent=28+e;
        data_cache_hit_writeback(input->act.q8.code,sizeof input->act.q8.code);
        q4o.input=input;
    }
    q4f_exp[slot]=q4o.exponent;
    data_cache_hit_invalidate(&q4f_return[slot],sizeof q4f_return[slot]);
    if (running && !tb_pk_q4f_join(sp,last)) return -1;
    if (!wait_sp(SP_STATUS_HALTED|DMA_MASK,SP_STATUS_HALTED) || !upload_code(sp,CODE_Q8)) return -1;
    for (unsigned i=0;i<12;++i) SP_DMEM[VF_ALPHA/4+i]=alpha[i];
    SP_DMEM[CONFIG/4]=PhysicalAddr(packet);
    SP_DMEM[CONFIG/4+1]=PhysicalAddr(input->act.q8.code);
    SP_DMEM[CONFIG/4+2]=PhysicalAddr(&q4f_return[slot]);
    SP_DMEM[CONFIG/4+4]=0;
    MEMORY_BARRIER();
    start_tile(0);
    q4o.slot=slot;
    return (int)slot;
}

/* Joins the running job, if any, and starts this one. Returns its slot, or -1. */
int tb_pk_q4o_start("""


def kernels(data):
    page = "enum { CODE_Q4 = 1, CODE_Q6, CODE_STRIP, CODE_Q8 };"
    data = edit(data, page, page + "\n" + (KERNEL / "value_rsp_words.inc").read_text() +
                "static const _Alignas(16) int16_t vf_constants[8]={0xff,0x100,-6144,-5120,-4096,-3072,-2048,0};")
    data = edit(data, "[4] = {tb_pk_q8_start,tb_pk_q8_end,0x1000u,352u,NULL,0,0},",
                "[4] = {(const uint8_t *)vf_code,(const uint8_t *)vf_code+sizeof vf_code,0x1000u,sizeof vf_code,\n"
                "           (const void *)vf_constants,16u,0xfe0u},")
    data = edit(data, "        if (project_q8(sp, input, packet, out))\n",
                "        if (false && project_q8(sp, input, packet, out)) /* page 4 holds value_rsp.S */\n")
    data = edit(data, "\n/* Joins the running job, if any, and starts this one. Returns its slot, or -1. */\nint tb_pk_q4o_start(", START)
    return edit(data, "    if (!sp || sp->failed || !input || !packet || (((uintptr_t)input|(uintptr_t)packet)&15) ||\n"
                "        input->format!=TB_PK_Q4 || (input->cols!=512 && input->cols!=768) ||\n",
                "    if (!sp || sp->failed || !input || !packet || (((uintptr_t)input|(uintptr_t)packet)&15)) return -1;\n"
                "    if (input->format==TB_PK_Q8_A12) return vf_begin(sp,input,packet,bytes,running);\n"
                "    if (input->format!=TB_PK_Q4 || (input->cols!=512 && input->cols!=768) ||\n")


def apply(unit, data):
    if unit.name == "native.c":
        return edit(data, "page==8u ? ov_project(sp,input,packet,bytes,out) :",
                    "page==8u || page==4u ? ov_project(sp,input,packet,bytes,out) :")
    return kernels(data) if unit.name == "packed_kernels.c" else data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
