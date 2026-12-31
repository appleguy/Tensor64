"""Sum a whole Q8 band of the attention's V on the RSP, one job behind the CPU.

joint_wave_build.py --value-rsp applies this after overlap.py. Program: value_rsp.S (IMEM page 4).
The band in RDRAM and the 12-bit input codes stay as they are. The half-float scales of these
weights lie between 2^-12 and 2^-7, so 2^22 times a scale is an exact 16-bit integer. The input's 24
group scales become 16-bit integers with one common exponent; the product of both scales is used whole. The sums return
in the slots of the Q4 bands, so tb_pk_q4f_join, tb_pk_q4f_convert and the ov_ code of overlap.py
serve both formats.
"""
from pathlib import Path

from mixed_direct_build import edit

KERNEL = Path(__file__).resolve().parent.parent / "tinybrain_packed_kernels"

WORDS = "value_rsp_words.inc"       # --value-inline: value_rsp2, both sums of a tile inlined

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
        const int e=peak ? 142-(int)(peak>>23) : 0;
        const uint32_t half_bits=(uint32_t)(127+e/2)<<23, rest_bits=(uint32_t)(127+e-e/2)<<23;
        float half, rest;
        memcpy(&half,&half_bits,sizeof half);
        memcpy(&rest,&rest_bits,sizeof rest);
        for (unsigned g=0;g<24;g+=2) {
            const int a=(int)(input->act.q8.scale[g]*half*rest+0.5f), b=(int)(input->act.q8.scale[g+1]*half*rest+0.5f);
            alpha[g/2]=(uint32_t)(a<65535 ? a : 65535)<<16|(uint32_t)(b<65535 ? b : 65535);
        }
        /* sum = value * 2^(e - 2), and tb_pk_q4f_convert takes off exponent - 29 */
        q4o.exponent=27+e;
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
    VF_START
    return (int)slot;
}

/* Joins the running job, if any, and starts this one. Returns its slot, or -1. */
int tb_pk_q4o_start("""


CHECK = """
/* --check-value: each band summed again in double precision, for the difference. Emulator only, slow. */
static double vf_want[2][64];
static bool vf_on[2];
struct { double error,size,worst; unsigned rows,off,band; } vf_check;
static void vf_reference(const int16_t *x,const float *alpha,const uint8_t *band,double *out)
{
    for (unsigned r=0;r<64;++r) out[r]=0;
    for (unsigned t=0;t<24;++t,band+=2176)
        for (unsigned g=0;g<8;++g)
            for (unsigned r=0;r<8;++r) {
                const uint8_t *s=band+2048+2*(8*g+r);
                const unsigned h=s[0]|(unsigned)s[1]<<8, at=t/8*256+32*g;
                int sum=0;
                for (unsigned c=0;c<32;++c) sum+=(int8_t)band[256*g+8*c+r]*x[at+c];
                out[t%8*8+r]+=(double)sum*alpha[t/8*8+g]*((h&1023u)|1024u)*(double)(1u<<(h>>10))*0x1p-25;
            }
}
static void vf_compare(unsigned slot,const float *out)
{
    double error=0,size=0;
    if (!vf_on[slot]) return;
    vf_on[slot]=false;
    for (unsigned r=0;r<64;++r) {
        const double d=out[r]-vf_want[slot][r];
        error+=d*d;
        size+=vf_want[slot][r]*vf_want[slot][r];
    }
    vf_check.error+=error; vf_check.size+=size; vf_check.rows+=64;
    if (error>1e-6*size) ++vf_check.off;
    if (error>vf_check.worst*size) { vf_check.worst=error/size; vf_check.band=vf_check.rows/64; }
}
"""


def kernels(data, check):
    page = "enum { CODE_Q4 = 1, CODE_Q6, CODE_STRIP, CODE_Q8 };"
    data = edit(data, page, page + "\n" + (KERNEL / WORDS).read_text() +
                "static const _Alignas(16) int16_t vf_constants[8]={0xff,0x100,-6144,-5120,-4096,-3072,-2048,0};")
    data = edit(data, "[4] = {tb_pk_q8_start,tb_pk_q8_end,0x1000u,352u,NULL,0,0},",
                "[4] = {(const uint8_t *)vf_code,(const uint8_t *)vf_code+sizeof vf_code,0x1000u,sizeof vf_code,\n"
                "           (const void *)vf_constants,16u,0xfe0u},")
    data = edit(data, "        if (project_q8(sp, input, packet, out))\n",
                "        if (false && project_q8(sp, input, packet, out)) /* page 4 holds value_rsp.S */\n")
    if check:
        data = edit(data, "void tb_pk_q4f_convert(unsigned slot, float *out)\n{\n", CHECK +
                    "static void vf_convert(unsigned slot,float *out);\nvoid tb_pk_q4f_convert(unsigned slot, float *out)\n{\n"
                    "    vf_convert(slot,out);\n    vf_compare(slot,out);\n}\nstatic void vf_convert(unsigned slot,float *out)\n{\n")
    data = edit(data, "\n/* Joins the running job, if any, and starts this one. Returns its slot, or -1. */\nint tb_pk_q4o_start(",
                START.replace("    VF_START\n", "    vf_reference(input->act.q8.code[0],input->act.q8.scale,packet,vf_want[slot]);\n    vf_on[slot]=true;\n" if check else ""))
    return edit(data, "    if (!sp || sp->failed || !input || !packet || (((uintptr_t)input|(uintptr_t)packet)&15) ||\n"
                "        input->format!=TB_PK_Q4 || (input->cols!=512 && input->cols!=768) ||\n",
                "    if (!sp || sp->failed || !input || !packet || (((uintptr_t)input|(uintptr_t)packet)&15)) return -1;\n"
                "    if (input->format==TB_PK_Q8_A12) return vf_begin(sp,input,packet,bytes,running);\n"
                "    if (input->format!=TB_PK_Q4 || (input->cols!=512 && input->cols!=768) ||\n")


def apply(unit, data, check=False, v12=False):
    if unit.name == "native.c":
        if v12:
            # Change only the queued PI item, after placement. Covers the prompt,
            # retained fills and later tokens. Card, cache and launch sizes stay logical.
            post = "    vq.pi[VQ_AT(vq.pi_put)]=(struct vq_pi_item)"
            data = edit(data, post, "    if (bytes==52224u) bytes=51472u;\n" + post)
            loop = "    for (unsigned tile=0;s->offset!=1152u && tile<s->tiles;tile++)"
            # The production V reader never touches weights on the CPU. The optional
            # double reference reads the whole packet, including the code planes.
            if check:
                debug = "    if (bytes==52224u) {\n        for (unsigned j=0;j<51472u;j+=16) SC_LINE(ram+j);\n    } else "
                data = edit(data, loop, debug + loop.strip())
            else:
                data = edit(data, loop, loop.replace("tile<s->tiles", "s->offset!=2048u && tile<s->tiles"))
        return edit(data, "page==8u ? ov_project(sp,input,packet,bytes,out) :",
                    "page==8u || page==4u ? ov_project(sp,input,packet,bytes,out) :")
    if unit.name != "packed_kernels.c":
        return data
    data = kernels(data, check)
    if not v12:
        return data
    words = globals().get("WORDS", "value_rsp_words.inc")
    # Main before --value-inline has no WORDS selector. Prefer the faster page there.
    inline = "WORDS" not in globals() or words == "value_rsp2_words.inc"
    short = "value12i_words.inc" if inline else "value12_words.inc"
    data = edit(data, (KERNEL / words).read_text(), (KERNEL / short).read_text())
    data = edit(data, "static const _Alignas(16) int16_t vf_constants[8]={0xff,0x100,-6144,-5120,-4096,-3072,-2048,0};", "")
    data = edit(data, "(const void *)vf_constants,16u,0xfe0u", "NULL,0,0")
    if check:
        data = edit(data, "    for (unsigned t=0;t<24;++t,band+=2176)", """    const unsigned base=(int16_t)(((unsigned)band[2148]<<8)|band[2149])+6144;
    for (unsigned t=0;t<24;++t,band+=2144+(t==1 ? 16 : 0))""")
        data = edit(data, """                const uint8_t *s=band+2048+2*(8*g+r);
                const unsigned h=s[0]|(unsigned)s[1]<<8, at=t/8*256+32*g;""",
                    """                const uint8_t *s=band+2048+(g/4)*48+r+8*((g/2)&1);
                const unsigned h=base+16u*s[16+16*(g&1)]+((s[0]>>(g&1 ? 0 : 4))&15u);
                const unsigned at=t/8*256+32*g;""")
    return data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
