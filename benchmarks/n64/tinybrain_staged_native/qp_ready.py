"""Paired Q4 command for --q4-fast, --fast-loops, --beside. Same RSP dots and DMA."""
from mixed_direct_build import edit

PREP = r"""
/* adjusted[] is used by Q6 only. On Q4 it holds two command words and an
 * exponent, recorded at completion of each preparation, even on slot reuse. */
struct qp_meta { uint32_t ab, cs; int exponent; };
_Static_assert(sizeof(struct qp_meta)==sizeof(((struct tb_pk_input *)0)->adjusted),
               "qp input metadata");
static int q4f_alpha(const struct tb_pk_input *, unsigned, int16_t *);
static void qp_prepare(struct tb_pk_input *x, unsigned slabs)
{
    int16_t c[4] = {0};
    int e = q4f_alpha(x, slabs, c);
    const struct qp_meta m = {
        ((uint32_t)(uint16_t)c[0]<<16) | (uint16_t)c[1],
        ((uint32_t)(uint16_t)c[2]<<16) | slabs, e
    };
    memcpy(x->adjusted, &m, sizeof m);
}
"""

def apply(data):
    # Before cache_claims.inputs so its writebacks still attach to the same slab.
    a=data.index('bool tb_pk_prepare(struct tb_pk_input *prepared, enum tb_pk_format format,\n                   const float *vector, unsigned cols)\n{')
    b=data.index('bool tb_pk_prepare_slab(struct tb_pk_input *to, const float *x, unsigned slab)\n{')
    i=min(a,b)
    data=data[:i]+PREP+data[i:]
    data=edit(data, '        prepared->format = format;\n        prepared->cols = cols;\n',
                    '        prepared->format = format;\n        prepared->cols = cols;\n'
                    '        if (format == TB_PK_Q4) qp_prepare(prepared, cols/256);\n')
    data=edit(data, '    if (slab == 2) to->cols = 768;\n',
                    '    if (slab == 2) { to->cols = 768; qp_prepare(to, 3); }\n')
    data=edit(data, '''        q4o.alpha[3]=q4o.alpha[2]=0;
        q4o.exponent=q4f_alpha(input,slabs,q4o.alpha);
''','''        memcpy(q4o.alpha, input->adjusted, 8);
        memcpy(&q4o.exponent, &input->adjusted[2], 4);
''')
    data=edit(data, '''    int16_t a[4]={0}, b[4]={0};
    q4f_exp[slot]=q4f_alpha(x,slabs,a);
    q4f_exp[slot+2]=q4f_alpha(y,slabs,b);
''','''    _Static_assert(sizeof q4f_return[0] == 272, "qp second return at +544");
    (void)slabs;
    struct qp_meta a, b;
    memcpy(&a, x->adjusted, sizeof a);
    memcpy(&b, y->adjusted, sizeof b);
    q4f_exp[slot]=a.exponent;
    q4f_exp[slot+2]=b.exponent;
''')
    i=data.index('    SP_DMEM[Q4F_ALPHA/4]=',data.index('int tb_pk_qp_start(struct tb_pk_sp *sp,const struct tb_pk_input *x'))
    j=data.index('    MEMORY_BARRIER();',i)
    data=data[:i]+'''    SP_DMEM[Q4F_ALPHA/4]=a.ab;
    SP_DMEM[Q4F_ALPHA/4+1]=a.cs;
    SP_DMEM[0xfe0/4]=b.ab;
    SP_DMEM[0xfe0/4+1]=b.cs;
    SP_DMEM[CONFIG/4]=PhysicalAddr(packet);
    SP_DMEM[CONFIG/4+1]=PhysicalAddr(x->act.q4);
    SP_DMEM[CONFIG/4+2]=PhysicalAddr(&q4f_return[slot]);
    SP_DMEM[CONFIG/4+4]=0;
    SP_DMEM[CONFIG/4+5]=PhysicalAddr(y->act.q4);
'''+data[j:]
    # 00c  lh s5, 0xfb6(zero)       slab count in the unused fourth half
    # 014  addiu a2, s2, 544        slot+2, three clocks after lw s2
    return edit(data, '0x8c120fc8, 0x8c150fcc, 0x8c170fd4, 0x8c060fd8',
                      '0x8c120fc8, 0x84150fb6, 0x8c170fd4, 0x26460220')

# Author — Codex GPT-6 · rsp-moves · 01a2cd09-4ef9-7771-b952-2640331c5670
