"""Final source pass for one live Q4W decode. No changes to the selected action arrays."""
from pathlib import Path
import re
from resident_frequency_build import edit

DECL = """
extern unsigned je_live,je_job;
extern void je_record(unsigned,unsigned,unsigned,unsigned), je_native(unsigned,unsigned);
"""


def native(s):
    at = "struct v8_image_c {"
    s = edit(s, at, Path(__file__).with_suffix(".inc").read_text() + "\n" + at)
    at = "    tbmt_mark(i,mark[i].tick);"
    s = edit(s, at, at + """
    if (i==2) { je_base=(unsigned)mark[i].tick; je_live=1; }
    if (i==3) {
        je_live=0;
        je_ticks=(unsigned)(mark[i].tick-mark[2].tick);
        je_wrap=(unsigned)((mark[i].tick>>32)-(mark[2].tick>>32));
    }""")
    at = '    debugf(TAG ",IDS,prefill='
    s = edit(s, at, "    if (controller.quiesced && end>=3) je_report();\n" + at)
    s = edit(s, "    owner=op;", "    if (je_live) je_record(1,op,(unsigned)now,owner);\n    owner=op;")
    # Allocate before early posts, separately from the current consumer.
    s = edit(s, "    jv.rows=rows;", """    jv.rows=rows;
    if (je_live) {
        je_group=je_max+1;
        je_max+=requests;
        je_emit(je_group,13,kind,je_now(),(unsigned)(uintptr_t)rows);
    }""")
    at = "    jv.wanted=request;"
    s = edit(s, at, at + """
    if (je_live) {
        je_job=je_group+request;
        unsigned layer=jv.kind==JV_HEAD ? 255u : jv.layer;
        unsigned detail=jv.kind==JV_HEAD ? 255u : jv.kind==JV_ATTN ? jva_role : jv.expert;
        je_record(2,jv.kind,je_now(),layer<<24 | detail<<16 | request);
    }""")
    at = "static int jv_step(void *ctx,const struct jg_action *a)"
    s = edit(s, at, at.replace("jv_step","je_step_inner"))
    at = "static const void *jv_read(void *ctx,unsigned request)"
    s = edit(s, at, """static int jv_step(void *ctx,const struct jg_action *a)
{
    if (!je_live) return je_step_inner(ctx,a);
    unsigned prev=je_job;
    je_job=je_group+a->request;
    int rc=je_step_inner(ctx,a);
    if (rc==JG_DONE)
        je_record(14,a->opcode,je_now(),(unsigned)(a-jv.rows)<<16 | (unsigned)a->cart<<8 | a->ram);
    je_job=prev;
    return rc;
}

""" + at)
    s = edit(s, "    return jv.payload;", """    if (je_live) je_record(10,jv.slot,je_now(),(unsigned)(uintptr_t)jv.payload);
    return jv.payload;""")
    s = edit(s, "    jv.pull=false;", """    if (je_live) { je_record(11,jv.slot,je_now(),jv.wanted); je_job=0; }
    jv.pull=false;""")
    # Associate every descriptor with its original job, even if HEAD jumps.
    at = "    v8c_poke(c,V8R_TAIL,(++v8c_roll.posted)&63u);"
    s = edit(s, at, at + """
    if (je_live) {
        je_sd[(v8c_roll.posted-1)&63]=je_job;
        je_record(3,sectors,je_now(),lba);
    }""")
    s = edit(s, "    uint32_t start=v8c_clock(),tail=v8c_roll.posted&63u;", """    uint32_t start=v8c_clock(),tail=v8c_roll.posted&63u;
    unsigned pending=0,pend=0,seen=0;""")
    s = edit(s, "        v8c_roll.head=head;", """        if (je_live) {
            unsigned now=je_now();
            for (unsigned seq=v8c_roll.head;seq<head;++seq)
                je_emit(je_sd[seq&63],5,seq&63,now,seq);
            if (seen && head!=v8c_roll.head)
                je_emit(je_sd[v8c_roll.head&63],4,v8c_roll.head&63,pend,v8c_roll.posted-v8c_roll.head);
            seen=head<v8c_roll.posted;
            if (seen) pend=now;
            if (drain ? raw==(V8R_ECHO|(tail<<16)|tail) : head>=need) {
                if (seen) je_emit(je_sd[head&63],4,head&63,pend,v8c_roll.posted-head);
                if (need) je_emit(je_sd[(need-1)&63],15,pending,start,now-start);
            } else { pending=1; pend=now; }
        }
        v8c_roll.head=head;""")
    # Preserve the immediate PI status sample and issue timestamp.
    for expr,src in (("ram,source,sectors*512u","source"),
                     ("ram,v8c_roll_source(page),sectors*512u","v8c_roll_source(page)"),
                     ("ram,source,bytes","source")):
        pos = s.index("dma_read_raw_async("+expr+");")
        pos = s.index(";", s.index("c->first_pi=*PI_STATUS",pos))+1
        s = s[:pos] + f"""
        if (je_live) {{
            je_record(6,sectors,issued,lba);
            je_record(12,0,issued,{src});
        }}""" + s[pos:]
    start = s.index("static inline void v8c_idle(")
    end = s.index("\n}",start)+2
    idle = s[start:end].replace("void v8c_idle(", "void je_payload_idle(")
    idle = edit(idle,"    do {","    unsigned busy=0, last=0;\n    do {")
    idle = edit(idle,"if (!(c->last_pi&3u)) return;", """if (!(c->last_pi&3u)) {
            if (je_live) {
                unsigned now=je_now();
                je_record(7,busy,t,now-t);
                je_record(8,busy,now,busy ? now-last : 0);
            }
            return;
        }
        if (je_live) { busy=1; last=je_now(); }""")
    s = s[:end] + "\n" + idle + s[end:]
    s, count = re.subn(r'(?m)^( +)v8c_idle\(c\);\n\1((?:uint32_t )?idle=v8c_clock\(\);)',
                       r'\1je_payload_idle(c);\n\1\2', s)
    if count != 4:
        raise ValueError("payload PI sites changed")
    for code in (229,256,108):
        at=f"    if (v8c_tuple()!=V8C_BOOT) v8c_retain(c,{code});"
        s=edit(s,at,at+"\n    if (je_live) je_record(9,0,je_now(),0);")
    return s


def kernel(s):
    s=DECL+s
    anchor="    while ((*SP_STATUS & mask) != target) {"
    s=edit(s,anchor,"    unsigned stalled=0;\n"+anchor+"\n        stalled=1;")
    at="    return true;\n}\n\nstatic bool transfer("
    s=edit(s,at,"""    if (je_live && (stalled || mask!=(DMA_MASK|SP_STATUS_HALTED))) {
        unsigned kind = mask==DMA_MASK ? 18 : target==SP_STATUS_HALTED ? 19 :
                        (target&SP_STATUS_HALTED) ? 20 : 21;
        je_record(kind,stalled,start,pk_count()-start);
    }
"""+at)
    s=edit(s,"    *SP_DMA_SPADDR = address;","    unsigned stamp=pk_count();\n    *SP_DMA_SPADDR = address;")
    s=edit(s,"    return wait_sp(DMA_MASK, 0);","""    if (je_live) je_record(17,receive,stamp,address<<16 | bytes);
    return wait_sp(DMA_MASK, 0);""")
    s,sites=re.subn(r'(?m)^( +)(\*SP_PC = (pc|JPD_STRIP_PC);[^;]*;\s*\*SP_STATUS = [^;]+;)',
                     r'\1unsigned fire=pk_count();\n\1\2\n\1if (je_live) je_record(16,0,fire,\3);',s)
    s,folds=re.subn(r'(?m)^( +)((?:reduce\(input, previous_slab,|(?:fold_q8|q4s_fold|fold_strip)\()[^;]+\));',
                     r'\1do { unsigned fold=pk_count(); \2; if (je_live) je_record(22,0,fold,pk_count()-fold); } while (0);',s)
    q6d = "bool tb_pk_project_q6_down(" in s
    if q6d:
        # Bracket each of the three ordered folds, including the SIG1 return.
        s=edit(s, "#define Q6D_FOLD(expr) do { expr; } while (0)",
               "#define Q6D_FOLD(expr) do { unsigned fold=pk_count(); expr; "
               "if (je_live) je_record(22,0,fold,pk_count()-fold); } while (0)")
    if (sites,folds)!=(2+int(q6d),7):
        raise ValueError((sites,folds))
    return s


def apply(unit,s):
    if unit.name=="native.c":
        return native(s)
    if unit.name=="packed_kernels.c":
        return kernel(s)
    if unit.name=="v8_staged_file.c":
        s=DECL+s
        for at,kind in [("visit->ticket=action->request;",2),("memcpy(visit->out+f->offset",10),
                        ("if (file->copied) file->copied(file->context,f->valid);",11)]:
            if kind==11:
                s=edit(s,at,at+"\n        je_native(11,action->request);")
            else:
                s=edit(s,at,f"je_native({kind},action->request);\n        "+at)
    return s
# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
