"""Measure actual layer-zero activation through first down dispatch in b18."""
from pathlib import Path
from resident_frequency_build import edit


def apply(unit, data):
    if unit.name == "tinybrain.c":
        anchor = "static bool exec_drain(void *ctx, const struct v8x_batch *batch) { (void)ctx; (void)batch; return tb_pk_drain(&packed_sp); }"
        data = edit(data, anchor, """extern void op6_released(void), op6_begin(void), op6_end(void);
static bool exec_drain(void *ctx, const struct v8x_batch *batch) {
    (void)ctx; (void)batch;
    if (!tb_pk_drain(&packed_sp)) return false;
    op6_released();
    return true;
}""")
        data = edit(data, "    tbmt_switch(ACTIVATE);", "    tbmt_switch(ACTIVATE);\n    op6_begin();")
        data = edit(data, "    tbmt_switch(DOWN);", "    op6_end();\n    tbmt_switch(DOWN);")
        anchor = "            if (!tb_pk_project(&packed_sp,&projection_input[i],packet,bytes,64,jobs[i].out+row))"
        return edit(data, anchor, """            if (down && !row && i==first) {
                extern void op6_consume(void);
                op6_consume();
            }
""" + anchor)
    if unit.name != "native.c":
        return data

    def after(anchor, code):
        nonlocal data
        data = edit(data, anchor, anchor + "\n" + code)

    # The observer text otherwise overruns the fixed V-fold reservation.
    # Keep the head index const but place its bytes after that reservation.
    anchor = "static const struct jvt_packet jvt_head_keys[]="
    data = edit(data, anchor, anchor[:-1] + ' __attribute__((section(".data.op6_keys")))=')
    # Specialize the existing idle loop to expose its first sample on the
    # split and serial joins. All other callers still use the original API.
    idle = "static inline void v8c_idle(struct v8_image_c *c)"
    data = edit(data, idle, Path(__file__).with_suffix(".inc").read_text() +
                "static inline void op6_idle(struct v8_image_c *c,unsigned *first)")
    after("        c->last_pi=*PI_STATUS;", "        if (first) { *first=c->last_pi; first=NULL; }")
    after("    v8c_retain(c,101);\n}", idle + " { op6_idle(c,NULL); }")
    after("    phase_index=i;", "    op6_base=(unsigned)tick; op6_wave=0;")
    after("    if (batch->expert>=MRD_EXPERTS || !mr_wave.active) v8c_retain(&controller,232);",
          """    if (op==batch->ops && !mr_wave.layer && (rh.phase==1 || rh.phase==2)) {
        struct mrd_transfer p;
        unsigned e=batch->expert, id=mr_wave.slot_by_expert[e];
        if (op6 || op6_n>=28 || op6_wave>=mr_wave.limit/MR_BANDS ||
            mr_wave.batch[op6_wave]!=e || !mrd_lookup(0,e,MRD_GATE_PACKETS,&p))
            v8c_retain(&controller,269);
        op6=&op6_rows[op6_n++];
        op6->phase=rh.phase; op6->wave=op6_wave++; op6->expert=e; op6->lba=p.lba;
        op6->src=id>=mr_wave.count ? 0 : mr_wave.prior[id]==e ? 2 : 1;
    }""")
    after("    v8c_poke(c,V8C_LIST,V8R_START);", "    ++op6_session;")
    after("    uint32_t a=V8R_RING+16*(v8c_roll.posted&63u);", """    if (op6_match(lba)) {
        op6->admit=op6_now();
        op6->session=op6_session; op6->seq=v8c_roll.posted;
    }""")
    after("    v8c_poke(c,V8R_TAIL,(++v8c_roll.posted)&63u);",
          "    if (op6_match(lba)) op6->tail=op6_now();")
    after("        v8c_roll.head=head;", """        if (op6 && op6->wait && !op6->seen) {
            op6->seen=op6_now(); op6->head=head;
        }""")
    # Only the readiness poll for this descriptor, never another HEAD
    # sample while the controller is posting unrelated packets.
    for anchor, key in (
        ("    v8c_roll_observe(c,p->seq+1,false);\n    p->ready=true;", "lba"),
        ("    v8c_roll_observe(c,v8c_roll.posted,true);\n    v8c_roll.ready=true;", "t->lba"),
        ("        v8c_roll_observe(c,v8c_roll.posted,true);\n        uint32_t elapsed=v8c_clock()-selected;", "lba"),
    ):
        data = edit(data, anchor, f"    if (op6_match({key})) op6->wait=op6_now();\n" +
                    anchor + f"\n    if (op6_match({key})) op6->ready=op6_now();")
    after("        v8c_roll_submit(&controller,key,lba,sectors,a->cart);",
          "        if (op6_match(lba)) op6->page=a->cart;")
    after("        v8c_roll_start(&controller,key,lba,sectors,a->cart,ram);",
          "        if (op6_match(lba)) op6->slot=a->ram;")
    after("    v8c_hp.issued=issued;", "    if (op6_match(lba)) op6->slot=ram!=tbmd_packet();")
    after("    dma_read_raw_async(t->ram,t->source,n);",
          "    if (op6_match(t->lba)) op6->issue=issued-op6_base;")
    after("    if (v8c_roll.ram!=t->ram || v8c_tuple()!=V8C_PWD0) v8c_retain(c,275);",
          "    unsigned op6_status;")
    data = edit(data, "    unsigned op6_status;\n    v8c_idle(c);",
                "    unsigned op6_status;\n    op6_idle(c,&op6_status);")
    after("    uint32_t issued=v8c_clock(), idle=issued, joined=issued;",
          "    unsigned op6_poll=0,op6_status=0;")
    data = edit(data, "        v8c_idle(c);\n        idle=v8c_clock();",
                "        op6_poll=v8c_clock();\n        op6_idle(c,&op6_status);\n        idle=v8c_clock();")
    for suffix, args in (
        ("    ++c->restored;", "lba,v8c_hp.issued,c->first_pi,start,status"),
        ("}\n\n#ifdef V8C_ROLL_PREFETCH", "lba,v8c_roll.issued,c->first_pi,t,status_at_join"),
        ("#ifdef V8C_SPLIT_POST_WRITE", "t->lba,op6 ? op6_base+op6->issue : 0,c->first_pi,begin,op6_status"),
        ("    c->cache_ticks+=clean-ready;", "lba,issued,c->first_pi,op6_poll,op6_status"),
    ):
        data = edit(data, "    c->restore_ticks+=v8c_clock()-joined;\n" + suffix,
                    "    unsigned restored=v8c_clock();\n    c->restore_ticks+=restored-joined;\n"
                    f"    op6_joined({args},idle,joined,restored);\n" + suffix)
    data = edit(data, "const void *jv_down(unsigned layer,", "static const void *op6_read(unsigned layer,")
    anchor = "void jv_down_release(void) {"
    data = edit(data, anchor, """const void *jv_down(unsigned layer,unsigned expert,unsigned row,unsigned cols,
                    unsigned format,jv_fetch fetch)
{
    if (op6 && !row) op6->enter=op6_now();
    const void *p=op6_read(layer,expert,row,cols,format,fetch);
    if (op6 && !row) op6->ret=op6_now();
    return p;
}
""" + anchor)
    after("        jpa_report(end);", r'''        for (unsigned k=0;k<op6_n;k++) {
            const struct op6_visit *r=&op6_rows[k];
            debugf(TAG ",OP6,i=%u,l=0,e=%u,w=%u,src=%u,release=%u,begin=%u,end=%u,eligible=%u,"
                "tail=%u,seen=%u,head=%u,ready=%u,enter=%u,issue=%u,status=%u,poll=%u,busy=%u,"
                "idle=%u,ack=%u,restore=%u,ret=%u,consume=%u,s=%u,seq=%u,page=%u,slot=%u,wait=%u,admit=%u\n",
                r->phase,r->expert,r->wave,r->src,r->release,r->begin,r->end,r->end,
                r->tail,r->seen,r->head,r->ready,r->enter,r->issue,r->status,r->poll,r->busy,
                r->idle,r->ack,r->restore,r->ret,r->consume,r->session,r->seq,r->page,r->slot,r->wait,r->admit);
        }''')
    return data
