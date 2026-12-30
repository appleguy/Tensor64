"""Guest-only calibration on the first two packets of each live transition."""
from pathlib import Path
from resident_frequency_build import edit


def apply(unit, data):
    def after(anchor, code):
        nonlocal data
        data = edit(data, anchor, anchor+"\n"+code)

    if unit.name == "packed_kernels.c":
        after("            q4s_fold(input,packet,out,done,end);",
              "            if (last) { extern void cal_fold(void); cal_fold(); }")
        after("    fold_strip(input, 2, tiles, packet, out);",
              "    { extern void cal_fold(void); cal_fold(); }")
        return data
    if unit.name == "tinybrain.c":
        after("    jip_role=op->role==V8A_GATE ? 3u : 4u;",
              "    if (!i) { extern void cal_dispatch(void); cal_dispatch(); }")
        anchor = "            if (!tb_pk_head_band(&state,hp_row(i),p,hp_valid(i),hp_rows(i))) goto fault;"
        return edit(data, anchor, "            { extern void cal_dispatch(void); cal_dispatch(); }\n"+anchor)
    if unit.name != "native.c":
        return data
    anchor = "static inline int v8c_hp_start("
    data = edit(data, anchor, Path(__file__).with_suffix(".inc").read_text()+anchor)
    after("    phase_index=i;", """    if (i==2) cal_base=(unsigned)tick;""")
    # Pair the observed descriptor with its own READY, rather than an
    # unrelated HEAD sample while posting or restoring an earlier ticket.
    after("        uint64_t prior=v8c_roll.publish;", """        if (rh.phase==2 && a->request<2 && !cal[0][a->request].lba) {
            cal_watch=&cal[0][a->request];
            *cal_watch=(struct cal_event){
                .l=jv.layer,.e=jv.expert,.lba=lba,.sd=sectors*512u,
                .pi=packet.padded,.valid=packet.valid,.src=v8c_roll_source(a->cart),
                .epoch=v8c_roll.epoch,.seq=v8c_roll.posted,.admit=cal_now()};
        }""")
    after("    v8c_poke(c,V8R_TAIL,(++v8c_roll.posted)&63u);",
          "    if (cal_watch) { cal_watch->tail=cal_now(); cal_watch=NULL; }")
    after("        uint64_t prior=v8c_roll.wait;", """        if (rh.phase==2 && a->request<2 && cal[0][a->request].lba==lba) {
            cal_watch=&cal[0][a->request];
            cal_watch->wait=cal_now();
        }""")
    after("        v8c_roll.head=head;", """        if (cal_watch && cal_watch->wait && !cal_watch->seen) {
            cal_watch->seen=cal_now(); cal_watch->head=head;
        }""")
    after("        v8c_roll_ready(&controller,key,lba,sectors,a->cart);",
          "        if (cal_watch) { cal_watch->ready=cal_now(); cal_watch=NULL; }")
    after("        v8c_roll_start(&controller,key,lba,sectors,a->cart,ram);",
          """        if (rh.phase==2 && a->request<2 && cal[0][a->request].lba==lba) {
            cal_pi=&cal[0][a->request]; cal_pi->slot=a->ram;
        }""")
    after("                        v8c_hp_start(&controller,lba,sectors,source,ram);",
          """            if (!rc && head && rh.phase==2 && a->request<2) {
                cal_pi=&cal[1][a->request];
                *cal_pi=(struct cal_event){
                    .lba=lba,.slot=a->ram,.src=source,.epoch=v8c_roll.epoch,
                    .pi=sectors*512u,.valid=hp_valid(a->request)};
            }""")
    for suffix,args in (
        ("    ++c->restored;", "v8c_hp.issued,c->first_pi,start,status"),
        ("}\n\n#ifdef V8C_ROLL_PREFETCH", "v8c_roll.issued,c->first_pi,t,status_at_join"),
    ):
        data = edit(data, "    c->restore_ticks+=v8c_clock()-joined;\n"+suffix,
                    "    unsigned restored=v8c_clock();\n    c->restore_ticks+=restored-joined;\n"
                    f"    cal_join({args},idle,joined,restored);\n"+suffix)
    anchor = "    return jv.payload;"
    data = edit(data, anchor, """    if (rh.phase==2 && request<2) {
        struct cal_event *r=&cal[0][request];
        if (jv.kind==JV_RING && r->lba && r->l==jv.layer && r->e==jv.expert)
            cal_use=r;
        if (jv.kind==JV_HEAD) cal_use=&cal[1][request];
    }
""" + anchor)
    after("    jv.pull=false;", "    cal_use=NULL;")
    anchor = '    debugf(TAG ",IDS,prefill='
    return edit(data, anchor, r'''    if (!bad) {
        /* Clock-pair cost is a separate witness outside all operator spans. */
        for (unsigned k=0;k<32;k++) {
            unsigned a=v8c_clock(), b=v8c_clock();
            cal_cost+=b-a; ++cal_pairs;
        }
        debugf(TAG ",CALCLK,hz=46875000,pairs=%u,cost=%u\n",cal_pairs,cal_cost);
        for (unsigned kind=0;kind<2;kind++) for (unsigned j=0;j<2;j++) {
            const struct cal_event *r=&cal[kind][j];
            if (!r->lba) continue;
            debugf(TAG ",CAL,i=2,kind=%u,l=%u,e=%u,j=%u,slot=%u,src=%u,epoch=%u,lba=%u,sd=%u,pi=%u,valid=%u,"
                "seq=%u,admit=%u,tail=%u,wait=%u,seen=%u,head=%u,ready=%u,issue=%u,status=%u,poll=%u,"
                "busy=%u,idle=%u,ack=%u,restore=%u,enter=%u,fold=%u\n",
                kind,r->l,r->e,j,r->slot,r->src,r->epoch,r->lba,r->sd,r->pi,r->valid,
                r->seq,r->admit,r->tail,r->wait,r->seen,r->head,r->ready,r->issue,r->status,r->poll,
                r->busy,r->idle,r->ack,r->restore,r->enter,r->fold);
        }
    }
''' + anchor)
