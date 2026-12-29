"""Guarded follow FPGA only. Same TBRF route, cache and padded PI."""
import sys
import build
from resident_frequency_build import frequency, configure, check_lookup, edit


def backend(data):
    marker="static inline int v8_image_c_begin("
    data=edit(data,marker,(build.HERE/"resident_follow.inc").read_text()+"\n"+marker)
    data=edit(data,"    if (!hit) {\n        if (!v8c_command", """    bool follow=head==3 && owner==5;
    if (fc.active && !follow) v8c_retain(c,192);
    if (follow) {
        source=fc_read(c,lba,&selected);
        ready=v8c_clock();
        ++c->stages;
    } else if (!hit) {
        if (!v8c_command""")
    data=edit(data,"    v8c_poke(c,V8C_MODE,0x53430006u);","""    bool pending=false;
    if (follow) {
        fc_observe(c,fc.head,false);
        pending=fc.head<fc.tail;
    } else v8c_poke(c,V8C_MODE,0x53430006u);""")
    data=edit(data,"    v8c_poke(c,V8C_MODE,0x53430000u);", """    if (follow) {
        struct fc_totals *m=fc_stat+rh.phase;
        if (!ok || (c->last_mode>>16)!=0x5b06 || sc64aux_pi_reset_count()!=c->epoch)
            v8c_retain(c,193);
        if (pending) { ++m->pending; m->pi_pending+=idle-issued; }
        else { ++m->quiet; m->pi_quiet+=idle-issued; }
        if (fc.next==16) fc_close(c,m);
    } else v8c_poke(c,V8C_MODE,0x53430000u);""")
    data=edit(data,"if ((v8c_peek(c,V8C_MODE)>>16)!=0x5b00) v8c_retain(c,109);",
              "if ((v8c_peek(c,V8C_MODE)>>16)!=(fc.active ? 0x5b06u : 0x5b00u)) v8c_retain(c,109);")
    return edit(data,"if (!c || !c->active) return -1;\n    v8c_idle(c);",
                "if (!c || !c->active) return -1;\n    if (fc.active) v8c_retain(c,194);\n    v8c_idle(c);")


def follow(unit,data):
    data=frequency(unit,data)
    if unit.name!="native.c":
        return data
    data=backend(data)
    main="int main(void)\n{"
    data=edit(data,main,(build.HERE/"resident_follow_aux.inc").read_text()+"\n"+main)
    halt="    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;"
    data=edit(data,halt,"    tbrg_wait_start();\n"+halt)
    data=edit(data,"report_ops(i);",r'''const struct fc_totals *m=fc_stat+i;
    debugf(TAG ",LIST,i=%u,lists=%u,posted=%u,joined=%u,hints=%u,closed=%u,pending=%u,quiet=%u\n",
        i,m->lists,m->posted,m->joined,m->hints,m->closed,m->pending,m->quiet);
#define FC_COUNT(key) ((unsigned long long)m->key)
    debugf(TAG ",SPAN,i=%u,setup=%llu,publish=%llu,wait=%llu,off=%llu,settle=%llu,close=%llu,pi_pending=%llu,pi_quiet=%llu\n",
        i,FC_COUNT(setup),FC_COUNT(publish),FC_COUNT(wait),FC_COUNT(off),FC_COUNT(settle),
        FC_COUNT(close),FC_COUNT(pi_pending),FC_COUNT(pi_quiet));
#undef FC_COUNT
    report_ops(i);''')
    return (data.replace("TBRF,","TBRG,").replace('"TBRF"','"TBRG"')
            .replace('"tbrf28"','"tbrga28"')
            .replace('"tinybrain_staged_resident_frequency"','"tinybrain_staged_resident_follow"'))


if __name__=="__main__":
    configure("all")
    check_lookup()
    build.MAC="/Volumes/NVM/T64-build/tinybrain-staged-resident-follow-aux-20261228"
    build.NAME="tinybrain_staged_resident_follow"
    {"build":lambda:build.build(mixed=True,adapt=follow)}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
