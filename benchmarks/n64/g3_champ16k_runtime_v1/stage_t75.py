"""Opt-in T75 sampling in the real sustained guest and full-bank host replay."""
from pathlib import Path


def once(s, old, new):
    if s.count(old)!=1:
        raise ValueError('T75 staging source drift: '+old[:90])
    return s.replace(old,new,1)


def guest(s):
    s=once(s, 'static case_result run_case(', '#include "t75_sampler.c"\nstatic t64_t75 g3_t75;\nstatic case_result run_case(')
    s=once(s, '    static uint8_t history[512];',
           '    static uint8_t history[512];\n    uint64_t sampler_total=0; uint32_t sampler_min=UINT32_MAX, sampler_max=0;')
    s=once(s, '    memcpy(history,prompt_ids,256); sd_ids=history;', '''    memcpy(history,prompt_ids,256); sd_ids=history;
    if (!t64_t75_init(&g3_t75,E_VOCAB)) goto fail;
    for (unsigned i=0;i<prompt_len;i++) {
        unsigned id=((unsigned)history[2*i]<<8)|history[2*i+1];
        if (!t64_t75_observe(&g3_t75,id)) goto fail;
    }
''')
    s=once(s, '        uint32_t elapsed=TICKS_READ()-t0;', '''        if (pos>=127 && next>=0) {
            unsigned selected; uint32_t start=TICKS_READ();
            bool selected_ok=t64_t75_select(&g3_t75,state.q6,E_VOCAB,&selected);
            if (selected_ok) selected_ok=t64_t75_observe(&g3_t75,selected);
            uint32_t ticks=TICKS_READ()-start;
            sampler_total+=ticks;
            if (ticks<sampler_min) sampler_min=ticks;
            if (ticks>sampler_max) sampler_max=ticks;
            if (!selected_ok) { X5_STEP_FAIL("t75_sampler", "pos=%u",pos); goto fail; }
            next=(int)selected;
        }
        uint32_t elapsed=TICKS_READ()-t0;''')
    s=once(s, '    w7_log("T64BENCH,G3_SUSTAINED_DONE,', '''    w7_log("T64BENCH,G3_T75_SUMMARY,count=128,total_ticks=%llu,min_ticks=%u,max_ticks=%u,ticks_per_sec=%u\\n",
           (unsigned long long)sampler_total,sampler_min,sampler_max,(unsigned)TICKS_PER_SECOND);
    w7_log("T64BENCH,G3_SUSTAINED_DONE,''')
    return s


def host(path: Path):
    s=path.read_text()
    s=once(s,'#include "e2e_core.h"','#include "e2e_core.h"\n#include "t75_sampler.c"\nstatic t64_t75 g3_t75;')
    s=once(s,'    memcpy(sustained_ids, prompts + 20, 256);', '''    memcpy(sustained_ids, prompts + 20, 256);
    if (!t64_t75_init(&g3_t75,E_VOCAB)) return 12;
    for (unsigned i=0;i<128;i++) {
        unsigned id=((unsigned)sustained_ids[2*i]<<8)|sustained_ids[2*i+1];
        if (!t64_t75_observe(&g3_t75,id)) return 12;
    }''')
    s=once(s, '        if (pos>=127) {\n            unsigned out=pos-127;', '''        if (pos>=127) {
            unsigned chosen;
            if (!t64_t75_select(&g3_t75,s.q6,E_VOCAB,&chosen) ||
                !t64_t75_observe(&g3_t75,chosen)) return 13;
            token=(int)chosen;
            unsigned out=pos-127;''')
    path.write_text(s)
