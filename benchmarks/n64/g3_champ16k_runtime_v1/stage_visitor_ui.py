"""Stage the existing convention shell for the initialized G3 guest."""
from stage_visitor_shell import stage, once

def stage_ui(source):
    s=stage(source)
    s=once(s, 'int main(void) {\n    t64_crash_recovery_install();\n    sc64aux_init(NULL); joypad_init();',
              'void visitor_ui_run(void) {\n    joypad_init();')
    s=once(s, '    for(;;) {\n        uint32_t count=TICKS_READ();',
              '    debugf("VISITOR,READY,synthetic=1\\n");\n    for(;;) {\n        uint32_t count=TICKS_READ();')
    s=once(s, '    bool keyboard_changed=false;',
              '    bool keyboard_changed=false;\n'
              '    uint64_t live_start=0; unsigned logged=0;\n'
              '    uint32_t aux_seen=sc64aux_irq_count();\n'
              '    uint64_t ready_next=2*(uint64_t)TICKS_PER_SECOND;')
    s=once(s, '        if(shell.state==DEMO_MENU) {',
              '        demo_state before=shell.state;\n'
              '        if(shell.state==DEMO_MENU) {')
    s=once(s, '        uint64_t second=shell.now_ms/1000;', '''        if(before!=DEMO_LIVE && shell.state==DEMO_LIVE) {
            live_start=elapsed; logged=0;
            debugf("VISITOR,PROMPT,%s\\n",shell.question);
        }
        if(shell.committed>logged) {
            logged=shell.committed;
            debugf("VISITOR,TOKEN,index=%u,id=%u,answer=%s\\n",logged-1,shell.last_id,shell.answer);
        }
        uint64_t second=shell.now_ms/1000;''')
    s=once(s, '        /* Clock/heartbeat observation independent of redraws. */', '''        if(before==DEMO_LIVE && shell.state==DEMO_RETURN) {
            uint64_t end=elapsed+(uint32_t)(TICKS_READ()-count);
            debugf("VISITOR,DONE,reason=%s,tokens=%u,wall_ticks=%llu,ticks_per_sec=%u,rdram_highwater=%u\\n",
                   shell.result,shell.committed,(unsigned long long)(end-live_start),
                   (unsigned)TICKS_PER_SECOND,(unsigned)demo_probe[6]);
        }
        /* Clock/heartbeat observation independent of redraws. */''')
    s=once(s, '        demo_state before=shell.state;',
              '        uint32_t aux_count=sc64aux_irq_count(), aux_msg=sc64aux_last_message();\n'
              '        bool usb_key=aux_count!=aux_seen && (aux_msg & 0xffff0000u)==0x54370000u;\n'
              '        if (aux_count!=aux_seen) aux_seen=aux_count;\n'
              '        if (usb_key && shell.state!=DEMO_LIVE && shell.state!=DEMO_MENU) buttons|=DEMO_ANY;\n'
              '        demo_state before=shell.state;')
    s=once(s, '        if(before!=DEMO_LIVE && shell.state==DEMO_LIVE) {',
              '        if (usb_key && shell.state==DEMO_MENU) {\n'
              '            unsigned key=aux_msg & 255u, seq=(aux_msg>>8)&255u; bool accepted=false;\n'
              '            if (key>=32 && key<127 && keyboard.length<DEMO_INPUT_MAX) {\n'
              '                keyboard.prompt[keyboard.length++]=(char)key; keyboard.prompt[keyboard.length]=0;\n'
              '                keyboard_changed=true; accepted=true;\n'
              '            } else if (key==13 && keyboard.length && demo_submit(&shell,(const uint8_t*)keyboard.prompt,keyboard.length)) {\n'
              '                memset(&keyboard,0,sizeof keyboard); keyboard_changed=true; accepted=true;\n'
              '            }\n'
              '            debugf("VISITOR,USBKEY,seq=%u,key=%u,accepted=%u\\n",seq,key,(unsigned)accepted);\n'
              '        }\n'
              '        if(before!=DEMO_LIVE && shell.state==DEMO_LIVE) {')
    s=once(s, '        /* Clock/heartbeat observation independent of redraws. */',
              '        if(shell.state!=DEMO_LIVE && elapsed>=ready_next) {\n'
              '            debugf("VISITOR,READY,synthetic=1\\n"); ready_next=elapsed+2*(uint64_t)TICKS_PER_SECOND;\n'
              '        }\n'
              '        /* Clock/heartbeat observation independent of redraws. */')
    return s
