"""Stage the existing convention shell with a controller-driven prompt editor.

The caller must link visitor_keyboard.c and a real demo_backend_api. This only
stages the UI: it does not bind the G3 decoder, tokenizer, template or sampler.
"""
from pathlib import Path
import argparse


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError('convention shell source drift: ' + old[:70])
    return s.replace(old, new)


def stage(s):
    s = once(s, '#include "demo.h"', '#include "demo.h"\n#include "visitor_keyboard.h"')
    s = once(s, 'static demo shell;', 'static demo shell;\nstatic visitor_keyboard keyboard;')
    start = '    case DEMO_MENU: {\n'
    end = '    case DEMO_LIVE:\n'
    if s.count(start) != 1 or s.count(end) != 1:
        raise ValueError('convention menu source drift')
    left, rest = s.split(start, 1)
    _, right = rest.split(end, 1)
    s = left + '''    case DEMO_MENU: {
        text(4,"Type a question:");
        paragraph(5,4,tail_lines(keyboard.prompt,120));
        for (unsigned r=0;r<5;r++) {
            char keys[31];
            for (unsigned c=0;c<10;c++) {
                keys[c*3]=(r==keyboard.row && c==keyboard.column)?'[':' ';
                keys[c*3+1]=visitor_keys[r][c];
                keys[c*3+2]=(r==keyboard.row && c==keyboard.column)?']':' ';
            }
            keys[30]=0; text(11+r*2,keys);
        }
        text(23,"D-pad move   A type   B erase");
        text(25,"START ask");
        break;
    }
''' + end + right
    s = once(s, '            snprintf(line,sizeof line,"Token %u/%u %u.%03u tok/s",shell.committed,shell.cap,rate/1000,rate%1000);',
             '            unsigned ms=shell.committed?(unsigned)(shell.live_ticks*1000/TICKS_PER_SECOND/shell.committed):0;\n'
             '            snprintf(line,sizeof line,"Wall %ums/tok %u.%03u t/s",ms,rate/1000,rate%1000);')
    s = once(s, '    if(shell.state!=DEMO_MENU) text(28,"Controller mode / keyboard off");',
             '    if(shell.state==DEMO_LIVE || shell.state==DEMO_RETURN) text(28,"B: cancel / return");')
    s = once(s, '    uint64_t shown_second=~(uint64_t)0;',
             '    uint64_t shown_second=~(uint64_t)0;\n    bool keyboard_changed=false;')
    s = once(s, '            (b.d_up?DEMO_UP:0)|(b.d_down?DEMO_DOWN:0);',
             '            (b.d_up?DEMO_UP:0)|(b.d_down?DEMO_DOWN:0)|\n'
             '            (b.d_left?VISITOR_LEFT:0)|(b.d_right?VISITOR_RIGHT:0)|(b.start?VISITOR_START:0);')
    s = once(s, '        demo_tick(&shell,elapsed*1000/TICKS_PER_SECOND,count,buttons);',
             '        if(shell.state==DEMO_MENU) {\n'
             '            if(buttons) shell.idle_ms=elapsed*1000/TICKS_PER_SECOND;\n'
             '            keyboard_changed=visitor_keyboard_step(&keyboard,&shell,buttons);\n'
             '            if(shell.state==DEMO_MENU) demo_tick(&shell,elapsed*1000/TICKS_PER_SECOND,count,0);\n'
             '        } else demo_tick(&shell,elapsed*1000/TICKS_PER_SECOND,count,buttons);')
    s = once(s, '           shown_committed!=shell.committed || shown_replay!=shell.replay ||',
             '           shown_committed!=shell.committed || shown_replay!=shell.replay || keyboard_changed ||')
    s = once(s, '            shown_committed=shell.committed; shown_replay=shell.replay; shown_second=second;',
             '            shown_committed=shell.committed; shown_replay=shell.replay; shown_second=second; keyboard_changed=false;')
    return s


def stage_demo(s):
    # The ordinary shell only understands EOS; keep context exhaustion distinct.
    s=once(s, '        else if(rc==2) finish(d,"EOS");',
           '        else if(rc==2) finish(d,"EOS");\n'
           '        else if(rc==3) finish(d,"Context limit");')
    return once(s, 'enter(d,DEMO_REPLAY); }',
                'enter(d,d->assets->replay_count?DEMO_REPLAY:DEMO_MENU); }')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--demo-state', action='store_true', help='stage demo.c instead of screen main.c')
    a = p.parse_args()
    a.output.write_text((stage_demo if a.demo_state else stage)(a.source.read_text()))


if __name__ == '__main__':
    main()
