"""Add nested CPU windows to the measured, planned guest only."""
from pathlib import Path
import re

from resident_frequency_build import edit


def payload_wait(source):
    # Reuse the real error path, timeout, MMIO read and clock edges. Never
    # count the idle checks around PIO, MODE, restore or LIST observations.
    start = source.index('static inline void v8c_idle(')
    end = source.index('\n}', start) + 2
    idle = source[start:end]
    timed = edit(idle, 'void v8c_idle(struct v8_image_c *c)',
                 'uint32_t jcpu_idle(struct v8_image_c *c, bool *pending)')
    timed = edit(timed, 'if (!(c->last_pi&3u)) return;',
                 'if (!(c->last_pi&3u)) return t;\n        *pending=true;')
    source = source[:end] + '\n' + timed + source[end:]
    pattern = r'(?m)^( +)v8c_idle\(c\);\n\1((?:uint32_t )?idle=v8c_clock\(\);)'
    source, sites = re.subn(pattern, r'''\1bool waited=false;
\1uint32_t wait_start=jcpu_idle(c,&waited);
\1\2
\1jcpu_poll(idle-wait_start,waited);''', source)
    if sites != 4:
        raise ValueError(f"expected native, resident, ring and split PI joins, got {sites}")
    return source


def apply(unit, source):
    if unit.name == 'native.c':
        source = payload_wait(source)
        source = ('static void jcpu_poll(unsigned, unsigned), jcpu_report(unsigned);\n'
                  + source)
        source = edit(source, '            jvs_report(end);',
                      '            jvs_report(end);\n            jcpu_report(end);')
        return source + '\n' + Path(__file__).with_suffix('.inc').read_text()
    if unit.name == 'v8_staged_file.c':
        source = 'extern void jcpu_enter(void), jcpu_leave(unsigned);\n' + source
        call = '        jn_transport_grant(file->context,visit->lba,visit->sectors,file->scratch);'
        source = edit(source, call, '        jcpu_enter();\n' + call)
        call = '        visit->ticket=JG_NONE;'
        source = edit(source, call, '        jcpu_leave(f->valid);\n' + call)
        # Only the scheduled copy. The ordinary fallback already has probes.
        call = '        memcpy(visit->out+f->offset,(uint8_t *)file->scratch+'
        source = edit(source, call, '        tbmt_copy_begin();\n' + call)
        call = '        if (file->copied) file->copied(file->context,f->valid);'
        return edit(source, call, '        tbmt_copy_end();\n' + call)
    if unit.name == 'tinybrain.c':
        source = 'extern void jcpu_dot(void), jcpu_select(void), jcpu_end(void);\n' + source
        marker = 'static void route(struct token_state *s) {'
        source = edit(source, marker, marker + '\n    jcpu_dot();')
        marker = '    /* Softmax of the top four logits'
        source = edit(source, marker, '    jcpu_select();\n' + marker)
        marker = '    softmax(s->ffn.prob, SELECTED);'
        return edit(source, marker, marker + '\n    jcpu_end();')
    return source


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
