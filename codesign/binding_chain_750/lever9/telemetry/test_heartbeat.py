import subprocess
import tempfile
import unittest
from pathlib import Path
import stage_runtime


class HeartbeatC(unittest.TestCase):
    def test_compiled_writer_both_modes_and_overflow(self):
        prefix = r'''#include <stdint.h>
#include <stdio.h>
#define T64_X5V6_REPS 2
#define N_CASES 1
static struct { unsigned pending, in_flight, stopped; } chain = {0, 0, 1};
static uint32_t tick = 0xfffffff0u;
#define TICKS_READ() (tick += 7u)
#define debugf printf
'''
        main = r'''
int main(void) {
    l9_hb_sample(0); l9_hb_sample(0); l9_hb_sample(0);
    for (int c=0;c<2;c++) {
        l9_hb_sample(0);
        for (int pos=0;pos<255;pos++) l9_hb_sample(1);
        l9_hb_case_end(1);
    }
    l9_hb_sample(0); l9_hb_dump();
    l9_hb.count = UINT32_MAX; l9_hb_sample(0);
    if (!(l9_hb.bad & 1u)) return 2;
    l9_hb.count = 1; l9_hb.sum = UINT64_MAX; l9_hb_sample(0);
    if (!(l9_hb.bad & 2u)) return 3;
    l9_hb.tokens = UINT32_MAX; l9_hb_sample(1);
    if (!(l9_hb.bad & 4u)) return 4;
    l9_hb.cases = UINT32_MAX; l9_hb_case_end(0);
    if ((l9_hb.bad & 24u) != 24u) return 5;
    return 0;
}
'''
        with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as d:
            root = Path(d)
            for mode in ('null', 'stamp'):
                body = stage_runtime.HEARTBEAT.replace('L9_HB_MODE', '0u' if mode == 'null' else '1u').replace('L9_BUILD_ID', 'a'*64).replace('L9_ARM', 'A').replace('L9_MODE_NAME', mode)
                (root/'hb.c').write_text(prefix + body + main)
                subprocess.run(['cc', '-std=c99', '-Wall', '-Wextra', '-Werror', str(root/'hb.c'), '-o', str(root/'hb')], check=True)
                output = subprocess.check_output([str(root/'hb')], text=True)
                fields = dict(item.split('=', 1) for item in output.strip().split(',')[1:])
                self.assertEqual((fields['count'], fields['tokens'], fields['cases'], fields['bad']), ('518','510','2','0'))
                self.assertEqual(fields['sum_lo'], '00000000' if mode == 'null' else format(517 * 7, '08x'))
                if mode == 'null': self.assertEqual((fields['first'], fields['last']), ('00000000', '00000000'))


if __name__ == '__main__': unittest.main()

class HeartbeatLog(unittest.TestCase):
    def test_fail_closed_identity_scope_and_framing(self):
        import heartbeat_log
        ident = 'a' * 64
        line = 'L9HB,version=1,id=%s,arm=A,mode=stamp,first=fffffff0,last=00000010,sum_hi=00000000,sum_lo=00000020,count=261,tokens=255,cases=1,bad=0' % ident
        terminal = '\nT64BENCH,X5V6_DONE,1\n'
        args = dict(terminal_text=terminal, expected_id=ident, arm='A', mode='stamp', repetitions=1, cases_per_repetition=1)
        result = heartbeat_log.decode(line+terminal, **args)
        self.assertEqual(result['minimum_ticks'], 32)
        self.assertFalse(result['chronology_verified'])
        for text in ('', line+terminal+line, line.replace('bad=0','bad=1')+terminal,
                     line.replace('sum_lo=00000020','sum_lo=00000021')+terminal,
                     line.replace('tokens=255','tokens=128')+terminal):
            with self.assertRaises(ValueError): heartbeat_log.decode(text, **args)
        for field, value in [('terminal_text', ''), ('expected_id', 'b'*64), ('expected_id', None), ('arm', 'B'), ('repetitions', 2)]:
            with self.assertRaises(ValueError): heartbeat_log.decode(line+terminal, **dict(args, **{field:value}))
