"""Feed one .235 compiler or tool input to stdout directly from Git objects."""
from functools import lru_cache
from pathlib import Path
import posixpath
import re
import subprocess
import sys

BASE = 'b0bfe570b6ec468a30a1aa97aa1a33159269a9ef'
HERE = Path(__file__).resolve().parent
GUEST = 'rsp_weight_format_bench/'


def overlay(name, text):
    def change(old, new, count=1):
        nonlocal text
        if text.count(old) != count:
            raise ValueError(f'{name}: expected {count} occurrences of {old!r}')
        text = text.replace(old, new)

    if name == 'q8_block_test.c':
        change('"q8_pi_sd_mixed"', '"q8_pi_sd_banks"')

    if name == 'q8_pi_sd_mixed.inc':
        # Replace only the old plan, encoder and host fixture. Preserve
        # register definitions and the stock I/O and recovery functions.
        start = text.index('static const unsigned mixed_offsets')
        end = text.index('#include <fatfs/ff.h>')
        text = text[:start] + (HERE / 'banks.inc').read_text() + '\n#ifdef __mips__\n' + text[end:]
        change(', MIX_JOBS = 33', '')
        change(', MIX_TRACE_LIMIT = 2560', '')
        change('mix_poll visits[MIX_JOBS + 1];', 'unsigned jobs;\n    mix_poll visits[MIX_MAX_JOBS + 1];')
        change('mixed_ring[4 * MIX_JOBS]', 'mixed_ring[4 * MIX_MAX_JOBS]')
        change('mixed_readback(unsigned window', 'mixed_readback(const bank_arm *arm, unsigned window')
        change('mixed_cart[window]', 'bank_cart(arm, window)')
        change('mixed_prefill(const char *name)\n{', r'''mixed_prefill(const bank_arm *arm)
{
    const char *name = arm->name;
    REPORT("MIX,BANK,case=%s,bank=%u,parts=%u,jobs=%u,cart=0x%08lx\n",
           name, arm->bank, arm->parts, bank_jobs(arm), (unsigned long)bank_cart(arm, 0));''')
        change('mixed_readback(i, true', 'mixed_readback(arm, i, true')
        change('mixed_begin(mix_case *m, bool concurrent)', 'mixed_begin(mix_case *m, const bank_arm *arm)')
        change('mixed_descriptors(mixed_ring, mixed_lba);', '''m->jobs = bank_jobs(arm);
    const unsigned bytes = 4 * m->jobs * sizeof(*mixed_ring);
    mixed_descriptors(arm, mixed_ring, mixed_lba);''')
        change('sizeof(mixed_ring)', 'bytes', 2)
        change('MIX_JOBS', 'm->jobs', 5)
        change('(concurrent || mixed_wait(m)) && ', '')
        change('(reg & 0x6000) || next <= 0x800 || next > 0x1c00', '!bank_trace_ok(reg)')

    if name == 'q8_pi_pipe_bench.inc':
        change('MIX,PLAN,arms=serial0/overlap1/overlap2/serial3,jobs=33',
               'MIX,BANK_PLAN,arms=s3_0/d3_1/d4_2/s4_3/s4_4/d4_5/d3_6/s3_7,jobs=39/51')
        change('mixed_cart[i]', 'bank_cart(&bank_cases[0], i)')
        change('windows=3,jobs=33', 'windows=3,jobs=39/51')
        change('order=retimed/retimed/retimed/retimed,', 'order=' + '/'.join(['retimed'] * 8) + ',')
        change('PIPE_TILE_RETIMED, ' * 3 + 'PIPE_TILE_RETIMED,', 'PIPE_TILE_RETIMED, ' * 7 + 'PIPE_TILE_RETIMED,')
        change('unsigned mixed_cases = 0;', '''_Static_assert(sizeof(order) / sizeof(order[0]) == sizeof(bank_cases) / sizeof(bank_cases[0]),
                   "one concurrent dense pass per plan");
    unsigned mixed_cases = 0;''')
        change('''const bool concurrent = pass == 1 || pass == 2;
        static const char *const case_names[] = {"serial0","overlap1","overlap2","serial3"};
        const char *case_name = case_names[pass];''',
               '''const bank_arm *arm = &bank_cases[pass];
        const char *case_name = arm->name;''')
        change('mixed_prefill(case_name)', 'mixed_prefill(arm)')
        change('mixed_begin(&mixed, concurrent)', 'mixed_begin(&mixed, arm)')
        change('mixed_readback(i, false', 'mixed_readback(arm, i, false')
    return text


@lru_cache(None)
def source(path):
    obj = f'{BASE}:benchmarks/n64/{path}'
    text = subprocess.check_output(['git', 'cat-file', 'blob', obj], cwd=HERE, text=True)
    if path.endswith(('.ld', '.py')):
        return text
    if path.startswith(GUEST):
        text = overlay(path[len(GUEST):], text)

    def include(match):
        if match[1] == 'q8_band_generated.h':  # inactive in Q8_PI_PIPE
            return match[0]
        child = posixpath.normpath(posixpath.join(posixpath.dirname(path), match[1]))
        line = text.count('\n', 0, match.end()) + 2
        return source(child) + f'\n#line {line} "{path}"'

    return f'#line 1 "{path}"\n' + re.sub(r'^#include "([^"]+)"', include, text, flags=re.M)


if __name__ == '__main__':
    target = sys.argv[1]
    if target == 'period':
        # Import the accepted synthetic generator without materializing a module.
        print('import sys, types')
        print("band = sys.modules['export_q8_band'] = types.ModuleType('export_q8_band')")
        print(f"exec({source(GUEST + 'export_q8_band.py')!r}, vars(band))")
        target = GUEST + 'export_q8_pi_pipe.py'
    sys.stdout.write(source(target))
