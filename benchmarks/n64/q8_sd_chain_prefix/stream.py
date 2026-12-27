"""Stream the resident guest from immutable Git objects. Never open its working tree."""
from functools import lru_cache
from pathlib import Path
import posixpath
import re
import subprocess
import sys

BASE = '77733134ae370ac9c5080ec65a9cddcf739a23f4'
HERE = Path(__file__).resolve().parent
GUEST = 'q8_sd_overlap/'


def overlay(name, text):
    def change(old, new, count=1):
        nonlocal text
        if text.count(old) != count:
            raise ValueError(f'{name}: expected {count} occurrences of {old!r}')
        text = text.replace(old, new)

    if name == 'q8_sd_overlap.c':
        change('tile0/resident1/resident2/tile3', 'cold0/pin1/pin2/cold3')
        change('q8_sd_chain_resident', 'q8_sd_chain_prefix')
        change('4896/7344/4896/7344,jobs=40"', '4896/7344/4896/7344,jobs=40/39/39/40"')
        change(r'preloads=4/4\n");', r'''preloads=4/4\n");
    debugf("SDOV,CHAIN_PREFIX_PLAN,cart=0x%08x,sectors=%u,first_jobs=10/9/9/10,"
           "first_sectors=2448/2192/2192/2448,head=8\n", PREFIX_CART, PREFIX_SECTORS);''')
        change('#ifndef __mips__\n#include <assert.h>\n\nint main(',
               (HERE / 'prefix.h').read_text() + '\n#ifndef __mips__\n#include <assert.h>\n' +
               (HERE / 'host.inc').read_text() + '\nint main(')
        change('assert(argc == 2);', 'assert(argc == 2);\n    test_prefix();')
        # Keep the ring writes, slot sequence, LAUNCH and HEAD receipts unchanged.
        change('bundle * active_extent->jobs', 'job_base(bundle)')
        change('extent_sector(active_extent, sent - base_job)', 'sd_sector(bundle, sent - base_job)')
        change('extent_sector(active_extent, j + 1 - base_job)', 'sd_sector(bundle, j + 1 - base_job)')

    if name == 'q8_sd_duo.inc':
        change('experts * per_expert', 'job_base(experts)', 2)
        change('next = *sent / per_expert;', 'next = next_expert(*sent);')
        change('''chain_extent_jobs(experts, true, expert, band, observed, ack, *sent,
                                 per_expert, extent_sector(active_extent, SLICE_PREFIX_JOBS))''',
               'release_jobs(expert, observed, ack, *sent)')
        change('const unsigned per_expert = active_extent->jobs;', '', 2)
        change('unsigned sent = per_expert;', 'unsigned sent = job_base(1);')
        change('0, per_expert, 0,', '0, sent, 0,', 2)
        change('b * per_expert + extent_job_fence(active_extent, end)', 'band_fence(b, end)', 2)
        change('cart_base + offset', 'pi_source(b, offset)', 4)
        change('const unsigned b_cart = CART_SCRATCH;', '')
        change('const unsigned cart_base = b ? b_cart : CART_SCRATCH;', '')

    if name == 'q8_sd_chain.inc':
        change('"tile0", "resident1", "resident2", "tile3"', '"cold0", "pin1", "pin2", "cold3"')
        change('active_extent = &extent_plans[plan];',
               'active_extent = &extent_plans[plan];\n        pinned = i == 1 || i == 2;')
        change('jobs, experts * jobs, jobs - 2,', 'jobs, job_base(experts), jobs - 2,')
        change(', true, i == 1 || i == 2', ', true, true', 2)
        # Reuse the accepted guarded cart loader, shortened to one page of A.
        start = text.index('#ifdef SDOV_CHAIN_HOT\nstatic bool chain_hot_check')
        end = text.index('\n#endif', start)
        loader = text[text.index('static bool chain_hot_check', start):end]
        loader = loader.replace('chain_hot_check', 'prefix_check').replace('CHAIN_HOT_CART', 'PREFIX_CART')
        loader = loader.replace('EXTENT_SECTORS', 'PREFIX_SECTORS')
        loader = loader.replace('HOT_CHECK', 'PREFIX_CHECK').replace('source=b', 'source=a')
        text = text[:start] + loader + text[end + len('\n#endif'):]
        change('return chain_prefill_slots(name, sector);',
               'return chain_prefill_slots(name, sector) && prefix_check(name, true);')
        change('const unsigned expect_releases =',
               'bool page_ok = disarmed && prefix_check(name, false);\n    const unsigned expect_releases =')
        change('errors += !preload_ok;', 'errors += !preload_ok + !page_ok;')
        # A crossing fragment resumes at scratch+PI_PAGE, even for band 2.
        change('const unsigned relative = rsp ? 0 : e->offset - cart - start;',
               '''const unsigned relative = rsp || !e->part ? 0 : burst_size(cart + start, band_size(band));
        if (!rsp)
            errors += e->offset != pi_source(bundle, start + relative) ||
                      e->n != burst_size(cart + start + relative, band_size(band) - relative);''')
    return text


@lru_cache(None)
def source(path):
    obj = f'{BASE}:benchmarks/n64/{path}'
    text = subprocess.check_output(['git', 'cat-file', 'blob', obj], cwd=HERE, text=True)
    if path.startswith(GUEST):
        text = overlay(path[len(GUEST):], text)
    if path.endswith(('.py', '.ld')):
        return text

    def include(match):
        child = posixpath.normpath(posixpath.join(posixpath.dirname(path), match[1]))
        line = text.count('\n', 0, match.end()) + 2
        return source(child) + f'\n#line {line} "{path}"'

    return f'#line 1 "{path}"\n' + re.sub(r'^#include "([^"]+)"', include, text, flags=re.M)


if __name__ == '__main__':
    sys.stdout.write(source(sys.argv[1]))
