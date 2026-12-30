"""Replay the production build's source passes and spy on the generated SP loader."""
from dataclasses import replace
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import unittest
import os

NATIVE = Path(__file__).resolve().parent
CORE = NATIVE.parent / 'tinybrain'
KERNEL = NATIVE.parent / 'tinybrain_packed_kernels' / 'packed_kernels.c'


import joint_guest_build as guest
import joint_imem_v8 as imem
import linked_pages_v8 as pages

import planner_build
import projection_build


class Lowered(Exception):
    pass


def kernel_source(*scout):
    bundle = NATIVE / 'development/v6/bundle.json'
    _, flags = planner_build.options(bundle)
    result = {}

    def capture(*, adapt, **kwargs):
        result['kernel'] = adapt(KERNEL, guest.build.source(KERNEL))
        raise Lowered

    def artifact_receipt(*args, **kwargs):
        if args == ("zhash", projection_build.BIN):
            return projection_build.DIGEST
        raise AssertionError("remote operation disabled")

    args = ['joint_guest_build.py', *flags, '--observe', '--output',
            str(Path(guest.head.down.ahead.BASE) / 'offline-imem-proof'), *scout]
    with patch.object(sys, 'argv', args), patch.object(guest.build, 'build', capture), \
            patch.object(guest.build, 'remote', side_effect=artifact_receipt):
        try:
            guest.main()
        except Lowered:
            return result['kernel']
    raise AssertionError('guest never reached real build entry')


def check_dma(source, q4s_bytes=832):
    start = source.index('extern const uint8_t tb_pk_q4_start[], tb_pk_q4_end[];', source.index('static bool transfer('))
    end = source.index('static bool upload_code(', start)
    helper = source[start:end]
    assert '1720u,q6_constants' in helper
    assert source.count('!jip_load_code(') == 3
    assert not re.search(r'transfer\([^;]+tb_pk_\w+_start', source)
    assert source.count('jip_event(5,1,') == 1
    sizes = {'q4': 512, 'q6': 672, 'strip': 1720, 'q8': 352, 'head': 536, 'q4s': q4s_bytes}
    declarations = []
    for page, size in sizes.items():
        declarations.append(f'_Alignas(8) static uint8_t {page}_blob[{size}];')
        span = {'q8': 'Q8_LINK_BYTES', 'q4s': 'Q4S_LINK_BYTES'}.get(page, size)
        orig = f'extern const uint8_t tb_pk_{page}_start[], tb_pk_{page}_end[];'
        model = f'#define tb_pk_{page}_start {page}_blob\n#define tb_pk_{page}_end ({page}_blob + {span})'
        assert orig in helper
        helper = helper.replace(orig, model)
    c_source = '''
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
static const uint8_t q4_constants[16], q6_constants[32];
static struct { unsigned addr, bytes; const void *src; } seen[2];
static unsigned calls;
static bool fail;
static bool transfer(unsigned addr, const void *src, unsigned bytes, bool receive)
{
    assert(!receive && calls < 2);
    seen[calls].addr = addr;
    seen[calls].bytes = bytes;
    seen[calls++].src = src;
    return !fail;
}
''' + '\n'.join(declarations) + '\n' + helper + '''
static void check(unsigned id, unsigned addr, const void *src, unsigned bytes,
                  const void *constants, unsigned constant_bytes)
{
    calls = 0;
    assert(jip_load_code(id));
    assert(calls == (constants ? 2u : 1u));
    assert(seen[0].addr == addr && seen[0].src == src && seen[0].bytes == bytes);
    if (constants)
        assert(seen[1].addr == 0xfa0 && seen[1].src == constants && seen[1].bytes == constant_bytes);
}
int main(void)
{
    check(1, 0x1000, q4_blob, 512, q4_constants, 16);
    check(2, 0x1000, q6_blob, 672, q6_constants, 32);
    check(3, 0x1000, strip_blob, 1720, q6_constants, 32);
#if Q8_LINK_BYTES == 352
    check(4, 0x1000, q8_blob, 352, NULL, 0);
#endif
    check(5, 0x1800, head_blob, 536, NULL, 0);
#if Q4S_LINK_BYTES == Q4S_EXPECTED
    check(8, 0x1000, q4s_blob, Q4S_EXPECTED, q4_constants, 16);
#else
    calls = 0;
    assert(!jip_load_code(8) && !calls);
#endif
    calls = 0;
#if Q8_LINK_BYTES != 352
    assert(!jip_load_code(4) && !calls); /* Stale linked end must issue zero writes. */
#endif
    assert(!jip_load_code(0) && !jip_load_code(6) && !jip_load_code(99) && !calls);
    fail = true;
    assert(!jip_load_code(3) && calls == 1); /* Never issue the constants after a fault. */
}
'''
    with TemporaryDirectory(dir=os.environ.get("T64_TEST_DIR", NATIVE), prefix='imem-test-') as scratch:
        binary = Path(scratch) / 'test'
        for q8_bytes in (352, 344):
            subprocess.run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror',
                            f'-DQ4S_EXPECTED={q4s_bytes}',
                            f'-DQ4S_LINK_BYTES={q4s_bytes if q8_bytes == 352 else 832}',
                            f'-DQ8_LINK_BYTES={q8_bytes}', '-x', 'c', '-', '-o', str(binary)],
                           input=c_source, text=True, check=True)
            subprocess.run([binary], check=True)


class IMEMTest(unittest.TestCase):
    def test_lowered_loader(self):
        source = kernel_source()
        self.assertNotIn('q4w_reduce', source)
        check_dma(source)

    def test_word_return_loader_and_fold(self):
        load = imem.load

        def words(path, description):
            return replace(load(path, description), q4s_backing='qw',
                           q4s_zhash=pages.Q4S_ARTIFACTS['qw'][1], link=None)

        with patch.object(imem, 'load', words):
            source = kernel_source()
        self.assertEqual(source.count('q4w_reduce(input,slab,source+JPD_Q4S_WEIGHT_BYTES,'), 1)
        self.assertIn('q4w_audit(words);', source)
        check_dma(source, 1376)

    def test_padded_slot_does_not_extend_transfer(self):
        source = kernel_source('--mixed-link-scout', '--scout-head-strip', 'stock-padded')
        self.assertIn('928u,q6_constants', source)
        self.assertNotIn('1720u,q6_constants', source)


if __name__ == '__main__':
    unittest.main()
