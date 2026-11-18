"""Build (never boot) a VR4300/DragonFS fixture for the actual LFM3 cart adapter."""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

from tokenizers import Tokenizer

from benchmarks.n64.g3_champ16k_runtime_v1.visitor_lfm3_cart_layout import build_lfm3

HERE = Path(__file__).resolve().parent
ASSET = b'visitor_tok.bin'
CART_END = 0x3FE0000
USB_WINDOW = (0x3800000, 0x3900000)
OBJECTS = ('fixture', 'visitor_cart_pi', 'visitor_cart_encode', 'visitor_cart_reader')
PUBLIC_INPUT = " I'LL split 123456 and \r\n" + "probe markers <|t64_eos|>."
UTF8_INPUTS = ("¿Qué tal? Café café", "你好世界。東京\u3000서울", "مرحبا ١٢٣٤",
               "Ⅸ²१１4", "\r\n\u2003\u00a0é\u2028🙂", "👩‍🚀🏳️‍🌈", "'ſtart")
MAKE = '''BUILD_DIR := obj
SOURCE_DIR := .
N64_MKDFS_ROOT := fs
all: fixture.z64
include $(N64_INST)/include/n64.mk
fixture.z64: N64_ROM_TITLE = "T64 LFM3 LINK ONLY"
fixture.z64: obj/fixture.elf obj/fixture.dfs
obj/fixture.elf: $(addprefix obj/,FIXTURE_OBJECTS)
obj/fixture.dfs: fs/visitor_tok.bin
CFLAGS += -DVISITOR_LFM3=1 -DVISITOR_CART_TOKENIZER=1 -fstack-usage
'''
MAIN = '''#include <libdragon.h>
#include <string.h>
#include "visitor_tokenizer.h"
#include "expected.h"

int main(void) {
    debug_init_isviewer();
#ifdef VISITOR_CART_TRACE
    debug_init_usblog();
#endif
    unsigned ids[512];
    unsigned passed=0, cases=sizeof probes/sizeof probes[0];
    if (dfs_init(DFS_DEFAULT_LOCATION)>=0 && visitor_tokenizer_init())
        for (unsigned i=0;i<cases;i++) {
            const struct fixture_probe *p=&probes[i];
#ifdef VISITOR_CART_TRACE
            /* Reset hash page before each measured encode, as in host replay. */
            if (!visitor_tokenizer_init()) break;
            debugf("LFM3_CART_PROBE,index=%u\\n",i);
#endif
            unsigned count=visitor_encode_ascii(inputs+p->off,p->len,ids,512);
            if (count==p->count &&
                !memcmp(ids,expected+p->idx,count*sizeof ids[0])) passed++;
        }
    int ok=passed==cases;
    debugf("LFM3_CART_LINK_FIXTURE: %s %u/%u\\n",ok ? "PASS" : "FAIL",passed,cases);
    for (;;) {}
}
'''


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unpack(data, off, n=1):
    if off < 0 or off+n*4 > len(data):
        raise ValueError('out-of-bounds DFS metadata')
    return struct.unpack_from('>' + 'I'*n, data, off)


def fixture_extent(rom, dfs, asset):
    """Cross-check directory entry, fast lookup, and exact bytes in packed ROM."""
    i = rom.find(dfs)
    if (not rom.startswith(bytes.fromhex('80371240')) or i < 0 or i % 16
            or rom.find(dfs, i+1) >= 0 or i+len(dfs)>CART_END):
        raise ValueError('DFS image missing, ambiguous, unaligned or outside cart')
    # n64tool TOC0 is in the boot header. Its named DFS offset must point to
    # the exact bytes above; finding a payload copy is not sufficient.
    toc = rom.find(b'TOC0', 0, 0x4000)
    if toc < 0 or rom.find(b'TOC0', toc+1, 0x4000) >= 0:
        raise ValueError('missing or ambiguous boot TOC')
    total, stride, count = unpack(rom, toc+4, 3)
    if (stride != 64 or count != 3 or total < 16+stride*count
            or toc+total > i):
        raise ValueError('unexpected fixture TOC dimensions')
    entries = {}
    for idx in range(count):
        row = toc+16+idx*stride
        (ofs,) = unpack(rom, row)
        name = rom[row+4:row+stride].split(b'\0', 1)[0]
        if name in entries:
            raise ValueError('duplicate TOC name')
        entries[name] = ofs
    if (set(entries) != {b'fixture.elf.stripped', b'fixture.elf.sym', b'fixture.dfs'}
            or not toc+total <= entries[b'fixture.elf.stripped'] < entries[b'fixture.elf.sym'] < i
            or entries[b'fixture.dfs'] != i):
        raise ValueError('boot TOC does not identify the exact fixture DFS')
    root_size, root_flags = unpack(dfs, 0, 2)
    if root_flags != 0xffffffff or not dfs[8:].startswith(b'DragonFS 2.0\0'):
        raise ValueError('invalid DragonFS root')
    (lookup,) = unpack(dfs, 252)
    next_entry, flags = unpack(dfs, 256, 2)
    (start,) = unpack(dfs, 508)
    length = len(asset)
    end = start + length
    if (next_entry or flags != length or not dfs[264:].startswith(ASSET+b'\0')
            or start < 512 or start % 256 or lookup < end or lookup % 256
            or dfs[start:end] != asset):
        raise ValueError('invalid single-file directory or payload')
    count, paths, key, name_desc, lookup_off, lookup_len = unpack(dfs, lookup, 6)
    expected_key = 0
    for byte in ASSET:
        expected_key = (expected_key*31+byte) & 0xffffffff
    name_len, name_off = name_desc >> 20, name_desc & 0xfffff
    name_start = paths+name_off
    if (count != 1 or root_size != 24 or paths % 256 or paths < lookup+24
            or name_len != len(ASSET)+1 or key != expected_key
            or dfs[name_start:name_start+name_len] != ASSET+b'\0'
            or (lookup_off, lookup_len) != (start, length)):
        raise ValueError('fast lookup disagrees with directory')
    rom_start, rom_end = i+start, i+end
    if rom_start < USB_WINDOW[1] and rom_end > USB_WINDOW[0]:
        raise ValueError('asset crosses reserved cart window')
    if rom[rom_start:rom_end] != asset:
        raise ValueError('packed ROM payload mismatch')
    return {'toc_rom_offset': toc, 'dfs_rom_offset': i, 'asset_rom_offset': rom_start,
            'asset_rom_end_exclusive': rom_end, 'asset_bytes': length}


def compile_fixture(out, prefix, raw, expected_sha, utf8=False, hash_page_bytes=512, dfs_rom_offset=None, trace=False):
    if hash_page_bytes not in (128, 256, 512):
        raise ValueError("unsupported hash page")
    if dfs_rom_offset is not None and (dfs_rom_offset < 0x4000 or dfs_rom_offset % 16):
        raise ValueError("invalid fixed DFS offset")
    if digest(raw) != expected_sha:
        raise ValueError('input tokenizer SHA-256 mismatch')
    asset, _, exceptions = build_lfm3(raw)
    tokenizer = Tokenizer.from_str(raw.decode())
    inputs = bytearray()
    expected, probes = [], []
    public = (PUBLIC_INPUT.encode(), *(s.encode() for s in UTF8_INPUTS if utf8))
    witnesses = sorted(k for k in exceptions if utf8 or k.isascii())
    for text in (*public, *witnesses):
        ids = tokenizer.encode(text.decode(), add_special_tokens=False).ids
        if text not in public and ids != [exceptions[text]]:
            continue  # not a standalone witness
        probes.append((len(inputs), len(text), len(expected), len(ids)))
        inputs.extend(text)
        expected.extend(ids)
    out.mkdir()
    (out/'fs').mkdir()
    (out/'fs'/'visitor_tok.bin').write_bytes(asset)
    makefile = MAKE.replace('FIXTURE_OBJECTS', ' '.join(x+'.o' for x in OBJECTS))
    makefile += f"CFLAGS += -DVISITOR_CART_HASH_PAGE_BYTES={hash_page_bytes}\n"
    if trace:
        makefile += "CFLAGS += -DVISITOR_CART_TRACE=1\n"
    if utf8:
        makefile += 'CFLAGS += -DVISITOR_LFM3_UTF8=1\n'
        shutil.copyfile(HERE/'visitor_lfm3_classes.inc', out/'visitor_lfm3_classes.inc')
    (out/'Makefile').write_text(makefile)
    (out/'fixture.c').write_text(MAIN)
    (out/'expected.h').write_text(
        'static const unsigned char inputs[]={' + ','.join(map(str, inputs)) + '};\n'
        'static const unsigned expected[]={' + ','.join(map(str, expected)) + '};\n'
        'static const struct fixture_probe { unsigned off,len,idx,count; } probes[]={' +
        ','.join('{' + ','.join(map(str, probe)) + '}' for probe in probes) + '};\n')
    for stem in OBJECTS[1:]:
        for suffix in ('.c', '.h'):
            if (HERE/(stem+suffix)).exists():
                shutil.copyfile(HERE/(stem+suffix), out/(stem+suffix))
    shutil.copyfile(HERE/'visitor_tokenizer.h', out/'visitor_tokenizer.h')
    env = dict(os.environ, N64_INST=str(prefix), N64_GCCPREFIX=str(prefix))
    with (out/'build.log').open('wb') as log:
        subprocess.run(['gmake', 'all'], cwd=out, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    obj = out/'obj'
    elf = obj/'fixture.elf'
    if dfs_rom_offset is not None:
        # Reuse the same first two named payloads prepared by libdragon's
        # make rule. n64tool's offset starts after the 0x1000-byte IPL3
        # header, while our receipt measures from ROM byte zero.
        with (out/'build.log').open('ab') as log:
            subprocess.run([str(prefix/'bin/n64tool'), '--title', 'T64 LFM3 LINK ONLY',
                            '--toc', '--output', 'fixture-fixed.z64', '--align', '256',
                            'obj/fixture.elf.stripped', '--align', '8', 'obj/fixture.elf.sym',
                            '--offset', f'{dfs_rom_offset - 0x1000}B', 'obj/fixture.dfs'],
                           cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
        (out/'fixture-fixed.z64').replace(out/'fixture.z64')
    rom = (out/'fixture.z64').read_bytes()
    details = fixture_extent(rom, (obj/'fixture.dfs').read_bytes(), asset)
    if dfs_rom_offset is not None and details['dfs_rom_offset'] != dfs_rom_offset:
        raise ValueError('n64tool did not place DFS at the requested offset')
    bin_dir = prefix/'bin'

    def inspect(tool, *args):
        return subprocess.check_output([str(bin_dir/('mips64-elf-'+tool)), *map(str, args)], text=True)

    header = inspect('readelf', '-h', elf)
    if not all(x in header for x in ('ELF32', 'big endian', 'MIPS')):
        raise ValueError('expected a big-endian ELF32 MIPS link')
    symbols = {}
    for line in inspect('nm', '-S', '--defined-only', elf).splitlines():
        parts = line.split()
        if len(parts) == 4:
            _, n, kind, name = parts
            symbols[name] = (int(n, 16), kind)
    required = ('visitor_cart_encode_lfm3', 'visitor_cart_lfm3_index',
                'visitor_cart_lfm3_whole', 'visitor_encode_ascii', 'visitor_tokenizer_init')
    if any(symbols.get(name, (0, ''))[0] == 0 for name in required):
        raise ValueError('missing linked LFM3 adapter symbols')
    static = {name: symbols[name][0] for name in ('bounce', 'cart', 'piece', 'asset_base', 'asset_size')
              if name in symbols and symbols[name][1] in ('b', 'B')}
    if static.get('cart') != 52 + hash_page_bytes or static.get('bounce') != 512:
        raise ValueError('unexpected reader ABI or bounce allocation')
    if trace and (b"VISITOR,TOK_ENCODE" not in elf.read_bytes() or b"LFM3_CART_PROBE" not in elf.read_bytes()):
        raise ValueError('missing linked request/wall trace')
    if utf8 and symbols.get('lfm3_classes', (0, ''))[1] not in ('r', 'R'):
        raise ValueError('missing linked UTF-8 class table')
    stack_frames = {}
    for name in OBJECTS:
        for line in (obj/(name+'.su')).read_text().splitlines():
            location, amount, usage = line.rsplit('\t', 2)
            stack_frames[location.split(':')[-1]] = {'bytes': int(amount), 'compiler_class': usage}
    return dict(details, evidence_class='LINKED_TOKENIZER_FIXTURE_NOT_BOOTED',
                tokenizer_sha256=expected_sha, asset_sha256=digest(asset),
                hash_page_bytes=hash_page_bytes, trace_enabled=trace,
                elf_sha256=digest(elf.read_bytes()), rom_sha256=digest(rom), rom_bytes=len(rom),
                gcc=inspect('gcc', '--version').splitlines()[0],
                libdragon_sha256=digest((prefix/'mips64-elf/lib/libdragon.a').read_bytes()),
                linked_symbols_bytes={name: symbols[name][0] for name in required},
                named_static_symbols_bytes=static, individual_compiler_frames=stack_frames,
                prompt_contract='UTF8_NO_NUL_512_BYTES' if utf8 else 'ASCII_NO_NUL_512_BYTES',
                unicode_class_table_bytes=symbols.get('lfm3_classes', (0, ''))[0],
                fixture_probe_cases=len(probes), fixture_expected_token_ids=len(expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--tokenizer-sha256', required=True)
    parser.add_argument('--prefix', type=Path, default=Path.home()/'.local/share/n64-toolchain')
    parser.add_argument('--utf8', action='store_true')
    parser.add_argument('--hash-page-bytes', type=int, choices=(128, 256, 512), default=512)
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--dfs-rom-offset', type=lambda raw: int(raw, 0))
    args = parser.parse_args()
    result = compile_fixture(args.out.resolve(), args.prefix.resolve(), args.tokenizer.read_bytes(),
                             args.tokenizer_sha256, utf8=args.utf8, hash_page_bytes=args.hash_page_bytes,
                             dfs_rom_offset=args.dfs_rom_offset, trace=args.trace)
    (args.out/'link_receipt.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')


if __name__ == '__main__':
    main()
