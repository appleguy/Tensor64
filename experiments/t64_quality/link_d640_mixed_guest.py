"""Offline G5L2 D640 mixed guest linkage. Never boots or writes card media."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

from benchmarks.n64.g3_champ16k_runtime_v1.pack_paired_gemv import pack_matrix
from experiments.t64_quality.assemble_d640_mixed_q15 import (
    HERE, HDR, MIXED, EXPERTS, EXPERT_BYTES, SHAPES, TAIL, align, file_sha,
    identity, pinned_json, shape,
)
from experiments.t64_quality.replay_d640_mixed_q15 import CORE, PROMPT_SHA, change

from scripts.x5v6_moe import USB_DEBUG_ROM_OFF, USB_DEBUG_RESERVE, SAVE_ROM_OFF, cart_window_violations

GUEST_MAGIC = b'T64M31P1'


def paired_guest_group(blob):
    h = HDR.unpack_from(blob)
    if h[:3] != (MIXED,2,EXPERTS) or any(h[-2:]):
        raise ValueError('not host mixed wire')
    out = bytearray(blob)
    out[:8] = GUEST_MAGIC
    total = [0,0]
    cursor = 64
    for l,mask in enumerate(h[11:13]):
        start, shared, expert, rec = h[3+4*l:7+4*l]
        if start!=cursor or mask>>7 or expert!=start+shared or rec!=EXPERT_BYTES:
            raise ValueError('invalid mixed extents')
        for i,(_,r,c) in enumerate(SHAPES):
            m = shape(cursor,3 if mask & (1<<i) else 4,r,c)
            if m.end > expert:
                raise ValueError('shared matrix overruns tail')
            if m.bits==4:
                end = cursor+m.code_bytes
                out[cursor:end] = pack_matrix(blob[cursor:end],r,c)
                total[1]+=1
            else:
                if m.scale_off!=m.code_off+m.code_bytes:
                    raise ValueError('noncontiguous packed scale')
                total[0]+=1
            cursor=m.end
        if cursor+TAIL != expert:
            raise ValueError('invalid norms/step extent')
        cursor=expert
        for _ in range(EXPERTS):
            rec_start=cursor
            for r,c in ((512,640),(512,640),(640,512)):
                n=r*c//2
                out[cursor:cursor+n]=pack_matrix(blob[cursor:cursor+n],r,c)
                cursor=align(align(cursor+n)+r*c//256)
            if cursor != rec_start+rec:
                raise ValueError('invalid expert matrix extent')
    if cursor!=len(blob):
        raise ValueError('noncanonical file end')
    return out,total


def paired_factors(blob, shapes):
    out=bytearray(blob)
    cursor=0
    for r,c in shapes:
        n=r*c//2
        out[cursor:cursor+n]=pack_matrix(blob[cursor:cursor+n],r,c)
        cursor+=n+r*c//256
    if cursor!=len(blob):
        raise ValueError('unexpected resident weight extent')
    return out



def cart_assets(rom, dfs, fs):
    """Use the boot TOC and both DragonFS indexes, not raw byte searches."""
    def u32(data, pos, count=1):
        return struct.unpack_from('>'+'I'*count,data,pos)
    toc=rom.index(b'TOC0',0,0x4000)
    total,stride,count=u32(rom,toc+4,3)
    if (rom[:4]!=bytes.fromhex('80371240') or rom.find(b'TOC0',toc+1,0x4000)!=-1
            or stride!=64 or count!=3 or total<16+stride*count):
        raise ValueError('invalid boot TOC')
    entries={}
    for j in range(count):
        p=toc+16+j*stride
        entries[rom[p+4:p+stride].split(b'\0',1)[0]]=u32(rom,p)[0]
    base=entries[b'e2e_decoder_v1.dfs']
    if base%16 or not toc+total<=entries[b'e2e_decoder_v1.elf.stripped']<entries[b'e2e_decoder_v1.elf.sym']<base:
        raise ValueError('invalid TOC offsets')
    if rom[base:base+len(dfs)]!=dfs or dfs[4:21]!=b'\xff'*4+b'DragonFS 2.0\0':
        raise ValueError('ROM does not bind exact DragonFS')
    (lookup,)=u32(dfs,252)
    n,paths=u32(dfs,lookup,2)
    if n!=len(fs) or paths<lookup+8+16*n or paths>=len(dfs):
        raise ValueError('invalid DragonFS fast lookup header')
    assets={}
    p=256
    for i in range(n):
        nxt,length=u32(dfs,p,2)
        name=dfs[p+8:p+252].split(b'\0',1)[0].decode('ascii')
        start=u32(dfs,p+252)[0]
        if (name not in fs or name in assets or length!=len(fs[name]) or start%256
                or start<p+256 or start+length>lookup or dfs[start:start+length]!=fs[name]):
            raise ValueError('DragonFS directory/payload mismatch')
        assets[name]=dict(rom_offset=base+start,bytes=length,dfs_offset=start)
        if (i==n-1 and nxt) or (i<n-1 and (nxt<start+length or nxt%256 or nxt>=lookup)):
            raise ValueError('invalid DragonFS directory chain')
        p=nxt
    found=set()
    for j in range(n):
        key, packed, off, length=u32(dfs,lookup+8+16*j,4)
        start=paths+(packed & 0xfffff)
        raw=dfs[start:start+(packed>>20)]
        name=raw[:-1].decode('ascii')
        expected_key=0
        for b in raw[:-1]:
            expected_key=(expected_key*31+b)&0xffffffff
        if (not raw.endswith(b'\0') or key!=expected_key or name not in assets or name in found
                or (off,length)!=(assets[name]['dfs_offset'],assets[name]['bytes'])):
            raise ValueError('fast lookup disagrees with directory')
        found.add(name)
    return assets


def ranges_for(fs):
    out={}
    for name,blob in fs.items():
        if name.startswith('x5v6_core_'):
            h=HDR.unpack_from(blob)
            # The two per-layer contiguous regions are [shared, last expert].
            out[name]=[(0,64)]+[(h[3+i*4],h[5+i*4]+EXPERTS*h[6+i*4]) for i in range(2)]
            if h[13] and any(blob[out[name][1][1]:out[name][2][0]]):
                raise ValueError('nonzero reserved hole bytes')
    return out


def add_last_layer_gap(blob, gap):
    if gap<=0 or gap%64 or HDR.unpack_from(blob)[13]:
        raise ValueError('invalid gap insertion')
    shared1,_,expert1=struct.unpack_from('>III',blob,32)
    dst=bytearray(blob[:shared1])+bytearray(gap)+blob[shared1:]
    for pos,val in [(32,shared1+gap),(40,expert1+gap),(56,gap)]:
        struct.pack_into('>I',dst,pos,val)
    return dst


def sd_extent_bindings(c, bank_meta, rows_bytes, bank_bytes):
    guest=(c/'guest_binding.h').read_text()
    engram=(c/'x5v6_engram_real.h').read_text()
    rows_base=int(re.search(r'#define G3_SD_ROWS_LBA (\d+)u',guest)[1])
    eng_count, eng_base=map(int,re.search(r'offset < (\d+)u\) return (\d+)u \+ offset;',engram).groups())
    if (rows_bytes!=8192*340 or bank_bytes!=eng_count*512 or
            bank_meta['last_lba']-bank_meta['start_lba']+1!=eng_count or
            '#define G3_INPUT_SD 1' not in guest or
            rows_base+(rows_bytes+511)//512>eng_base):
        raise ValueError('SD sidecar geometry does not match staged bindings')
    logical=bank_meta['start_lba']
    for j,table in enumerate(bank_meta['tables']):
        need=1179649 if j<4 else 1966123
        if (table['table']!=j or table['rows']!=need or table['start_lba']!=logical
                or table['sectors']!=(need+14)//15):
            raise ValueError('SD table layout mismatch')
        logical+=table['sectors']
    if len(bank_meta['tables'])!=8 or logical!=bank_meta['last_lba']+1:
        raise ValueError('incomplete SD table map')
    return dict(rows_base_lba=rows_base,rows_sectors=(rows_bytes+511)//512,
                sol11_base_lba=eng_base,sol11_sectors=eng_count)

def patch(c):
    for name in ('d640_mixed_guest.h','d640_mixed_group_reference.c','dense_int3_q15_reference.c'):
        shutil.copyfile(HERE/name,c/name)
    p=c/'main.c'
    s=p.read_text()
    s=change(s,'} core_image;', '    uint8_t packed_mask[LAYERS_PER_GROUP];\n} core_image;')
    s=change(s,'static bool rsp_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {',
             '#include "d640_mixed_guest.h"\n'
             'static bool rsp_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {\n'
             '    if (mixed_mapped(m)) return mixed_cpu_gemv(m,q,out);')
    start=s.index('#if X5V6_MOE_E\n    if (memcmp(hdr, "T64MOE01"')
    end=s.index('\nstatic bool read_resident_x5',start)
    s=s[:start]+'''    if (mixed_directory(image,hdr)) return true;
    X5_STEP_FAIL("mixed_dir_header", "name=%s",name);
    return false;
}
'''+s[end:]
    start=s.index('static size_t layer_cpu_off(void)')
    end=s.index('#if X5V6_MOE_E && X5V6_EXPERT_SLOTS',start)
    s=s[:start]+'''static size_t layer_cpu_off(void) {
    /* Packed shared matrices and the tail are CPU-read. Both DMA completion
     * paths invalidate the complete shared slot before mapping it. */
    return 0;
}
'''+s[end:]
    s=change(s,'    const uint8_t *q = p;\n    for (unsigned k = 0; k < E_NMAT; ++k) {',
             '    const uint8_t *q = p;\n'
             '    uint8_t mask=stream.images[group].packed_mask[local_layer];\n'
             '    guest_packed[global_layer]=mask;\n'
             '    for (unsigned k = 0; k < E_NMAT; ++k) {')
    s=change(s,'w->codes = q; q += MAT_ROWS[k] * MAT_COLS[k] / 2;',
             'w->codes = q; q += MAT_ROWS[k] * MAT_COLS[k] * ((mask & (1u<<k)) ? 3u : 4u) / 8;')
    s=change(s,'/* Offset of the first CPU-read byte in a layer record: the norms and step embeds follow the 7 matrices\' codes+scales.\n'
             ' * Everything before it is read only by the RSP (via e_mat codes/scales), never by the CPU. */\n','')
    # Compact checksum records preserve SRAM budget and are emitted after
    # the run (none of these prints changes PI/RSP overlap inside the window).
    s,n=re.subn(r'        w7_log\("T64BENCH,G3_SUSTAINED_TOKEN,.*?;\n',
        lambda _: '        w7_log("T64BENCH,G3_SUSTAINED_TOKEN,index=%u,input=%u,id=%u,crc=%08x\\n",'
                  'j,rec[j].in,rec[j].id,rec[j].crc);\n',s)
    if n!=1:
        raise ValueError('missing sustained token emitter')
    s=change(s,'    w7_log("T64BENCH,G3_SUSTAINED_DONE,',
             '    w7_log("T64BENCH,D640_MIXED_PATH,packed_calls=%u\\n",guest_packed_calls);\n'
             '    w7_log("T64BENCH,G3_SUSTAINED_DONE,')
    s=change(s,'    e_state_reset(&state); state.clock = clock_read;',
             '    guest_packed_calls=0;\n'
             '    e_state_reset(&state); state.clock = clock_read;')
    p.write_text(s)
    p=c/'g3_tile_epilogue.h'
    p.write_text(change(p.read_text(),'    if (m->rows % 32 || m->cols % 64 || m->rows * 4u > DOT_BYTES) {',
                        '    if (mixed_mapped(m) || m->rows % 32 || m->cols % 64 || m->rows * 4u > DOT_BYTES) {'))


def link(stage, manifest, sha, out, prefix):
    d=pinned_json(manifest,sha)
    for name,e in d['files'].items():
        if Path(name).name!=name:
            raise ValueError('unsafe asset filename')
        identity(manifest.parent/name,e['bytes'],e['sha256'])
    sp=stage/'oracle/prompts.bin'
    identity(sp,276,PROMPT_SHA)
    if json.loads((stage/'source_prompts.json').read_text())['tokenizer_sha256']!=d['tokenizer_sha256']:
        raise ValueError('prefix tokenizer mismatch')
    stage_info=json.loads((stage/'manifest.json').read_text())
    if not stage_info['g3_runtime']['rsp_gemv_paired']:
        raise ValueError('expected paired RSP staging')
    out.mkdir()
    src=out/'source'
    shutil.copytree(stage/'source',src)
    patch(src/CORE)
    fs=out/'obj/fsroot'
    fs.mkdir(parents=True)
    tiles=[0,0]
    for name in d['files']:
        p=manifest.parent/name
        if re.fullmatch(r'x5v6_core_[0-4].bin',name):
            blob,n=paired_guest_group(p.read_bytes())
            tiles=[a+b for a,b in zip(tiles,n,strict=True)]
            (fs/name).write_bytes(blob)
        elif name in ('engram_kv_fused.bin','z3_head.bin'):
            dims=[(1280,512)] if name.startswith('engram') else [(128,640),(8192,128)]
            (fs/name).write_bytes(paired_factors(p.read_bytes(),dims))
        elif name in ('x5_resident.bin','g3_router.bin','engram_norms.bin'):
            shutil.copyfile(p,fs/name)
        elif name in ('g3_rows.bin','sol11_bank.bin','sol11_bank.bin.json'):
            (out/name).symlink_to(p)  # retained as local sidecars only
        else:
            raise ValueError(f'unexpected file {name}')
    if tiles!=[47,23]:
        raise ValueError('wrong mix')
    sidecar_extents=sd_extent_bindings(src/CORE,json.loads((out/'sol11_bank.bin.json').read_text()),
                                       (out/'g3_rows.bin').stat().st_size,
                                       (out/'sol11_bank.bin').stat().st_size)
    shutil.copyfile(sp,fs/'prompts.bin')
    flags=stage_info['build_command'][4:-1]
    flags=[x for x in flags if not x.startswith(('PROJECT_ROOT=','ROM_BUILD_ID=','T64_SOURCE_SHA=','X5V6_TEXT_PAD='))]
    cc=prefix/'bin/mips64-elf-gcc'
    env=dict(os.environ,N64_INST=str(prefix),N64_GCCPREFIX=str(prefix))
    source_hashes={str(p.relative_to(src)):file_sha(p) for p in sorted(src.rglob('*')) if p.is_file()}
    build_hash=hashlib.sha256(json.dumps(source_hashes,sort_keys=True).encode()
                             + bytes.fromhex(sha)+bytes.fromhex(file_sha(Path(__file__)))
                             + bytes.fromhex(file_sha(cc))).hexdigest()
    build_id='t64rom1:d640m'+build_hash[:20]
    cmd=['make','-f',str(src/CORE/'Makefile'),'-j4',f'PROJECT_ROOT={src}',
         f'ROM_BUILD_ID={build_id}','T64_SOURCE_SHA=mixed-offline',*flags,'all']
    with (out/'build.log').open('x') as f:
        subprocess.run(cmd,env=env,cwd=out,check=True,stdout=f,stderr=subprocess.STDOUT)
    rom=out/'e2e_decoder_v1.z64'
    elf=out/'obj/e2e_decoder_v1.elf'
    def inspect():
        payloads={p.name:p.read_bytes() for p in fs.iterdir()}
        return payloads,cart_assets(rom.read_bytes(),(out/'obj/e2e_decoder_v1.dfs').read_bytes(),payloads)
    payloads,layout=inspect()
    name='x5v6_core_4.bin'
    ranges=ranges_for(payloads)
    base=layout[name]['rom_offset']
    early_end,late_start=ranges[name][1][1],ranges[name][2][0]
    if base+early_end>USB_DEBUG_ROM_OFF:
        raise ValueError('cart window would need a different insertion boundary')
    gap=align(USB_DEBUG_ROM_OFF+USB_DEBUG_RESERVE-(base+late_start))
    (fs/name).write_bytes(add_last_layer_gap(payloads[name],gap))
    # Files can share the same mtime at make's resolution. Force recreation.
    (out/'obj/e2e_decoder_v1.dfs').unlink()
    rom.unlink()
    with (out/'build.log').open('a') as f:
        subprocess.run(cmd,env=env,cwd=out,check=True,stdout=f,stderr=subprocess.STDOUT)
    payloads,layout=inspect()
    violations=cart_window_violations(layout,ranges_for(payloads))
    if violations or rom.stat().st_size>SAVE_ROM_OFF:
        raise ValueError('reserved cart windows: '+str(violations))
    syms=subprocess.check_output([prefix/'bin/mips64-elf-nm',elf],text=True)
    (out/'nm.txt').write_text(syms)
    if ' t mixed_cpu_gemv\n' not in syms and ' t t64_i3_q15_gemv' not in syms and ' T t64_i3_q15_gemv\n' not in syms:
        raise ValueError('missing packed guest compute')
    if rom.stat().st_size>64*1024**2:
        raise ValueError('oversize ROM')
    receipt=dict(schema='tensor64.d640-mixed-guest-link.v1',build_id=build_id,
                 evidence='offline link; never booted',mixed_manifest_sha256=sha,
                 prompt_sha256=PROMPT_SHA,compiled_guest_files=source_hashes,
                 build_hash=build_hash,cart_layout=layout,cart_read_ranges=ranges_for(payloads),
                 usb_window_gap_bytes=gap,sd_sidecar_bindings=sidecar_extents,
                 compiler_sha256=file_sha(cc),rom_sha256=file_sha(rom),elf_sha256=file_sha(elf),
                 rom_bytes=rom.stat().st_size,group_matrix_counts=tiles,
                 rom_assets={p.name:file_sha(p) for p in sorted(fs.iterdir())},
                 sidecars={name:d['files'][name]['sha256'] for name in
                           ('g3_rows.bin','sol11_bank.bin','sol11_bank.bin.json')})
    (out/'link_receipt.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('stage','manifest','out'):
        p.add_argument(name,type=lambda s:Path(s).resolve())
    p.add_argument('sha')
    p.add_argument('--prefix',type=Path,default=Path.home()/'.local/share/n64-toolchain')
    a=p.parse_args()
    r=link(a.stage,a.manifest,a.sha,a.out,a.prefix.resolve())
    print(r['rom_sha256'],r['rom_bytes'])
