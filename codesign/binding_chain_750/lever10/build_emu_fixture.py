#!/usr/bin/env python3
"""Build two-position Ares-only fixture from frozen lever10 staged builds.

Outputs must be new, under lever10. Does not touch the preserved staged builds.
"""
import hashlib, json, os, shutil, struct, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / 'fresh-validation-20261113-175936'
BANK = Path('/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin')
BANK_SHA = 'ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc'
PROMPT_SHA = '80dd5182131c7be3b12a9f89b1ce5d5209e6c1fc0ab203c5c91409810b5094fe'
MAIN_SHA = {'off':'021293049fa7a8d117f6ab28041999c9df817fc4329f56e57a10aa7a1e6f0cfc', 'on':'0ee5bcb5d02e33c020332fe84cb38addb4dfcaab443b4f18334d19f90121366c'}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def once(s,a,b):
    if s.count(a)!=1: raise ValueError(f'anchor count {s.count(a)}: {a[:80]}')
    return s.replace(a,b,1)

def lookup(ids, pos, j):
    o2=((0xF148CE9B,0x7CA7FD45,0xAFA582FB),(0xEFE97E1B,0x0BFEC08D,0xB00B7A83),(0x9A798529,0xC6661B15,0x3C312E63),(0x5A4B125D,0x45AFAF27,0xF099C175))
    o3=((0x683CF3FB,0xD0340EF9,0xBF04DCD5,0x655D015B),(0x43B2A959,0x256E625D,0x78FE66DF,0x85565663),(0x49E081DB,0x2DD96C09,0xBFC36509,0x054B13F3),(0xAAD065ED,0x0CE4FB15,0x450165F3,0x3B963767))
    m = (o2 if j<4 else o3)[j%4]; cur=ids[pos]; p1=ids[pos-1] if pos>=1 else 16384; p2=ids[pos-2] if pos>=2 else 16384
    mask=0xffffffff
    h=((p1*m[0]) ^ (cur*m[1])) & mask if j<4 else ((p2*m[0]) ^ (p1*m[1]) ^ (cur*m[2])) & mask
    h ^= h>>15; h=(h*m[-1]) & mask; h ^= h>>13
    idx=h%(1179649 if j<4 else 1966123)
    s2=(1179649+14)//15; s3=(1966123+14)//15
    off=(j*s2 if j<4 else 4*s2+(j-4)*s3)+idx//15
    assert 0 <= off < 838876
    return 2093568+off, idx%15

def main():
    if len(sys.argv) not in (2,3) or (len(sys.argv)==3 and sys.argv[2] not in ('--repair-queue-size', '--current-probe')): raise SystemExit('usage: build_emu_fixture.py NEW_OUTPUT_DIR_UNDER_LEVER10 [--repair-queue-size|--current-probe]')
    repair = len(sys.argv)==3 and sys.argv[2]=='--repair-queue-size'
    current_probe = len(sys.argv)==3 and sys.argv[2]=='--current-probe'
    out=Path(sys.argv[1]).resolve()
    if not out.is_relative_to(HERE) or out==HERE or out.exists(): raise SystemExit('output must be a new directory beneath lever10')
    if sha(BANK)!=BANK_SHA: raise SystemExit('bank digest mismatch')
    provenance=json.loads((HERE/'guest-input-provenance-20261113.json').read_text())
    source_pins=json.loads((HERE/'fixture-source-inputs.json').read_text())
    for arm in ('off','on'):
        inp=BASE/arm/'g5l2'; src=inp/'source/benchmarks/n64/e2e_decoder_v1/main.c'
        if sha(src)!=MAIN_SHA[arm]: raise SystemExit(f'{arm} main source mismatch')
        source=inp/'source'
        if any(p.is_symlink() for p in source.rglob('*')): raise SystemExit('source symlink refused')
        actual_source={str(p.relative_to(source)):sha(p) for p in sorted(source.rglob('*')) if p.is_file()}
        if actual_source!=source_pins[arm]: raise SystemExit(f'{arm} staged source mismatch')
        fs=inp/'build/obj/fsroot'
        actual={str(p.relative_to(fs)):{'size':p.stat().st_size,'sha256':sha(p)} for p in sorted(fs.rglob('*')) if p.is_file()}
        if actual!=provenance[arm]: raise SystemExit(f'{arm} filesystem input mismatch')
    prompt=BASE/'off/g5l2/build/obj/fsroot/prompts.bin'
    if sha(prompt)!=PROMPT_SHA: raise SystemExit('prompt mismatch')
    raw=prompt.read_bytes(); ids=struct.unpack_from('>128H',raw,20)
    pairs=[(pos,j,*lookup(ids,pos,j)) for pos in range(2) for j in range(8)]
    sectors={}
    with BANK.open('rb') as f:
        for _,_,lba,_ in pairs:
            f.seek((lba-2093568)*512); data=f.read(512)
            if len(data)!=512: raise ValueError('short bank sector')
            sectors[lba]=data
    records=[]
    for lba,data in sorted(sectors.items()):
        records.append('{%du,{%s}}' % (lba,','.join(str(b) for b in data)))
    header='/* Generated from pinned bank, emulator fixture only. */\nstatic const struct { uint32_t lba; uint8_t bytes[512]; } l10_sectors[] = {\n'+',\n'.join(records)+'\n};\n'
    tool=Path.home()/'.local/share/n64-toolchain'; env=dict(os.environ,N64_INST=str(tool), PATH=str(tool/'bin')+os.pathsep+os.environ.get('PATH',''))
    out.mkdir()
    receipt={'source_pins_sha256':sha(HERE/'fixture-source-inputs.json'), 'builder_sha256':sha(Path(__file__)), 'toolchain':{x:sha(tool/x) for x in ('bin/n64tool','bin/mips64-elf-gcc','mips64-elf/lib/libdragon.a','include/n64.mk')}, 'bank_sha256':BANK_SHA,'prompt_sha256':PROMPT_SHA,'positions':2,'queue_size_repair':repair,'current_probe_sha256':sha(HERE/'guest_probe.c') if current_probe else None,'lookups':[{'position':p,'j':j,'lba':l,'entry':e,'sector_sha256':hashlib.sha256(sectors[l]).hexdigest()} for p,j,l,e in pairs], 'arms':{}}
    for arm in ('off','on'):
        src0=BASE/arm/'g5l2'; d=out/arm; shutil.copytree(src0/'source',d/'source',symlinks=False); shutil.copytree(src0/'build/obj/fsroot',d/'build/obj/fsroot',symlinks=False)
        c=d/'source/benchmarks/n64/e2e_decoder_v1'; (c/'l10_fixture_sectors.h').write_text(header)
        main=c/'main.c'; s=main.read_text(); s=once(s,'#include "x5v6_sd_bram_sched.h"','#include "x5v6_sd_bram_sched.h"\n#include "l10_fixture_sectors.h"')
        s=once(s,'static bool sd_bringup(void) {','static bool sd_bringup(void) {\n    debugf("L10_FIXTURE,sd_bringup=emulated,geometry=not_tested\\n");\n    sd_ready = true; return true;')
        s=once(s,'        int rc = cart_card_rd_dram(sd_buf[j], sd_lba[j], 1u);', '''        int rc = -1;
        for (unsigned k=0; k<sizeof l10_sectors/sizeof l10_sectors[0]; ++k) {
            if (l10_sectors[k].lba == sd_lba[j]) {
                volatile uint8_t *dst = (volatile uint8_t *)((uintptr_t)sd_buf[j] | 0x20000000u);
                for (unsigned b=0; b<512; ++b) dst[b] = l10_sectors[k].bytes[b];
                rc = 0; break;
            }
        }
        debugf("L10_FIXTURE_READ,pos=%u,j=%u,lba=%u,entry=%u,rc=%d\\n",sd_cur_token,j,(unsigned)sd_lba[j],(unsigned)sd_ent[j],rc);''')
        s=once(s,'    int cart_rc = cart_init();\n    if (cart_rc != 0 || cart_type != CART_SC) {\n        w7_log("ERROR,X5_CART_INIT,rc=%d,type=%d\\n", cart_rc, cart_type);\n        goto failed;\n    }','    debugf("L10_FIXTURE,cart_init=skipped,emulator_only=1\\n");')
        s=once(s,'    debug_init_usblog(); sc64aux_init(NULL); t64_hwtelemetry_init();','    debug_init_usblog(); debug_init_isviewer(); sc64aux_init(NULL); t64_hwtelemetry_init();')
        inject='''        debugf("L10_FIXTURE_STEP,pos=%u,input=%u,next=%d,state_x_crc=%08x,sd_jobs=%u\\n",pos,id,next,(unsigned)e_crc32_be_floats(state.x,E_D),(unsigned)sd_jobs);
'''
        if arm=='on': inject+='        l10_guest_report();\n'
        inject+='''        if (pos == 1) { debugf("L10_FIXTURE_DONE,positions=2,emulator_only=1\\n"); for (;;) wait_ms(10); }
'''
        s=once(s,'        if (pos>=127) {\n            unsigned j=pos-127;',inject+'        if (pos>=127) {\n            unsigned j=pos-127;')
        main.write_text(s)
        if repair and arm=='on':
            probe=c/'guest_probe.c'; t=probe.read_text()
            t=once(t,'rspq_write(overlay, 1, PhysicalAddr(input), PhysicalAddr(output));','rspq_write(overlay, 1, PhysicalAddr(input), PhysicalAddr(output), 0);')
            t=once(t,'rspq_write(overlay, 2, PhysicalAddr(input), PhysicalAddr(output));','rspq_write(overlay, 2, PhysicalAddr(input), PhysicalAddr(output), 0);')
            probe.write_text(t)
        if current_probe and arm=='on':
            probe=c/'guest_probe.c'
            probe.write_bytes((HERE/'guest_probe.c').read_bytes())
            if sha(probe)!=receipt['current_probe_sha256']: raise ValueError('current probe changed during staging')
        manifest=json.loads((src0/'manifest.json').read_text()); cmd=list(manifest['build_command']); cmd[2]=str(c/'Makefile')
        cmd=[('PROJECT_ROOT='+str(d/'source')) if a.startswith('PROJECT_ROOT=') else ('ROM_BUILD_ID=l10-emulator-fixture-'+arm) if a.startswith('ROM_BUILD_ID=') else a for a in cmd]
        with (d/'build.log').open('w') as log: subprocess.run(cmd,cwd=d/'build',env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
        rom=d/'build/e2e_decoder_v1.z64'; elf=d/'build/obj/e2e_decoder_v1.elf'
        receipt['arms'][arm]={'source_main_before_sha256':MAIN_SHA[arm], 'source_main_after_sha256':sha(main),'fixture_header_sha256':sha(c/'l10_fixture_sectors.h'), 'probe_sha256':sha(c/'guest_probe.c') if arm=='on' else None,'rom_sha256':sha(rom),'elf_sha256':sha(elf),'command':cmd}
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(receipt,indent=2,sort_keys=True))
if __name__=='__main__': main()
