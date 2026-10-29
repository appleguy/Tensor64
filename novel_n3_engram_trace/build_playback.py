#!/usr/bin/env python3
"""HOST-only native ROM build in the assigned directory. Does not execute ROMs."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from replay import ARCH, CANONICAL, HERE, Config, Layout, dump, sha, token_records


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--n64-inst',type=Path,default=Path('/Users/tech/.local/share/n64-toolchain'))
    args=ap.parse_args();inst=args.n64_inst
    if not (inst/'bin/mips64-elf-gcc').is_file():raise SystemExit('native compiler unavailable')
    cfg=Config(json.loads((CANONICAL/ARCH).read_text()))
    seqs=json.loads((HERE/'generated/fixtures.json').read_text())['sequences']
    seqs={k:v[:16] for k,v in seqs.items()}
    source_path=CANONICAL/'benchmarks/n64/sd_pi_overlap_probe/main.c'
    source=source_path.read_text()
    adapter=source[source.index('/* ---- DOM1 / PI helpers ---- */'):source.index('static inline void wdma_start')]
    geometry=(CANONICAL/'benchmarks/n64/sd_probe_geometry.h').read_bytes()
    manifest=dict(label='HOST build only; never executed on EMU or PHYS',calibration_eligible=False,
                  physical_admission=False,fixture_kind='public synthetic rows; UNCLEAN candidate wrapper',
                  adapter_source=str(source_path),adapter_source_sha256=sha(source.encode()),
                  adapter_excerpt_sha256=sha(adapter.encode()),variants=[],
                  tools={str(p):sha(p.read_bytes()) for p in [inst/'bin/mips64-elf-gcc',inst/'bin/n64tool',
                         inst/'include/n64.mk',inst/'mips64-elf/lib/libdragon.a']})
    for layout_name in ['naive34','packed15']:
        layout=Layout(cfg,layout_name)
        records=list(token_records(cfg,seqs,layout))
        desc=[]
        for rec in records:
            rows=[]
            for row in rec['rows']:
                from replay import oracle_row
                data=','.join(str(x) for x in oracle_row(row['table'],row['row']))
                rows.append('{%du,%du,{%s}}'%(row['lba'],row['offset'],data))
            desc.append('{%du,%du,{%s}}'%(rec['fixture_id'],rec['position'],','.join(rows)))
        lbas=[s[0] for rec in records for row in rec['rows'] for s in row['spans']]
        for mode in ['serial','short_bram']:
            out=HERE/'rom_build'/f'{layout_name}_{mode}';out.mkdir(parents=True,exist_ok=True)
            (out/'fs').mkdir(exist_ok=True)
            (out/'fs/weights.bin').write_bytes(bytes((i*13+17)&255 for i in range(131072)))
            (out/'sc64_read_adapter.h').write_text(adapter)
            (out/'sd_probe_geometry.h').write_bytes(geometry)
            header='''#define N3_TOKEN_COUNT %du
#define N3_LAYOUT "%s"
#define N3_MIN_LBA %du
#define N3_MAX_LBA %du
#define N3_DEADLINE_TICKS %du
typedef struct { uint32_t lba,offset; uint8_t expected[34]; } n3_row_t;
typedef struct { uint32_t fixture,position; n3_row_t rows[8]; } n3_token_t;
static const n3_token_t n3_tokens[N3_TOKEN_COUNT]={%s};
'''%(len(records),layout_name,min(lbas),max(lbas),375000 if mode=='serial' else 1875000,',\n'.join(desc))
            (out/'playback_fixture.h').write_text(header)
            name=f'n3_{layout_name}_{mode}'
            makefile='''BUILD_DIR=build
N64_ROM_ELFCOMPRESS=0
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE="T64 N3 Playback"
N64_ROM_SAVETYPE=
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math
CFLAGS += -I. -DN3_SHORT_BRAM=%d
all: %s.z64
%s.z64: build/%s.elf build/fixture.dfs
build/%s.elf: build/main.o
build/main.o: ../../playback_main.c playback_fixture.h sc64_read_adapter.h sd_probe_geometry.h
\t@mkdir -p build
\t$(CC) $(CFLAGS) -c $< -o $@
build/fixture.dfs: fs/weights.bin
\t@mkdir -p build
\t$(N64_MKDFS) $@ fs
'''%(int(mode=='short_bram'),name,name,name,name)
            (out/'Makefile').write_text(makefile)
            env=dict(os.environ,N64_INST=str(inst),PATH=str(inst/'bin')+os.pathsep+os.environ.get('PATH',''))
            proc=subprocess.run(['make','all'],cwd=out,env=env,text=True,capture_output=True)
            (out/'build.log').write_text(proc.stdout+proc.stderr)
            if proc.returncode:raise SystemExit('build failed: '+str(out/'build.log'))
            rom=out/(name+'.z64');elf=out/'build'/(name+'.elf')
            manifest['variants'].append(dict(layout=layout_name,mode=mode,rom=str(rom.relative_to(HERE)),
                rom_bytes=rom.stat().st_size,rom_sha256=sha(rom.read_bytes()),elf=str(elf.relative_to(HERE)),
                elf_sha256=sha(elf.read_bytes()),fixture_sha256=sha(header.encode()),tokens=len(records),
                assumed_consumer_deadline_ms=8 if mode=='serial' else 40,
                zero_sector_cache=True,bram_used_sectors=1,row_staging_slots=1,
                actual_sd_provisioned=False,source_sha256=sha((HERE/'playback_main.c').read_bytes())))
    dump(HERE/'generated/rom_manifest.json',manifest)
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
