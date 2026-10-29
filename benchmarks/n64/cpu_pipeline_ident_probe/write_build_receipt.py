"""HOST immutable receipt; binds committed sources, model freeze, toolchain and ROM."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from gen_probe import canonical

PROBE=Path(__file__).resolve().parent
ROOT=PROBE.parents[2]
SOURCES=('Makefile','main.c','measure.S','gen_probe.py','freeze_predictions.py','verify_capture.py','write_build_receipt.py','test_probe.py','README.md',
         '../crash_recovery.c','../crash_recovery.h','../sc64aux.c','../sc64aux.h')


def sha(data): return hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-commit',required=True); p.add_argument('--prereg-commit',required=True)
    p.add_argument('--prereg',type=Path,required=True); p.add_argument('--rom',type=Path,required=True)
    p.add_argument('--case-list',type=Path,required=True); p.add_argument('--toolchain',type=Path,required=True)
    p.add_argument('--build-id',required=True); p.add_argument('--build-log',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise SystemExit('refusing to overwrite build receipt')
    sources={}
    for name in SOURCES:
        path=(PROBE/name).resolve(); relative=str(path.relative_to(ROOT))
        data=path.read_bytes()
        if data!=subprocess.check_output(['git','show',a.source_commit+':'+relative],cwd=ROOT):
            raise ValueError('uncommitted build/verification input: '+name)
        sources[relative]=sha(data)
    prereg_path=str(a.prereg.resolve().relative_to(ROOT)); frozen=a.prereg.read_bytes()
    if frozen!=subprocess.check_output(['git','show',a.prereg_commit+':'+prereg_path],cwd=ROOT): raise ValueError('uncommitted preregistration')
    prereg=json.loads(frozen); rom=a.rom.read_bytes(); spec=json.loads(a.case_list.read_bytes())
    if (sha(rom)!=prereg['audit']['rom_sha256'] or sha(canonical(spec))!=prereg['case_sha256']
            or a.build_id.encode() not in rom): raise ValueError('build/freeze identity mismatch')
    prefix=a.toolchain
    toolpaths=['bin/mips64-elf-gcc','bin/mips64-elf-as','bin/mips64-elf-ld','bin/n64tool','bin/n64elfcompress',
               'include/n64.mk','mips64-elf/lib/libdragon.a','mips64-elf/lib/n64.ld']
    receipt=dict(schema='t64_cpu_pipeline_ident_build_v1',evidence='HOST build / UNCLEAN',build_id=a.build_id,
                 source_commit=a.source_commit,source_sha256=sources,prereg_commit=a.prereg_commit,prereg_path=prereg_path,
                 prereg_sha256=sha(frozen),prereg_commit_time_unix=int(subprocess.check_output(['git','show','-s','--format=%ct',a.prereg_commit],cwd=ROOT)),
                 rom_path=str(a.rom.resolve()),rom_sha256=sha(rom),rom_size=len(rom),case_sha256=sha(canonical(spec)),
                 audit=prereg['audit'],toolchain_path=str(prefix),toolchain_sha256={x:sha((prefix/x).read_bytes()) for x in toolpaths},
                 compiler_version=subprocess.check_output([str(prefix/'bin/mips64-elf-gcc'),'--version'],text=True).splitlines()[0],
                 build_log_sha256=sha(a.build_log.read_bytes()),libdragon_preview='not set; installed n64.mk bytes pinned',
                 build_flags='installed n64.mk: -march=vr4300 -mtune=vr4300 -mabi=o64 -O2; -Werror; .set noreorder/noat/nomacro; ELF compression=0',
                 physical_upload_performed=False,physical_measurement_performed=False,emulator_run_performed=False,
                 independent_review=False,residuals=prereg['residuals'])
    with a.output.open('x') as out: out.write(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(output=str(a.output),rom_sha256=sha(rom),receipt_canonical_sha256=sha(canonical(receipt)))))


if __name__=='__main__': main()
