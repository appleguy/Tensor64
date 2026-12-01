#!/usr/bin/env python3
"""Host-assemble N64 RSP W8 control/16x64/8x128 objects, inspect code/data size.

Uses exact installed mips64-elf GCC+binutils and libdragon RSPQ headers.
DOES NOT link a ROM, run an N64 console, or validate RSP numerical behavior.
"""
from __future__ import annotations
import hashlib,json,re,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
N64=Path('/Users/tech/.local/share/n64-toolchain')
INCLUDES=N64/'mips64-elf/include'
CC=N64/'bin/mips64-elf-gcc'
OBJDUMP=N64/'bin/mips64-elf-objdump'
CONTROL=Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/benchmarks/n64/rsp/rsp_gemv_w8.S')
SOURCES=[
 ('production_source_control',CONTROL,HERE/'rsp_gemv_w8_control.o',0x8c0),
 ('prototype_16x64',HERE/'rsp_gemv_w8_16x64.S',HERE/'rsp_gemv_w8_16x64.o',0x8c0),
 ('prototype_8x128_group64x2',HERE/'rsp_gemv_w8_8x128.S',HERE/'rsp_gemv_w8_8x128.o',0x940),
]
FLAGS=['-march=mips1','-mabi=32','-Wa,--fatal-warnings','-I'+str(N64/'include')]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def sections(obj):
    result=subprocess.run((str(OBJDUMP),'-h',str(obj)),check=True,
                          capture_output=True,text=True).stdout
    found={}
    for line in result.splitlines():
        m=re.match(r'^\s*\d+\s+(\.text|\.data|\.bss)\s+([0-9a-fA-F]+)\s+',line)
        if m:found[m.group(1)]=int(m.group(2),16)
    return found
def main():
    if not all(x.is_file() for x in (CC,OBJDUMP,INCLUDES/'rsp_queue.inc')):
        raise RuntimeError('missing pinned native RSP compiler/source headers')
    out=[]
    for name,src,dest,saved in SOURCES:
        command=[str(CC),*FLAGS,'-c',str(src),'-o',str(dest)]
        subprocess.run(command,check=True,capture_output=True,text=True)
        size=sections(dest)
        assert size['.text']<4096 and size['.data']<4096
        assert size['.data']>=saved
        objinfo={
         'name':name,'source':str(src),
         'source_sha256':sha(src),'object':str(dest),
         'object_sha256':sha(dest),
         'elf_format':'ELF32 big-endian MIPS RSP assembled, relocatable only',
         'text_section_B':size['.text'],'data_section_B':size['.data'],
         'bss_section_B':size['.bss'],
         'saved_state_source_B':saved,
         'rspq_header_and_other_data_B':size['.data']-saved,
         'assembler_exit_code':0,'compiler_args':command,
         'fits_text_and_data_section_limits':True,
         'linked_rom':False,'console_run':False,
         'numerical_parity':'NOT TESTED ON RSP',
        }
        out.append(objinfo)
        print(name,'text',size['.text'],'data',size['.data'],
              'saved_state',saved,'header_plus_other',size['.data']-saved,
              'sha',objinfo['object_sha256'][:16])
    assert [x['text_section_B'] for x in out]==[976,1024,1168],out
    assert [x['data_section_B'] for x in out]==[2784,2784,2912],out
    report={
        'evidence':'HOST-ASSEMBLED native ELF32 big MIPS objects; NOT linked or PHYSICAL',
        'N64_toolchain':str(N64),
        'compiler_version':subprocess.run((str(CC),'--version'),capture_output=True,text=True,
            check=True).stdout.splitlines()[0],
        'compiler_sha256':sha(CC),
        'rspq_header_sha256':sha(INCLUDES/'rsp_queue.inc'),
        'rsp_dma_header_sha256':sha(INCLUDES/'rsp_dma.inc'),
        'control_correctness':'compilation+section bound only, not code execution',
        'proposals':out,
    }
    (HERE/'ASSEMBLY_RECEIPT.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
