"""Emit a single assembly unit. Use mips64-elf-gcc -c -x assembler-with-cpp -mabi=32 -march=mips1."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent

def assembly(fmt,cols,rows):
    if fmt not in ('q8','q8n','q6') or not 1<=rows<=0x7ffffffe:
        raise ValueError('format or rows')
    if not 0<cols<=32768 or cols%(32 if fmt!='q6' else 256):
        raise ValueError('width must be a positive whole number of quantization blocks <=32768')
    groups=(cols//32+3)&~3
    chunk=next(i for i in range(24,0,-4) if groups%i==0)
    context=dict(NARROW=int(fmt=='q8n'),Q8=int(fmt!='q6'), GROUPS=groups, CHUNK=chunk, SLABS=cols//256, ROWS=rows)
    text=''.join(f'#define {k} {v}\n' for k,v in context.items())
    text+=(HERE/'scan.S').read_text()
    text=text.replace('/* NARROW */',(HERE/'narrow.inc').read_text())
    if fmt=='q6':
        src=(HERE.parent/'tinybrain_packed_kernels/q6_strip_scheduled.S').read_text()
        # Supply already split X and keep the project's scheduled decoder unchanged.
        text=text.replace('/* Q6_CONSTANTS */',src[src.index('    ori t0, zero, 1920'):src.index('#include "../v6_head_pipeline')])
        text+=src[src.index('pipeline_tile:'):]
    return text

if __name__=='__main__':
    fmt,cols,rows=sys.argv[1:]
    print(assembly(fmt,int(cols),int(rows)))
