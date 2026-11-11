#!/usr/bin/env python3
"""Generate isolated RSP stopwatch variants from the production overlay."""
from pathlib import Path
from extract import SOURCE, extract

HERE = Path(__file__).resolve().parent
NAMES = ('control', 'ka', 'ko', 'out256', 'out512')

def build(name, blocks):
    op = {'control': '', 'ka': blocks['ka_vector_load'], 'ko': blocks['ko_result_init'],
          'out256': blocks['output_256'], 'out512': blocks['output_512']}[name]
    save = ''.join(f' sqv $v{i},0,{(i-16)*16},t0\n' for i in range(16,24)) if name == 'ka' else ''
    return '''#include <rsp.inc>
#define KA 0x000
#define KO 0x200
.set noreorder
.set at
.text
.globl _start
_start:
 lw s1,0xf00(zero)
 lw s2,0xf04(zero)
.Lloop:
''' + op + ''' addiu s1,-1
 bnez s1,.Lloop
 nop
''' + (' li t0,0x400\n' + save if save else '') + ''' break
 nop
#include <rsp_dma.inc>
.data
.align 3
.word 0,0
'''

def main():
    blocks = extract(SOURCE.read_text())
    for name in NAMES:
        (HERE / f'rsp_attn_{name}.S').write_text(build(name, blocks))

if __name__ == '__main__':
    main()
