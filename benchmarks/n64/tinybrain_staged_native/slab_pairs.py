"""Unroll the actual 256-entry slab packing loops, never the scale or sum across slabs."""
from mixed_direct_build import edit

def apply(unit,data,n):
    if unit.name!="packed_kernels.c":return data
    for indent,loop in ((12,"for (unsigned p = 0; p < 8; ++p, ++act, x += 2) {"),(8,"for (unsigned p = 0; p < 16; p += 2, code += 2, x += 2) {")):
        line=indent*" "+loop
        data=edit(data,line,"#pragma GCC unroll "+str(n)+"\n"+line)
    return data
# t64-kernels-astra GPT-6 01a2cdb4-f4e2-7dc1-a290-b1e2b71aa418
