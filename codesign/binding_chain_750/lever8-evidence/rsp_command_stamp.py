"""Fail-closed staging for a sparse RSP DP_CLOCK command bracket.

Default off means the original builder/ROM. With the flag, Key/Value command
entry is stamped before their first DMA, command exit after their ordinary
result DMA; a dead KW0 DMEM slot is reused for one 16-byte stamp and DMAOut
to an isolated CPU mailbox. This is a COMMAND WALL including SP DMA stalls,
not exclusive RSP execution or SP DMA service. Null-clock bracket controls
hold the same code placement but replace mfc0 reads with zero.
"""
from __future__ import annotations

from pathlib import Path
HERE=Path(__file__).resolve().parent

def once(s:str,a:str,b:str)->str:
    if s.count(a)!=1:
        raise ValueError(f"RSP command-stamp source drift ({s.count(a)}): {a[:100]!r}")
    return s.replace(a,b,1)


def patch_rsp(blob:bytes, *, null_clock:bool=False)->bytes:
    s=blob.decode("ascii")
    for cmd,suffix,magic in (("KeyDot_Run","KeyDot_Run",0x5436434b),
                              ("ValueDot_Run","ValueDot_Run",0x54364356)):
        head=cmd+":\n"
        if s.count(head)!=1: raise ValueError("missing command "+cmd)
        left,body=s.split(head,1)
        if cmd=="KeyDot_Run":
            body,marker,tail=body.partition("ValueDot_Run:\n")
            if not marker: raise ValueError("missing ValueDot")
        else:
            marker=tail=""
        start=(" srl k1,a3,24\n"
               f" beqz k1,.L{suffix}_stamp_begin_skip\n nop\n"
               + (" move fp,zero\n" if null_clock else " mfc0 fp,COP0_DP_CLOCK\n")
               +f".L{suffix}_stamp_begin_skip:\n")
        body=once(body," move s7,ra\n"," move s7,ra\n"+start)
        end=(" srl k1,a3,24\n"
             f" beqz k1,.L{suffix}_stamp_end_skip\n nop\n"
             +(" move k0,zero\n" if null_clock else " mfc0 k0,COP0_DP_CLOCK\n")
             +" li t7,KW0\n"
             +f" li t6,0x{magic:08x}\n"
             +" sw t6,0(t7)\n sw a3,4(t7)\n"
             +" li t6,0xffffff\n and fp,fp,t6\n and k0,k0,t6\n"
             +" sw fp,8(t7)\n sw k0,12(t7)\n"
             +" sll s0,a3,8\n srl s0,s0,8\n"
             +" li s4,KW0\n li t0,15\n move t1,zero\n"
             +" jal DMAOut\n nop\n"
             +f".L{suffix}_stamp_end_skip:\n")
        body=once(body," jal DMAOut\n nop\n move ra,s7\n",
                  " jal DMAOut\n nop\n"+end+" move ra,s7\n")
        s=left+head+body+marker+tail
    return s.encode("ascii")


def patch_attention(blob:bytes)->bytes:
    s=blob.decode("utf-8")
    anchor="static uint16_t g3_val_first[E_NH * E_HD * 2] __attribute__((aligned(64)));\n"
    s=once(s,anchor,
           '#include "g3_rsp_command_stamp.h"\n'+anchor)
    s=once(s,"w7_phys24(raw+h*E_CTX*2+half*128*2), 128);",
           "w7_phys24(raw+h*E_CTX*2+half*128*2), g3_rc_arg(0,l,h,half));")
    s=once(s,"w7_phys24((half?g3_val_second:g3_val_first)+h*E_HD*2), 128);",
           "w7_phys24((half?g3_val_second:g3_val_first)+h*E_HD*2), g3_rc_arg(1,l,h,half));")
    return s.encode()


def patch_generated_main(blob:bytes)->bytes:
    s=blob.decode("utf-8")
    if "g3_rc_begin(pos)" in s: raise ValueError("RSP command guest stamp already staged")
    s=once(s,"        uint32_t t0=TICKS_READ();",
           "        g3_rc_begin(pos);\n        uint32_t t0=TICKS_READ();")
    s=once(s,"        uint32_t elapsed=TICKS_READ()-t0;",
           "        uint32_t elapsed=TICKS_READ()-t0;\n        g3_rc_end(pos);")
    marker='    w7_log("T64BENCH,G3_SUSTAINED_DONE,'
    s=once(s,marker,"    g3_rc_dump();\n"+marker)
    return s.encode()
