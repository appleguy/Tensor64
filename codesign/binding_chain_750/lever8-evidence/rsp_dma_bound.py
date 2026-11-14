"""Smallest opt-in SP DMA in/out *call-wall upper bound* probe.

Reuses the previously physical-verified single 16B KW0 stamp and the same
16-token K/V sampling mask. Only relocates the RSP DP_CLOCK begin/end
around the existing synchronous initial DMAIn (128B K, 256B V) or final
DMAOut (512B K, 256B V). The existing CPU mailbox/telemetry DMA is reused
after the measured call. Does NOT observe DMA bus edges or async bank
inbound transfers, so its wall bracket is an upper bound for that call's
SP DMA service, NOT a full exclusive resource price.
"""
from __future__ import annotations

import rsp_command_stamp as cmd


def once(text:str,before:str,after:str)->str:
    return cmd.once(text,before,after)


def patch_rsp(raw:bytes, *, phase:str, null_clock:bool=False)->bytes:
    if phase not in ("input","output"):
        raise ValueError("SP DMA probe requires exactly input or output")
    s=cmd.patch_rsp(raw,null_clock=null_clock).decode("ascii")
    for label in ("KeyDot_Run","ValueDot_Run"):
        begin=(f" srl k1,a3,24\n beqz k1,.L{label}_stamp_begin_skip\n nop\n"
               + (" move fp,zero\n" if null_clock else " mfc0 fp,COP0_DP_CLOCK\n")
               + f".L{label}_stamp_begin_skip:\n")
        end=(f" srl k1,a3,24\n beqz k1,.L{label}_stamp_end_skip\n nop\n"
             + (" move k0,zero\n" if null_clock else " mfc0 k0,COP0_DP_CLOCK\n")
             + f".L{label}_stamp_end_skip:\n")
        left,mark,rest=s.partition(label+":\n")
        if not mark:raise ValueError("missing command "+label)
        if label=="KeyDot_Run":
            body,separator,tail=rest.partition("ValueDot_Run:\n")
            if not separator:raise ValueError("second command missing")
        else:
            body,separator,tail=rest,"",""
        # Remove the original *whole-command* bracket. Keep the same
        # record/magic/telemetry-DMA machinery, and move just the clock
        # reads into one selected call, no live weight-bank overwrites.
        body=once(body," move s7,ra\n"+begin," move s7,ra\n")
        if phase=="input":
            # RSP telemetry record's end-skip branch remains at the output;
            # move only the DP_CLOCK read into a guarded post-input block.
            read_end=(" srl k1,a3,24\n"
                f" beqz k1,.L{label}_dma_input_read_end_skip\n nop\n"
                +(" move k0,zero\n" if null_clock else " mfc0 k0,COP0_DP_CLOCK\n")
                +f".L{label}_dma_input_read_end_skip:\n")
            body=once(body," jal DMAIn\n nop\n",
                      begin+" jal DMAIn\n nop\n"+read_end)
            old_clock=(" move k0,zero\n" if null_clock else " mfc0 k0,COP0_DP_CLOCK\n")
            body=once(body," jal DMAOut\n nop\n"
                      f" srl k1,a3,24\n beqz k1,.L{label}_stamp_end_skip\n nop\n"
                      +old_clock+" li t7,KW0\n",
                      " jal DMAOut\n nop\n"
                      f" srl k1,a3,24\n beqz k1,.L{label}_stamp_end_skip\n nop\n"
                      " li t7,KW0\n")
        else:
            # Keep the original final-output end branch and all stored records.
            body=once(body," jal DMAOut\n nop\n"+end[:end.index(" mfc0 ") if not null_clock else end.index(" move k0,")]
                      +(" mfc0 k0,COP0_DP_CLOCK\n" if not null_clock else " move k0,zero\n"),
                      begin+" jal DMAOut\n nop\n"+end[:end.index(" mfc0 ") if not null_clock else end.index(" move k0,")]
                      +(" mfc0 k0,COP0_DP_CLOCK\n" if not null_clock else " move k0,zero\n"))
        s=left+mark+body+separator+tail
    return s.encode("ascii")


def patch_header(raw:bytes, *, phase:str)->bytes:
    if phase not in ("input","output"):raise ValueError(phase)
    s=raw.decode("utf-8")
    if "T64RSPDMA" in s:raise ValueError("already patched DMA header")
    if s.count("T64RSPCMD,")!=3:raise ValueError("missing original RSP stamp logger")
    # The completion bounds are at existing synchronous wrapper exit, so
    # they INCLUDE CPU-facing RSP call instructions, not exclusive SP bus.
    s=s.replace("T64RSPCMD,META,",
                f"T64RSPDMA,META,phase={phase},scope=call_wall_upper_bound,")
    s=s.replace("T64RSPCMD,SAMPLE,",
                f"T64RSPDMA,SAMPLE,phase={phase},scope=call_wall_upper_bound,")
    s=s.replace("T64RSPCMD,ERROR,",
                f"T64RSPDMA,ERROR,phase={phase},")
    return s.encode("utf-8")
