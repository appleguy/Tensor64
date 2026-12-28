"""Phase ownership of a 128-position V8 program with the measured V6H destinations.

The eight-MiB address space here is N64 RDRAM. Cartridge SDRAM has its own
allocator. Neither an absolute RDRAM endpoint nor free DMEM is a heap size.
"""
from itertools import pairwise

ALIGN=64
TOP=0x800000
STACK=0x7f0000
HEAD=(0x600000,0x620000)
GUARD=64
PAYLOAD=128*630
LEASE=PAYLOAD+2*GUARD
# The two executable layouts intentionally alias. They never execute together.
SP4={"act0":(0x10,528),"act1":(0x230,528),"w0":(0x640,1152),"w1":(0xad0,1152),
     "out0":(0x460,64),"out1":(0x4b0,64),"const":(0xfa0,16),"config":(0xfc0,16)}
SPV={"weights":(0,2048),"activations":(0x800,512),"slices":(0xa00,256)}
SP6={"w0":(0,1664),"w1":(0x680,1664),"act0":(0xd00,288),"act1":(0xe20,288),
     "out0":(0xf40,32),"out1":(0xf60,32),"guard0":(0xf80,32),"const":(0xfa0,32),
     "config":(0xfc0,16),"guard1":(0xfd0,48)}


def disjoint(bounds,cap):
    spans=sorted((a,a+n,name) for name,(a,n) in bounds.items() if n)
    if any(n<0 or a<0 or a+n>cap for a,n in bounds.values()):
        raise ValueError("outside arena")
    for (_,hi,x),(lo,_,y) in pairwise(spans):
        if hi>lo:
            raise ValueError(f"simultaneous owners: {x}, {y}")
    return spans


def dmem(owner,*,sp_halted,dma_idle,outputs_retired):
    if not (sp_halted and dma_idle and outputs_retired):
        raise ValueError("RSP image or bank is still live")
    table={"dual_q4":SP4,"dual_q6":SP6,"value":SPV}[owner]
    spans=disjoint(table,4096)
    return dict(allocated=sum(y-x for x,y,_ in spans),spans=spans)


def value_phase(workspace):
    """After K, retire Q4 reductions, then reuse its per-row prep and slice arena.

    Three 512-byte strips plus 24 FP32 scales per row. Reduce each 256-byte
    return before reuse. Gating, attention output and the head are later phases.
    """
    space=workspace["extra"]
    rows=workspace["allocated_rows"]
    required={"act":rows*(1536+24*4),"results":256+64*4}
    if any(required[k]>space[k] for k in required) or space["pi_second"]<52224:
        raise ValueError("value inputs or results exceed their phase lease")
    return dict(rows=rows,required=required,sp=dmem("value",sp_halted=True,dma_idle=True,
                outputs_retired=True),order=["QK","value","attention","O"],
                note="Q4 and value consumers must release SP and RDRAM outputs before reuse.")


def frame_plan(head_base,loads):
    """Walk each destination lease in issue order. Guards are never payload."""
    if len(head_base)!=2:
        raise ValueError("two different head buffers required")
    banks={f"head_{i}":(a,LEASE) for i,a in enumerate(head_base)}
    disjoint(banks,STACK)
    for i,size in enumerate(loads):
        if size<=0 or size>PAYLOAD or size%8 or head_base[i%2]%64:
            raise ValueError("invalid wire span")
    return banks


def ownership(workspace,*,heap_break=None,display=(),loads=None,offline=False,upper_heap=False):
    """Size a contiguous low arena and independent guarded high spans.

    Use physical addresses. The default is a planned map, never evidence of
    a reservation in a linked ROM. A bounded low heap may own space below
    the first head. Alternatively, the heap can start after the last guard.
    """
    lo=(workspace["linked_end"]-0x80000000+63)&~63
    if not 0 < lo < HEAD[0]:
        raise ValueError("wrong linked program")
    dynamic={"program":(0,lo)}
    ptr=lo
    for name,n in workspace["extra"].items():
        if offline and name=="repack":
            continue
        n=(n+63)&~63
        if n:
            dynamic[name]=(ptr,n)
            ptr+=n
    if ptr>HEAD[0]:
        raise ValueError("workspace crossed fixed readout")
    if loads is None:
        loads=[104*630]*307+[72*630]
    banks=frame_plan(HEAD,loads)
    upper=HEAD[-1]+LEASE
    floor,cap=(upper,STACK) if upper_heap else (ptr,HEAD[0])
    if heap_break is None:
        heap_break=floor
    if not floor<=heap_break<=cap:
        raise ValueError("heap exceeds its arena")
    fixed={**dynamic,**banks,"stack":(STACK,TOP-STACK),"heap":(floor,heap_break-floor)}
    for i,(a,n) in enumerate(display):
        fixed[f"outside_heap_display_{i}"]=(a,n)
    claims=disjoint(fixed,TOP)
    return dict(evidence="planned physical addresses, no live heap measurement",
                low_end=ptr,linked_end_aligned=lo,workspace_used=ptr-lo,
                low_margin=HEAD[0]-ptr,head_bytes=2*LEASE,head_gap=HEAD[1]-HEAD[0]-LEASE,
                head_guards=4*GUARD,head_dma_bytes=sum(loads),head_bands=len(loads),
                head_starts=HEAD,exclusive_end=upper,arena_from_bss=upper-lo,
                heap_floor=floor,heap_cap=cap,heap_budget=cap-floor,heap_remaining=cap-heap_break,
                alternative_high_heap_budget=STACK-upper,
                unusable_absolute_malloc=upper>STACK-lo,claims=claims,
                dmem={k:dmem(k,sp_halted=True,dma_idle=True,outputs_retired=True)
                      for k in ("dual_q4","dual_q6")},
                fences=["Join every preceding PI. Retire CPU outputs and drain SP DMA before switching DMEM.",
                        "Claim both RDRAM spans at first use. Alternate PI into the inactive parity only.",
                        "Join final PI, SP, and CPU selector before releasing. Retain ownership for subsequent tokens."],
                condition="Heap, VI and stack must remain disjoint. Filling an arena needs actual linker or allocator support.")


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.43
