"""Opt-in K-dot 2x512B -> 1x1024B SP DMA per adjacent subchunk pair.

The 16 original K compute chunks, their FP/integer vector operations, and
their 512B output remain in byte-for-byte source order. KW0/KW1 already each
hold 1KiB; no new RDRAM or DMEM allocation. This changes scheduling only,
not the packed key layout or attention numeric ABI. Incompatible with the
separate fused-halves experiment until their DMEM state ABIs are combined.
"""


def _once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(f"K bank 1024 source drift: {label} count={count}")
    return source.replace(old, new, 1)


def patch_rsp(blob: bytes) -> bytes:
    src = blob.decode("ascii")
    src = _once(
        src,
        "KeyDot_Run:\n move s5,a0\n move s2,a2\n move s7,ra\n li s6,16\n",
        "KeyDot_Run:\n move s5,a0\n move s2,a2\n move s7,ra\n li s6,8  # eight 1KiB banks; two unchanged 512B subchunks per bank\n",
        "key bank count",
    )
    src = _once(
        src,
        """ move s0,s5
 li s4,KW0
 li t0,511
 move t1,zero
 jal DMAInAsync
 nop
 addiu s5,512
 li s3,KW0
 li s1,KW1
.Lk_chunk:""",
        """ move s0,s5
 li s4,KW0
 li t0,1023
 move t1,zero
 jal DMAInAsync
 nop
 addiu s5,1024
 li s3,KW0
 li s1,KW1
.Lk_chunk:""",
        "first 1KiB bank",
    )
    src = _once(
        src,
        """ move s0,s5
 move s4,s1
 li t0,511
 move t1,zero
 jal DMAInAsync
 nop
 addiu s5,512
.Lk_no_prefetch:
 move t8,s3
 li t9,16
 subu t9,t9,s6
 sll t9,5
 addiu t9,KO
 lpv $v00,0,0,t8""",
        """ move s0,s5
 move s4,s1
 li t0,1023
 move t1,zero
 jal DMAInAsync
 nop
 addiu s5,1024
.Lk_no_prefetch:
 move t8,s3
 li t9,8
 subu t9,t9,s6
 sll t9,6
 addiu t9,KO
 move k0,zero
.Lk_subchunk:
 lpv $v00,0,0,t8""",
        "prefetch and pair start",
    )
    src = _once(
        src,
        """ sqv $v29,0,0,t9
 nop
 sqv $v30,0,16,t9
 move t0,s3
 move s3,s1
 move s1,t0
 addiu s6,-1
 bnez s6,.Lk_chunk""",
        """ sqv $v29,0,0,t9
 nop
 sqv $v30,0,16,t9
 bnez k0,.Lk_pair_done
 nop
 li k0,1
 addiu t8,t8,512
 addiu t9,t9,32
 b .Lk_subchunk
 nop
.Lk_pair_done:
 move t0,s3
 move s3,s1
 move s1,t0
 addiu s6,-1
 bnez s6,.Lk_chunk""",
        "second unchanged subchunk before bank swap",
    )
    return src.encode("ascii")
