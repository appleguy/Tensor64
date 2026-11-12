"""Opt-in exact RSP ValueDot 256-token accumulation, with fail-closed anchors.

Original: two 128-token V commands produce two independent int32 vectors;
CPU unpacks both and checks/sums in int64. New: one 256-token RSP command
accumulates the same signed byte x nonnegative Q15 products in original token
order, producing one int32 vector. Maximum magnitude 256*128*32767
=1,073,709,056 < INT32_MAX, so the 32-bit modular sum is exact.
This does NOT change the FP32 attention softmax or Q/K/V numeric contract.
"""

def _once(src: str, before: str, after: str, what: str) -> str:
    n = src.count(before)
    if n != 1:
        raise ValueError(f"vsum source drift at {what}: expected 1, got {n}")
    return src.replace(before, after, 1)


def patch_rsp(blob: bytes) -> bytes:
    s = blob.decode("ascii")
    # The old KA holds only 256 B. 256-token wcodes require 512 B, so
    # repartition the unchanged 4KiB DMEM, NOT just raise DMA length.
    for name, before, after in (
        ("first bank", "#define KW0 (%lo(KV_STATE)+0x100)", "#define KW0 (%lo(KV_STATE)+0x200)"),
        ("second bank", "#define KW1 (%lo(KV_STATE)+0x500)", "#define KW1 (%lo(KV_STATE)+0x600)"),
        ("result bank", "#define KO (%lo(KV_STATE)+0x900)", "#define KO (%lo(KV_STATE)+0xA00)"),
        ("saved state", "KV_STATE: .ds.b 0xB00", "KV_STATE: .ds.b 0xC00"),
    ):
        s = _once(s, before, after, name)
    s = _once(s, "ValueDot_Run:\n move s5,a0\n move s2,a2\n move s7,ra\n li s6,8\n",
              "ValueDot_Run:\n move s5,a0\n move s2,a2\n move s7,ra\n li s6,16  # entire 256-token context\n",
              "V chunk count")
    s = _once(s, "ValueDot_Run:\n move s5,a0\n move s2,a2\n move s7,ra\n li s6,16  # entire 256-token context\n ctc2 zero,COP2_CTRL_VCO\n move s0,a1\n li s4,KA\n li t0,255\n",
              "ValueDot_Run:\n move s5,a0\n move s2,a2\n move s7,ra\n li s6,16  # entire 256-token context\n ctc2 zero,COP2_CTRL_VCO\n move s0,a1\n li s4,KA\n li t0,511  # all 256 int16 weights fit in expanded KA\n",
              "V activation DMA")
    s = _once(s, " li t0,8\n subu t0,t0,s6\n sll t0,5\n addiu t0,KA\n",
              " li t0,16\n subu t0,t0,s6\n sll t0,5\n addiu t0,KA\n",
              "V activation offset")
    # RSP K still emits its two original 128-position raw blocks; no change
    # to K math, KeyDot scalar order, or any FPU operation.
    return s.encode("ascii")


def patch_pipeline(blob: bytes) -> bytes:
    s = blob.decode("ascii")
    s = _once(s,
        "static uint16_t g3_val_first[E_NH * E_HD * 2] __attribute__((aligned(64)));\n",
        "static uint16_t g3_val_first[E_NH * E_HD * 2] __attribute__((aligned(64)));\n"
        "/* Signed V [-128,127], nonnegative W [0,32767]. Even a 256-token\n"
        " * extremum fits one int32 result, so single-pass V accumulation is exact. */\n"
        "_Static_assert(E_CTX == 256 && E_HD == 64, \"vsum G3 ABI\");\n"
        "_Static_assert(32767ULL * 128ULL * E_CTX <= INT32_MAX, \"V dot fits int32\");\n",
        "bound assertion")
    s = _once(s,
        """        for (unsigned half=0; half<2; half++)
            rspq_write(kv_overlay, 1, w7_phys24(s->vc[l][h/4]+half*128*E_HD),
                       w7_phys24(s->wcodes+h*E_CTX+half*128),
                       w7_phys24((half?g3_val_second:g3_val_first)+h*E_HD*2), 128);""",
        """        rspq_write(kv_overlay, 1, w7_phys24(s->vc[l][h/4]),
                   w7_phys24(s->wcodes+h*E_CTX),
                   w7_phys24(g3_val_first+h*E_HD*2), E_CTX);""",
        "V producer")
    s = _once(s,
        """    G3SA_B(G3SA_VUNPACK) kernel_cache_inv(g3_val_first,sizeof g3_val_first);
    kernel_cache_inv(g3_val_second,sizeof g3_val_second);
    for (unsigned h=0; h<E_NH; h++) {
        int32_t second[E_HD];
        unpack_dots(g3_val_first+h*E_HD*2,E_HD,s->vdots+h*E_HD);
        unpack_dots(g3_val_second+h*E_HD*2,E_HD,second);
        for (unsigned d=0; d<E_HD; d++) {
            int64_t sum=(int64_t)s->vdots[h*E_HD+d]+second[d];
            if (sum<INT32_MIN || sum>INT32_MAX) return false;
            s->vdots[h*E_HD+d]=(int32_t)sum;
        }
    } G3SA_E(G3SA_VUNPACK)""",
        """    G3SA_B(G3SA_VUNPACK) kernel_cache_inv(g3_val_first,sizeof g3_val_first);
    for (unsigned h=0; h<E_NH; h++)
        unpack_dots(g3_val_first+h*E_HD*2,E_HD,s->vdots+h*E_HD);
    G3SA_E(G3SA_VUNPACK)""",
        "V consumer")
    return s.encode("ascii")
