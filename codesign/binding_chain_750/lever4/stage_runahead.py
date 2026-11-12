"""Fail-closed, opt-in G3 attention head lookahead, without any RSP arithmetic edits.

The two 128-position K and V commands per head and ordered scalar FP32
softmax/quantization remain untouched. All eight output and wcode slices are
already disjoint, so increasing the K lookahead needs no RDRAM scratch.
"""

DEPTHS = (2, 3, 4, 8)


def patch_pipeline(source: bytes, depth: int) -> bytes:
    if depth not in DEPTHS or type(depth) is not int:
        raise ValueError(f"unsupported head lookahead depth: {depth!r}")
    code = source.decode("utf-8")
    edits = (
        (
            "    key[0]=g3_key_submit(s,l,0);\n"
            "    if (E_NH>1) key[1]=g3_key_submit(s,l,1);\n",
            "    /* Queue K for independent heads before consuming any K result.\n"
            "     * Each K command owns raw[h*1024:(h+1)*1024] until its fence. */\n"
            "    for (unsigned ahead=0; ahead<" + str(depth) + "u; ahead++)\n"
            "        key[ahead]=g3_key_submit(s,l,ahead);\n",
        ),
        (
            "        if (h+2<E_NH) key[h+2]=g3_key_submit(s,l,h+2);\n",
            "        if (h+" + str(depth) + "u<E_NH)\n"
            "            key[h+" + str(depth) + "u]=g3_key_submit(s,l,h+" + str(depth) + "u);\n",
        ),
    )
    for old, new in edits:
        if code.count(old) != 1:
            raise ValueError("attention_pipeline.h anchor drift: " + old.strip()[:70])
        code = code.replace(old, new, 1)
    marker = "static uint16_t g3_val_first[E_NH * E_HD * 2] __attribute__((aligned(64)));\n"
    if code.count(marker) != 1:
        raise ValueError("attention_pipeline.h buffer layout drift")
    code = code.replace(marker, marker +
        "/* Head slices: K raw 1024 B, V half 256 B, wcodes 512 B. */\n"
        "_Static_assert(E_NH==8 && E_CTX==256 && E_HD==64, \"head runahead ABI\");\n"
        "_Static_assert((E_CTX*4u)%64u==0 && (E_HD*2u)%64u==0, \"DMA/cache slice alignment\");\n"
        "_Static_assert(__alignof__(e_state)>=64 &&\n"
        "               __builtin_offsetof(e_state,wcodes)%64u==0, \"wcode head cache-line ownership\");\n", 1)
    return code.encode("utf-8")
