"""Packed SP returns inside one inclusive project. Addresses use CPU KSEG0."""


def returns(nm, page, width, shape, abi, *, q6_down=False):
    """Ordered SP DMA triples and logical CPU tile reads, retaining repetitions.

    No timing is implied between the two lists. The pre-launch cache operation
    covers the entire maintained interval, even on a partial final strip.
    """
    symbol = {"q4s": "q4s_raw", "strip": "strip_raw"}.get(page, "raw")
    lo, limit = nm[symbol]
    rows = shape["rows"]
    slabs = width // 256
    tiles = rows // 8
    if q6_down and (page, width, rows, shape["valid"]) != ("strip", 512, 64, 26880):
        raise ValueError("invalid Q6D return geometry")
    row_options = (104, 72) if page == "strip" and not q6_down else (64,)
    if (lo & 15 or width not in (512, 768) or
            rows not in row_options or
            slabs * tiles != shape["tiles"]):
        raise ValueError("unsupported linked return geometry")
    sp = abi[page.upper() + "_RAW_ADDR"]
    size = abi[page.upper() + "_RAW_BYTES"]
    ownership = {}
    if page == "q4s":
        # q4_strip.S groups slabs-1, seven full groups, then one last tile.
        size = abi["Q4S_RETURN_BYTES"]
        lengths = (slabs - 1,) + (slabs,) * (tiles - 1) + (1,)
        cursor, writes = lo, []
        for count in lengths:
            writes.append((sp, cursor, count * size))
            cursor += count * size
        dma = tuple(writes)
        reads = tuple((a, size) for a in range(lo, cursor, size))
        hi = cursor
    elif page == "strip":
        # packed_kernels.c reuses slab 0's bank for slab 2. strip.S starts
        # each slab in ALTERNATE_RAW and toggles the DMEM port per tile.
        stride = abi["STRIP_RETURN_STRIDE"]
        bank = 13 * stride  # STRIP_TILES slots even for the 9-tile tail
        hi = lo + 2 * bank
        if slabs != (2 if q6_down else 3) or limit != hi:
            raise ValueError("invalid strip_raw array")
        ports = (abi["STRIP_ALTERNATE_RAW_ADDR"], sp)
        dma = tuple((ports[i % 2], lo + (s % 2) * bank + i * stride, size)
                    for s in range(slabs) for i in range(tiles))
        reads = tuple((a, n) for _, a, n in dma)
        if q6_down:
            hi = lo + bank + tiles * stride
            ownership.update(
                cache_spans=((lo, lo + tiles * stride), (lo + bank, hi)),
                folds=(
                    dict(slab=0, tiles=(0, 8), ready="slab0_join"),
                    dict(slab=1, tiles=(0, 4), ready="slab1_sig1"),
                    dict(slab=1, tiles=(4, 8), ready="slab1_join"),
                ),
            )
    elif page in ("q4", "q6", "q8"):
        # project_q8 and tb_pk_project repeatedly fold the same raw slot.
        # tb_pk_project maintains 64 bytes before both Q4 and Q6.
        hi = lo + (size if page == "q8" else abi["Q4_RAW_BYTES"])
        dma = ((sp, lo, size),) * shape["tiles"]
        reads = ((lo, size),) * shape["tiles"]
    else:
        raise ValueError("unbound SP return page")
    if (hi > limit or lo < 0 or hi <= lo or
            any(a < lo or a+n > hi for _, a, n in dma)):
        raise ValueError("return outside linked scratch")
    return dict(maintained=(lo, hi), dma=dma, cpu_reads=reads,
                dma_bytes=sum(n for _, _, n in dma), cpu_read_bytes=sum(n for _, n in reads), **ownership)


# Author · Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
