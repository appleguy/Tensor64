"""CPU trailer reads from the same live RDRAM packet as the SP weight tiles."""


def packet_scales(landing, page, width, shape, spans, abi):
    """Return ordered logical reads. Packet readiness and release bound the USE.

    The selected CPU fold reads the whole trailer of each tile. Do not infer
    cache misses, maintenance traffic or issue timestamps from this footprint.
    """
    base = landing.address
    stride = abi[page.upper() + "_TILE_STRIDE"]
    weight = abi[page.upper() + "_WEIGHT_BYTES"]
    lo, hi = spans["weight"]
    count = shape["tiles"]
    valid, backing = shape["valid"], shape["backing"]
    if (landing.space != "rdram" or base & 15 or landing.size != backing
            or landing.band.valid_bytes != valid or landing.band.pi_bytes != backing
            or not landing.range[0] <= base < base+backing <= landing.range[1]
            or shape["cols"] != width or shape["stride"] != stride
            or not 0 < weight == hi-lo < stride or count*stride != valid
            or valid > backing or len(shape["cpu_reads"]) != count):
        raise ValueError("invalid linked packet or trailer geometry")
    tiles, reads = [], []
    for i, (start, end) in enumerate(shape["cpu_reads"]):
        offset = i * stride
        if (type(start) is not int or type(end) is not int
                or start != offset+weight or end != offset+stride):
            raise ValueError("CPU trailer disagrees with linked tile")
        tiles.append((base+offset, weight))
        reads.append((base+start, end-start))
    return tuple(tiles), dict(cpu_reads=tuple(reads), cpu_read_bytes=sum(n for _, n in reads))


# Author · Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
