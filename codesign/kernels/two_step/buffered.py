"""Overlap first-pass score writeback with the next set of input tiles."""

from dataclasses import replace

import numpy as np

from dma_buffer import Layout, transfer, wait
from . import kernel


def program(where, loop):
    """Keep the 512-byte score and 32-byte flag layout, including partial launches."""
    scores_bytes = where["flags"] - where["scores"]
    flags_bytes = where["command"] - where["flags"]
    outputs = Layout.place(0, scores_bytes // 2, start=where["scores"], limit=where["flags"])
    upper = outputs.output[1]
    stride = outputs.output_bytes
    return kernel.program(
        where, loop,
        output_setup=f"\n    addiu s7, zero, {upper:#x}",
        tile_start=f"""    move t0, zero
    beq s3, s7, scan_overlap
    addiu t5, zero, {where['bias']:#x}
{wait('tile')}
scan_tile_ready:""",
        output_flush=f"""    bnez s7, scan_all_scores
    addiu s3, zero, {upper:#x}
{transfer('write', 's3', 's1', stride + flags_bytes)}
    b last
    nop
scan_all_scores:
    addiu s3, zero, {where['scores']:#x}
{transfer('write', 's3', 's1', scores_bytes + flags_bytes)}""",
        # At the output slot boundary, let the prefetched first tile finish.
        # Start writeback and resume at the next prefetch, bypassing the wait.
        output_tail=f"""scan_overlap:
{wait('scan_wait_input')}
{transfer('write', 's6', 's1', stride)}
    addiu s1, s1, {stride}
    b scan_tile_ready
    move s7, zero
""",
    )


def fixture(where, code, *, blocks=16, seed=1, threshold=0, **kwargs):
    """Check the whole output span, including both halves of a tail flag word."""
    case = kernel.test_program(where, code, seed=seed, blocks=blocks, threshold=threshold, **kwargs)
    place, address, scores = case.outputs[0]
    flags = np.packbits((np.frombuffer(scores, dtype=">i2") >= threshold).reshape(-1, 16),
                        axis=1, bitorder="little")[:, ::-1].tobytes()
    dmem = bytearray(case.dmem)
    size = where["command"] - where["scores"]
    initial = np.random.default_rng(seed + 177).bytes(size)
    dmem[where["scores"]:where["command"]] = initial
    expected = bytearray(initial)
    flag_offset = where["flags"] - where["scores"]
    expected[:len(scores)] = scores
    expected[flag_offset:flag_offset + len(flags)] = flags
    return replace(case, dmem=bytes(dmem), outputs=[(place, address, bytes(expected))])
