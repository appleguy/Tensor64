"""SP DMA ping-pong buffering for 8-byte-aligned, fixed-size blocks.

Reserve separate DMEM slots for input and output. Prime the first read, then
queue the next read and the preceding write while computing the current block.
The SP has one active and one pending transfer. Drain them before rotating the
slots. The caller pads tails or handles them in its arithmetic and supplies any
persistent DMEM preceding the slots or following the budget limit.
"""

from dataclasses import dataclass


def _size(number):
    if not 0 < number <= 4096 or number % 8:
        raise ValueError("a DMA block must be 8 to 4096 bytes and 8-byte aligned")


@dataclass(frozen=True)
class Layout:
    input: tuple[int, int]
    output: tuple[int, int]
    end: int
    input_bytes: int
    output_bytes: int

    @classmethod
    def place(cls, input_bytes, output_bytes, *, start=0, limit=0xff0, alignment=16):
        """Allocate slots between start and limit in DMEM. A zero size disables a pair."""
        if alignment < 8 or alignment & (alignment - 1) or not 0 <= start <= limit <= 4096:
            raise ValueError("invalid DMEM bounds or slot alignment")
        cursor = start

        def pair(size):
            nonlocal cursor
            if not size:
                return (0, 0)
            _size(size)
            first = (cursor + alignment - 1) & -alignment
            second = (first + size + alignment - 1) & -alignment
            cursor = second + size
            if cursor > limit:
                raise ValueError(f"DMA slots end at {cursor:#x}, above DMEM limit {limit:#x}")
            return first, second

        inputs, outputs = pair(input_bytes), pair(output_bytes)
        return cls(inputs, outputs, cursor, input_bytes, output_bytes)


def transfer(direction, sp, dram, size, scratch="t9"):
    """Enqueue one transfer. Its caller ensures there is a free queue entry."""
    _size(size)
    if direction not in ("read", "write"):
        raise ValueError("DMA direction must be read or write")
    return f"""    mtc0 {sp}, COP0_DMA_SPADDR
    mtc0 {dram}, COP0_DMA_RAMADDR
    addiu {scratch}, zero, {size - 1}
    mtc0 {scratch}, COP0_DMA_{direction.upper()}"""


def wait(label, scratch="t9"):
    return f"""{label}:
    mfc0 {scratch}, COP0_DMA_BUSY
    nop
    bnez {scratch}, {label}
    nop"""


def toggle(register, slots):
    return f"    xori {register}, {register}, {slots[0] ^ slots[1]}"


@dataclass(frozen=True)
class Registers:
    """The caller loads the RDRAM pointers and an unsigned block count."""
    source: str = "s0"
    destination: str = "s1"
    remaining: str = "s2"
    current_input: str = "s3"
    current_output: str = "s6"
    inactive: str = "s7"
    have_previous: str = "fp"
    scratch: str = "v0"


def stream(layout, compute, *, source_stride=None, destination_stride=None,
           registers=Registers(), prefix="dma"):
    """Wrap fall-through assembly that reads current_input and writes current_output.

    Compute may inspect remaining for the last block. It preserves the other
    stream registers except scratch and inactive. The stream starts at the
    first block and falls through once all RDRAM output has arrived.
    """
    r = registers
    read, write = layout.input_bytes, layout.output_bytes
    stride_in = read if source_stride is None else source_stride
    stride_out = write if destination_stride is None else destination_stride
    for size, stride in ((read, stride_in), (write, stride_out)):
        _size(size)
        if not size <= stride <= 32760 or stride % 8:
            raise ValueError("DMA stride must be aligned, at least one block, and fit addiu")
    if len(set(vars(r).values())) != len(vars(r)) or "zero" in vars(r).values():
        raise ValueError("stream registers must be distinct and writable")
    i_mask = layout.input[0] ^ layout.input[1]
    o_mask = layout.output[0] ^ layout.output[1]
    return f"""    beqz {r.remaining}, {prefix}_done
    addiu {r.current_input}, zero, {layout.input[0]}
    addiu {r.current_output}, zero, {layout.output[0]}
    move {r.have_previous}, zero
{transfer('read', r.current_input, r.source, read, r.scratch)}
    addiu {r.source}, {r.source}, {stride_in}
{wait(prefix + '_drain', r.scratch)}
    addiu {r.scratch}, {r.remaining}, -1
    beqz {r.scratch}, {prefix}_previous
    xori {r.inactive}, {r.current_input}, {i_mask}
{transfer('read', r.inactive, r.source, read, r.scratch)}
    addiu {r.source}, {r.source}, {stride_in}
{prefix}_previous:
    beqz {r.have_previous}, {prefix}_compute
    xori {r.inactive}, {r.current_output}, {o_mask}
{transfer('write', r.inactive, r.destination, write, r.scratch)}
    addiu {r.destination}, {r.destination}, {stride_out}
{prefix}_compute:
{compute}
    addiu {r.remaining}, {r.remaining}, -1
    beqz {r.remaining}, {prefix}_flush
    addiu {r.have_previous}, zero, 1
{toggle(r.current_input, layout.input)}
    b {prefix}_drain
{toggle(r.current_output, layout.output)}
{wait(prefix + '_flush', r.scratch)}
{transfer('write', r.current_output, r.destination, write, r.scratch)}
{wait(prefix + '_finish', r.scratch)}
{prefix}_done:"""
