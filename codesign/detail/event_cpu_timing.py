"""Correct the cached FP gaps in linked Ares traces using the probe 9 controls."""
import struct

CPU_PERIOD = 32000 / 3


class LinkedCode:
    def __init__(self, elf):
        self.image = elf.read_bytes()
        header = struct.unpack_from(">16sHHIIIIIHHHHHH", self.image)
        self.segments = []
        for index in range(header[10]):
            segment = struct.unpack_from(">8I", self.image, header[5] + index * header[9])
            kind, file_offset, address, _, size, *_ = segment
            if kind == 1:
                self.segments.append((address & 0x1fffffff, file_offset, size))

    def word(self, pc):
        for address, offset, size in self.segments:
            if address <= pc < address + size:
                return struct.unpack_from(">I", self.image, offset + pc - address)[0]
        raise ValueError(f"trace instruction outside linked ROM: {pc:x}")


def fp_reads(word):
    opcode, fmt = word >> 26, word >> 21 & 31
    ft, fs = word >> 16 & 31, word >> 11 & 31
    if opcode in (57, 61):
        return {ft}
    if opcode != 17:
        return set()
    if fmt in (0, 1):
        return {fs}
    if fmt in (16, 17, 20, 21):
        return {ft, fs} if word & 63 in (0, 1, 2, 3) or word & 63 >= 48 else {fs}
    return set()


def retime(trace, image, zero_ranges):
    events = [event.copy() for event in trace["events"]]
    # Each Ares instruction records its fetch and, if present, its data access.
    fetches = [i for i, event in enumerate(events) if event["op"] == "fetch"]
    zero_regs = set()
    savings = 0
    for here, next_fetch, following in zip(fetches, fetches[1:], (*fetches[2:], len(events))):
        fetch = events[here]
        word = image.word(fetch["address"])
        next_word = image.word(events[next_fetch]["address"])
        opcode, fmt = word >> 26, word >> 21 & 31
        ft, fs, fd, operation = word >> 16 & 31, word >> 11 & 31, word >> 6 & 31, word & 63
        gap = events[next_fetch]
        spent = round(sum(event["before_ps"] for event in events[here + 1:next_fetch + 1]) / CPU_PERIOD)
        clocks = 0
        if opcode in (49, 53):
            zero_regs.discard(ft)
            if opcode == 49:
                if any(start <= events[here + 1]["address"] < end for start, end in zero_ranges):
                    zero_regs.add(ft)
                clocks = int(spent == 2 and ft not in fp_reads(next_word))
        elif opcode == 57:
            clocks = int(spent == 2 and following == next_fetch + 1)
        elif opcode == 17:
            if fmt == 16 and operation in (0, 1, 2):
                zero_operand = ft in zero_regs or fs in zero_regs
                # The supplied zero ranges are fixture coefficients and
                # their paired inputs are finite.
                known_zero = zero_operand if operation == 2 else {ft, fs} <= zero_regs
                zero_regs.discard(fd)
                if known_zero:
                    zero_regs.add(fd)
                ordinary = 5 if operation == 2 else 3
                if zero_operand and spent == ordinary:
                    clocks = ordinary - 2 - int(fd in fp_reads(next_word))
            else:
                zero_regs.clear()
        correction = round(clocks * CPU_PERIOD)
        if correction <= gap["before_ps"]:
            gap["before_ps"] -= correction
            savings += correction
    return trace | {"events": events, "in_cache_ps": trace["in_cache_ps"] - savings}
