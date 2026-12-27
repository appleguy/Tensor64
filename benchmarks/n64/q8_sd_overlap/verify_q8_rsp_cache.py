#!/usr/bin/env python3
"""Check the linked Q8 instruction-cache comparison before a capture."""

import argparse
import json
import re
import subprocess


def cache_lines(start, size):
    return {address & 0x3FE0 for address in range(start & ~31, start + size, 32)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objdump")
    parser.add_argument("elf")
    args = parser.parse_args()
    symbols = {}
    instructions = {}
    output = subprocess.check_output([args.objdump, "-t", "-d", "-z", args.elf], text=True)
    for line in output.splitlines():
        symbol = re.match(r"^([0-9a-f]{8})\s+\S\s+F\s+\S+\s+([0-9a-f]{8})\s+(\S+)$", line)
        if symbol:
            address, size, name = symbol.groups()
            symbols[name] = (int(address, 16), int(size, 16))
            continue
        instruction = re.match(r"^([0-9a-f]{8}):\s+([0-9a-f]{8})", line)
        if instruction:
            address, opcode = instruction.groups()
            instructions[int(address, 16)] = opcode

    alias, size = symbols["rsp_consume_alias"]
    clear, clear_size = symbols["rsp_consume_clear"]
    if size != clear_size or size % 4 or alias % 32 != clear % 32:
        raise SystemExit("Reducer size or cache-line alignment differs.")
    if alias >> 28 != clear >> 28:
        raise SystemExit("Absolute jumps from the two reducers address different regions.")
    if any(instructions[alias + i] != instructions[clear + i] for i in range(0, size, 4)):
        raise SystemExit("Linked reducer instructions differ.")

    load, _ = symbols["rsp_load_data"]
    if (alias - load + 0x140) % 0x4000:
        raise SystemExit("Alias reducer does not reproduce the earlier cache color.")

    # Full helper extents also cover any branch around the normal SDK path.
    helper_names = (
        "rsp_load_data", "rsp_read_data", "__rsp_run_async", "rsp_wait",
        "disable_interrupts", "enable_interrupts", "data_cache_hit_writeback_invalidate",
        "data_cache_hit_invalidate",
    )
    clear_sets = cache_lines(clear, size)
    alias_sets = cache_lines(alias, size)
    overlaps = {}
    for name in helper_names:
        helper_sets = cache_lines(*symbols[name])
        if clear_sets & helper_sets:
            raise SystemExit(f"Disjoint reducer conflicts with {name}.")
        overlaps[name] = [hex(index) for index in sorted(alias_sets & helper_sets)]
    if not overlaps["rsp_load_data"] or not overlaps["rsp_read_data"]:
        raise SystemExit("Alias reducer misses a required SP DMA helper conflict.")

    result = {
        "alias": hex(alias),
        "clear": hex(clear),
        "stack": hex(symbols["rsp_consume"][0]) if "rsp_consume" in symbols else None,
        "same_instruction_bytes": size,
        "alias_offset_from_load": hex(alias - load),
        "helper_addresses": {name: hex(symbols[name][0]) for name in helper_names},
        "alias_helper_sets": overlaps,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
