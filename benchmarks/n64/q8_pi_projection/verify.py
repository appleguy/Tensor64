#!/usr/bin/env python3
"""Check the linked fixture and emulator fallback against the accepted run."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import struct

HOT = """
run_pipe rsp_load_data rsp_read_data __rsp_run_async rsp_wait
data_cache_hit_writeback data_cache_hit_invalidate data_cache_hit_writeback_invalidate
disable_interrupts enable_interrupts pipe_probe vectors inthandler get_ticks __MI_handler
__TI_handler __CART_handler __RESET_handler __display_callback rsp_interrupt timer_poll
timer_update_compare beat join_chunk.isra.0 launch_chunk.isra.0 finish_band
""".split()


def symbols(path):
    result = {
        name: (int(start, 16), int(size or "0", 16))
        for start, size, name in re.findall(
            r"^([0-9a-f]+)(?: ([0-9a-f]+))? \S (\S+)$", path.read_text(), re.M
        )
    }
    for name, region in list(result.items()):
        if ".constprop." in name:
            result.setdefault(name.split(".constprop.")[0], region)
    result["vectors"] = (0x80000000, 0x188)
    handler = result["inthandler"][0]
    result["inthandler"] = (handler, result["inthandler_end"][0] - handler)
    return result


def icache(region):
    addr, size = region
    return {a & 0x3fe0 for a in range(addr & ~31, addr + size, 32)}


def reducer_ops(path, region):
    addr, size = region
    ops = Counter()
    for pc, insn in re.findall(r"^\s*([0-9a-f]{8}):\s+[0-9a-f]{8}\s+([^\n]+)",
                               path.read_text(), re.M):
        if not addr <= int(pc, 16) < addr + size:
            continue
        op = insn.split()[0]
        if op in ("cvt.s.w", "mul.s", "add.s") or (op == "mfc0" and insn.endswith(",c0_count")):
            ops[op] += 1
    return ops


def virtual_bytes(elf, start, size):
    assert elf[:6] == b"\x7fELF\x01\x02"
    phoff = struct.unpack_from(">I", elf, 28)[0]
    entsize, count = struct.unpack_from(">HH", elf, 42)
    for i in range(count):
        kind, offset, vaddr, _, file_size = struct.unpack_from(">IIIII", elf, phoff + i * entsize)
        if kind == 1 and vaddr <= start and start + size <= vaddr + file_size:
            pos = offset + start - vaddr
            return elf[pos:pos + size]
    raise ValueError(f"no load bytes at {start:#x}")


def linked(build, base):
    sym = symbols(build / "cpu.nm")
    old = symbols(base / "cpu.nm")
    reduce = sym["run_pipe_reduce"]
    assert reduce[0] % 32 == 0
    assert all(not icache(reduce) & icache(sym[n]) for n in HOT)
    ops = reducer_ops(build / "cpu.lst", reduce)
    assert ops == reducer_ops(base / "cpu.lst", old["run_pipe_reduce"])
    assert ops == {"mul.s": 16, "cvt.s.w": 8, "add.s": 8, "mfc0": 2}
    assert sym["pipe_slots"] == old["pipe_slots"] == (0x8002f000, 0x35000)
    assert sym["pipe_logits"][1] == 250 * 128 * 4
    assert sym["__text_start"][0] == 0x80064000
    assert sum(sym["usb_buffer_align"]) <= sym["__bss_end"][0]
    assert sym["usb_buffer_align"][1] == 528
    rom = (build / "q8_pi_projection.z64").read_bytes()
    accepted = (base / "q8_pi_pipe_full_resident_test.z64").read_bytes()
    end = 0x80000 + 250 * 104448
    assert len(rom) == 0x1968000 and not any(rom[end:])
    assert rom[0x80000:end] == accepted[0x80000:end] == (base / "obj/q8_pi_pipe_full_head.bin").read_bytes()
    for marker in (b"T64STATUS1", b"T64WORK1", b"q8_pi_projection", b"q8proj27"):
        assert marker in rom[:0x80000], marker

    for section, length in (("text", 356), ("data", 8)):
        prefix = "rsp_q8_resident_" + section
        start = sym[prefix + "_start"][0]
        old_start = old[prefix + "_start"][0]
        assert sym[prefix + "_end"][0] - start == length
        assert old[prefix + "_end"][0] - old_start == length
        assert virtual_bytes((build / "projection.elf").read_bytes(), start, length) == virtual_bytes(
            (base / "obj/q8_pi_pipe_full_resident_test.elf").read_bytes(), old_start, length
        )
    print(f"ROM {len(rom)} bytes, exact accepted payload [0x80000,{end:#x}), resident IMEM/DMEM 356/8 bytes")
    print(f"Reducer cache disjoint from {len(HOT)} helpers, FP/Count opcodes {dict(ops)}")
    for name in ("__text_start", "run_pipe", "launch_chunk.isra.0", "join_chunk.isra.0",
                 "run_pipe_reduce", "pipe_global_winner", "pipe_slots", "pipe_logits",
                 "widened", "sums", "usb_buffer_align", "__bss_start", "__bss_end",
                 "rsp_q8_resident_text_start", "rsp_q8_resident_data_start",
                 "projection_choose", "projection_post", "projection_state", "projection_ring"):
        start, size = sym[name]
        print(f"{name:30} {start:#010x}+{size:#x}")


def rows(path):
    result = defaultdict(list)
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith(("Q8PIPE,", "PROJ,", "Q8,END,")):
            prefix, kind, *fields = line.split(",")
            result[(prefix, kind)].append(dict(field.split("=", 1) for field in fields))
    return result


def for_pass(data, kind, arm):
    return [row for row in data["Q8PIPE", kind] if row.get("pass") == str(arm)]


def fallback(path, base_path, host):
    data, base = rows(path), rows(base_path)
    assert data["Q8", "END"] == [{"pass": "1", "errors": "0"}]
    assert data["Q8PIPE", "END"] == [{"pass": "1", "errors": "0"}]
    assert data["PROJ", "END"] == [{"mode": "fallback", "cases": "0", "errors": "0"}]
    assert data["PROJ", "UNSUPPORTED"] == [{"reason": "host_fixture" if host else "sc64_signature"}]
    assert data["PROJ", "PLAN"] == [{
        "arms": "a0/b1/b2/a3", "start_slot": "19", "jobs": "63", "stages": "45/18", "post": "8"
    }]
    assert data["Q8PIPE", "TILE_PLAN"][0]["order"] == "adjusted/adjusted/adjusted/adjusted"
    if host:
        assert data["PROJ", "HOST_PLAN"] == [{"prime": "19", "cross": "63", "post": "8", "ok": "1"}]

    for arm in range(4):
        expected = {
            "BAND": (250, "band slot chunks first_part winner"),
            "TILE": (250, "band launches reads early fill drain"),
            "CHUNK": (446, "band part order offset bytes"),
            "PROBE": (196, "band tile"),
        }
        for kind, (count, keys) in expected.items():
            match = lambda log, i: [tuple(r[k] for k in keys.split()) for r in for_pass(log, kind, i)]
            assert len(for_pass(data, kind, arm)) == count
            assert match(data, arm) == match(base, 1), (path, arm, kind)
        assert for_pass(data, "CHECK", arm) == [
            {"pass": str(arm), "mode": "adjusted", "bytes": "0", "logit_bits": "0"}
        ]
        winner, = for_pass(data, "GLOBAL", arm)
        assert (winner["winner"], winner["value_bits"]) == ("15", "0x42c975fc")
        assert for_pass(data, "GLOBAL_CHECK", arm) == [{"pass": str(arm), "ties": "125", "ok": "1"}]
        if not host:
            case, = for_pass(data, "CASE", arm)
            act, = for_pass(data, "ACT", arm)
            assert case["ok"] == "1" and case["mode"] == "adjusted"
            assert act["preload"] == act["writeback"] == "1536"
    print(f"{path.name}: 4 adjusted resident sweeps, 1784 PI pieces, 784 probes, 128000 exact logits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("accepted", type=Path)
    parser.add_argument("--ares", action="store_true")
    args = parser.parse_args()
    linked(args.build, args.accepted)
    fallback(args.build / "host.log", args.accepted / "host-full-resident.log", True)
    if args.ares:
        fallback(args.build / "ares-final.log", args.accepted / "ares-final.log", False)


if __name__ == "__main__":
    main()
