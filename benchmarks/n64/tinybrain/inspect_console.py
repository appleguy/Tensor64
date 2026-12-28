"""Read the actual TinyBrain ELF, linker map and Ares logs. No console I/O."""
import argparse
import json
from pathlib import Path
import re
import subprocess

ROW, BAND, SECTOR = 22560, 104448, 512
# Eight MiB with the SDK's top 64 KiB excluded. This is a ceiling, not a peak.
LIMIT = 0x807f0000


def inspect(folder, target, toolchain, boot):
    stem = folder / "build" / target
    elf = stem.with_suffix(".elf")
    img = folder / (target + ".z64")
    tool = toolchain / "bin" / "mips64-elf-nm"
    names = subprocess.check_output([tool, "-S", "-n", elf], text=True)
    symbols = {}
    for line in names.splitlines():
        row = line.split()
        if len(row) < 3 or row[-1] not in {
                "keys", "values", "scores", "tile", "suffix", "lengths", "starts",
                "buffer", "disk", "__bss_start", "__bss_end", "end"}:
            continue
        symbols[row[-1]] = {"start": int(row[0], 16),
                            "bytes": int(row[1], 16) if len(row) == 4 else 0}
    start = symbols["__bss_start"]["start"]
    end = symbols["end"]["start"]
    if symbols["__bss_end"]["start"] != end:
        raise ValueError("expected contiguous BSS/heap boundary")
    mapping = stem.with_suffix(".map").read_text()
    sections = {n: (int(a, 16), int(s, 16)) for n, a, s in re.findall(
        r"^\.(s?bss)\s+(0x\w+)\s+(0x\w+)", mapping, re.M)}
    pad = sum(int(n, 16) for a, n in re.findall(
        r"^\s*\*fill\*\s+(0x\w+)\s+(0x\w+)", mapping, re.M)
        if start <= int(a, 16) < end)
    gap = end - start - sum(s for a, s in sections.values())
    if gap < 0 or sections["bss"][0] + sections["bss"][1] != end:
        raise ValueError("unexpected sections")
    receipt = (folder / boot).read_text()
    marker = re.search(r"TB_HEAP,boot,base=(0x\w+),brk=(0x\w+)", receipt)
    if (not marker or int(marker[1], 16) != end or
            "TB_ROM,context=128,prompts=14/27,bytes=408867040" not in receipt):
        raise ValueError("wrong startup")
    brk = int(marker[2], 16)
    expected = dict(keys=12*4*128*64*2, values=12*4*128*64*2, scores=512,
                    tile=ROW*32, starts=4000, lengths=32000)
    if target == "headcache":
        expected["suffix"] = 30*BAND+SECTOR
        if "TB_CACHE,head=220..249,after_prompt=214..219" not in receipt:
            raise ValueError("cache marker missing")
    if any(symbols[k]["bytes"] != n for k, n in expected.items()):
        raise ValueError("linked storage mismatch")
    if ("suffix" in symbols) != (target == "headcache") or not end <= brk <= LIMIT:
        raise ValueError("wrong configuration")
    expired = symbols["tile"]["start"] + ROW
    result = dict(rom_size=img.stat().st_size,
                  rom_zhash=subprocess.check_output(["zhash", img], text=True).split()[0],
                  end=hex(end), bss_and_sbss=end-start, section_gap=gap,
                  linker_fill_in_bss=pad, symbols=symbols,
                  bss_other_including_padding=end-start-sum(v["bytes"] for v in symbols.values()),
                  boot_break=hex(brk), boot_above_end=brk-end, stack_boundary=hex(LIMIT),
                  boot_remaining=LIMIT-brk, expired_rows=[hex(expired), hex(expired+31*ROW)],
                  remaining_expired=31*ROW, boot_lines=[s for s in receipt.splitlines()
                                                     if s.startswith("TB_")])
    if "suffix" in symbols:
        result.update(expired_lease=[hex(expired), hex(expired+6*BAND+SECTOR)],
                      remaining_expired=31*ROW-6*BAND-SECTOR)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("toolchain", type=Path)
    args = parser.parse_args()
    data = {name: inspect(args.directory, name, args.toolchain, log) for name, log in
            (("tinybrain", "boot-linked.log"), ("headcache", "boot-cache.log"))}
    core = (args.directory / "core-final.log").read_text()
    steps = [int(n) for n in re.findall(r"TB_TEST,router,(\d+)/60", core)]
    if steps != list(range(1, 61)) or "TB_TEST,synthetic,PASS,line=0" not in core:
        raise ValueError("incomplete Ares control")
    data.update(synthetic_steps=len(steps), physical=False, stack_high_water=None,
                post_mount_break=None)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
