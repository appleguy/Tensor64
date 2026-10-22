"""Backward-branch loops of FUNC whose I-cache lines overlap CALLEE (VR4300 16 KiB direct-mapped, 32 B lines). ANALYTIC."""
import subprocess, re, sys
E, FUNC, CALLEE = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "lrintf"
T = "/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-"
sym = {}
for l in subprocess.run([T + "nm", "-S", E], capture_output=True, text=True).stdout.splitlines():
    p = l.split()
    if len(p) == 4: sym[p[3]] = (int(p[0], 16), int(p[1], 16))
a, n = sym[FUNC]
dis = subprocess.run([T + "objdump", "-d", f"--start-address={a:#x}", f"--stop-address={a + n:#x}", E], capture_output=True, text=True).stdout
line = lambda x: (x & 0x3FFF) >> 5
c = sym[CALLEE]; cl = {line(x) for x in range(c[0] & ~31, c[0] + c[1], 32)}
calls = [int(m.group(1), 16) for m in re.finditer(r"^([0-9a-f]+):.*\tjal\t[0-9a-f]+ <" + re.escape(CALLEE) + ">", dis, re.M)]
for m in re.finditer(r"^([0-9a-f]+):\s+[0-9a-f]+\s+(b\w*)\s+.*?([0-9a-f]{8}) <", dis, re.M):
    src, tgt = int(m.group(1), 16), int(m.group(3), 16)
    if tgt < src and any(tgt <= x <= src for x in calls):
        ll = {line(x) for x in range(tgt & ~31, src + 8, 32)}
        print(f"{FUNC} loop {tgt:#x}-{src:#x} ({(src - tgt) // 4 + 2} insns, calls {CALLEE} x{sum(tgt <= x <= src for x in calls)}) "
              f"overlap lines {sorted(hex(x) for x in ll & cl) or 'none'}")
