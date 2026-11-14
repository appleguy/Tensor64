#!/bin/bash
# Opt-in kernel artifacts only. Never flashes, runs an N64 guest, or modifies
# upstream stages; no production ROM integration or ABI promotion occurs here.
set -euo pipefail
cd "$(dirname "$0")"
N64=/Users/tech/.local/share/n64-toolchain
"$N64/bin/mips64-elf-gcc" -x assembler-with-cpp -march=mips1 -mabi=32 \
  -Wa,--fatal-warnings -I"$N64/mips64-elf/include" \
  -L"$N64/mips64-elf/lib" -nostartfiles \
  -Wl,-Trsp.ld -Wl,--gc-sections -Wl,-Map=rsp_offloads.map \
  -o rsp_offloads.elf rsp_offloads.S
"$N64/bin/mips64-elf-objcopy" -O binary -j .text rsp_offloads.elf rsp_offloads.imem
"$N64/bin/mips64-elf-objcopy" -O binary -j .data rsp_offloads.elf rsp_offloads.dmem
python3 - <<'PY'
import re,subprocess
from pathlib import Path
p=Path('.')
assert len((p/'rsp_offloads.imem').read_bytes()) == 1072
assert len((p/'rsp_offloads.dmem').read_bytes()) == 3104
text=subprocess.check_output(['/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-nm','rsp_offloads.elf'],text=True)
for symbol,offset in [('ExpertUnpack_Run',0x288),('QuantSums_Run',0x3a8)]:
    m=re.search(r'(?m)^([0-9a-f]+) \w '+symbol+r'$',text)
    assert m and int(m.group(1),16)==0xa4001000+offset,(symbol,m)
print('PASS linked production RSP image bounds + entrypoint pins')
PY
python3 build_ares_offloads.py
