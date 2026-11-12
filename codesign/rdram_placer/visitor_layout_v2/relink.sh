#!/usr/bin/env bash
# Reproduce the two *already measured* visitor ROMs with solver-linked assertions.
# No console, emulator, flash, USB or SD operation. Scratch stays under /Volumes/NVM.
set -euo pipefail
if [[ $# != 3 || ( "$1" != baseline && "$1" != solved ) ]]; then
  echo "usage: $0 {baseline|solved} VERIFIED_SOURCE_BUILD NEW_SCRATCH_OUTPUT" >&2
  exit 2
fi
arm=$1 src=$2 dst=$3
here=$(cd "$(dirname "$0")" && pwd)
if [[ -e "$dst" ]]; then echo "output already exists: $dst" >&2; exit 2; fi
python3 - "$here/plan.json" "$src/build_identity.json" "$arm" <<'PY'
import json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text())
i=json.loads(Path(sys.argv[2]).read_text())
a=p[sys.argv[3]]
if (a['rom_sha256']!=i['rom_sha256'] or a['elf_sha256']!=i['elf_sha256']):
    raise SystemExit("wrong physical source ROM for solver plan")
PY
mkdir -p "$dst"
cp -cR "$src/source" "$dst/source"
cp -cR "$src/build" "$dst/build"
mk=$dst/source/benchmarks/n64/e2e_decoder_v1/Makefile
printf '\n# Source-bound HiGHS static placement assertion.\nLDFLAGS += -T %s/%s_assert.ld\n' "$here" "$arm" >> "$mk"
if [[ "$arm" == solved ]]; then
  touch "$dst/build/obj/visitor_cart_pi.o"
else
  touch "$dst/build/obj/visitor_tokenizer.o"
fi
export N64_INST=/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export PATH="$N64_INST/bin:$PATH"
(
cd "$dst/build"
make -f "$mk" -j4 "PROJECT_ROOT=$dst/source" BUILD_DIR=obj \
  ROM_BUILD_ID=t64rom1:g3-visitor-demo-synthetic-v1 \
  X5V6_F=704 X5V6_G=5 X5V6_R=2 X5V6_ENGRAM_REAL=1 \
  X5V6_MOE_E=10 X5V6_MOE_EXPERT=640 X5V6_MOE_ROUTER_GEMV=0 \
  X5V6_SD_BRAM=0 X5V6_RDRAM_LIMIT=8357228 X5V6_OPT= \
  X5V6_A2=1 X5V6_TEXT_PAD=22528 X5V6_PI_FAST=1 \
  X5V6_CTX=256 X5V6_VOCAB=16384 all
) > "$dst/rebuild.log" 2>&1 || { tail -35 "$dst/rebuild.log"; exit 1; }
repo=$(cd "$here/../../.." && pwd)
python3 - "$dst/build/e2e_decoder_v1.z64" "$repo/benchmarks/n64/patch_telemetry_rom_header.py" <<'PY'
from pathlib import Path
import subprocess,sys
rom=Path(sys.argv[1])
raw=rom.read_bytes()
if raw[:4]==bytes.fromhex("80371240"):
    subprocess.run([sys.executable,sys.argv[2],str(rom)],check=True)
    b=bytearray(rom.read_bytes()); b[:4]=bytes.fromhex("801f0705");rom.write_bytes(b)
elif raw[:4]!=bytes.fromhex("801f0705") or raw[0x3b:0x3e]!=b'NZL':
    raise SystemExit("unexpected visitor header; refuse to rewrite")
PY
python3 - "$here/plan.json" "$dst" "$arm" "$N64_INST/bin/mips64-elf-nm" <<'PY'
import hashlib,json,subprocess,sys,re
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text())[sys.argv[3]]
out=Path(sys.argv[2]);nm=sys.argv[4]
rom=out/'build/e2e_decoder_v1.z64'
elf=out/'build/obj/e2e_decoder_v1.elf'
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
bss=subprocess.check_output([nm,'-n',str(elf)],text=True)
end=int(re.search(r'^([0-9a-f]+) B __bss_end$',bss,re.M).group(1),16)
if (sha(rom)!=p['rom_sha256'] or sha(elf)!=p['elf_sha256'] or
    end!=p['linker_prefix_end']):
    raise SystemExit("source-bound rebuild changed; reject")
print("MATCHED-PHYSICAL-ARTIFACT",sys.argv[3],"ROM",sha(rom),"ELF",sha(elf),
      "STATIC_END",hex(end))
PY
