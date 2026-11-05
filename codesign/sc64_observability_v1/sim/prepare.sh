#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
corpus=/Volumes/NVM/n64-research/n64-reference/flashcarts/sc64
mkdir -p work/base/fw work/on/fw build traces
cp -R "$corpus/source/fw/rtl" work/base/fw/
cp -R "$corpus/branches/verilator-b37d687ed3456b5a692d32c39b0be1b4caf1cc97/fw/tests" work/base/fw/
cp "$corpus/source/LICENSE" work/base/LICENSE
cp -R work/base/fw/rtl work/on/fw/
cp -R work/base/fw/tests work/on/fw/
for variant in base on; do
    # Verilator cannot parse these unused slave modports. This path instantiates
    # only the unchanged controller modport; no cfg/DD/flashram slave is present.
    perl -0777 -pi -e 's/    modport (flashram|dd|cfg) \(.*?\);\r?\n//sg' "work/$variant/fw/rtl/n64/n64_reg_bus.sv"
done
cp observe.sv work/on/fw/rtl/sc64_observe.sv
# A new RTL module patch against the pinned tree. Integration is the bench adapter.
diff -u --label /dev/null --label b/fw/rtl/sc64_observe.sv /dev/null observe.sv > counters.patch || test "$?" = 1
shasum -a 256 "$corpus/source/fw/rtl/memory/memory_arbiter.sv" "$corpus/source/fw/rtl/n64/n64_pi.sv" "$corpus/source/fw/rtl/memory/memory_sdram.sv" > build/inputs.sha256
