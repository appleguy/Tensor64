# G3 SFT-A sparse probes: console runbook

Hardware owner only: t64-hw-sonnet. This coding lane did not contact, flash, or run the SC64. All commands below start in /Volumes/NVM/AI_Coding_Projects/Tensor64. The runner acquires the SC64 lease, verifies the existing SD bank, runs T75, collects SRAM telemetry and USB logs, then parks/releases the console.

## Frozen inputs

- **1. Clock-free attention bisect:** `codesign/tick_e2e/probe_attn_chunk/attention-bisect/g5l2/x5v6_g5l2.z64` (SHA-256 `1947ddc63f2881f3e6324e6642f82c1b53087b7a392419fe4a55f4121a5af869`). Keeps the actual argument/mailbox/result-DMA path, replaces DP-clock reads with zero values; do not use for calibration.
- **2. Fixed DP24 attention:** `codesign/tick_e2e/probe_attn_chunk/attention-fixed/g5l2/x5v6_g5l2.z64` (SHA-256 `8b45d8a3fca234f304a9b5353b8182dff2439b969d25e14c4c5c68a17ec3769f`).
- **3. Fixed FPGA PI profiler:** `codesign/tick_e2e/probe_attn_chunk/fpga-fixed/g5l2/x5v6_g5l2.z64` (SHA-256 `daae81cacb781e0d6d2d8dfbfaab4ed4e14a52d3c0bb1b05d43ab52d73e61b34`). Requires existing SC64 profiler bitstream `4d450c6e867a`; no flashing.
- Previously verified SFT-A bank: /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin. SHA-256 ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc.
- Existing bank verify ROM: /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/sd_verify_build/sd_file_verify.z64 (SHA prefix 39f63391).
- CPU oracle T75: `/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt` (128 rows, SHA prefix `b897aa01`). Passing console control ROM `e79a90fa`; old failed probe images retired (`0fc68500` attention and `0a4bfe24` FPGA). Default-off pinned control `7abd9742` has been rebuilt byte-identically at the original path.

## Hardware seat console commands

Use fresh output directories. **Run in this exact order: bisect ROM, fixed attention ROM, fixed FPGA ROM.** If bisect fails, stop: the arg/mailbox/DMA path fails even with DP-clock reads stubbed. If bisect passes but fixed attention fails, focus on DP-clock hardware behavior. Run FPGA only after the fixed attention passes. Do not flash any firmware or bitstream from this lane.

    cd /Volumes/NVM/AI_Coding_Projects/Tensor64
    python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py \
      --build codesign/tick_e2e/probe_attn_chunk/attention-bisect/g5l2 \
      --verify-rom /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/sd_verify_build/sd_file_verify.z64 \
      --bank /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin \
      --bank-sha256 ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc \
      --expected /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt \
      --output /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-bisect-b1 \
      --verify-timeout 1200 --wait-timeout 3600

    python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py \
      --build codesign/tick_e2e/probe_attn_chunk/attention-fixed/g5l2 \
      --verify-rom /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/sd_verify_build/sd_file_verify.z64 \
      --bank /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin \
      --bank-sha256 ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc \
      --expected /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt \
      --output /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-fixed-b1 \
      --verify-timeout 1200 --wait-timeout 3600

Confirm the FPGA profiler bitstream prefix 4d450c6e867a before this command.

    python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py \
      --build codesign/tick_e2e/probe_attn_chunk/fpga-fixed/g5l2 \
      --verify-rom /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/sd_verify_build/sd_file_verify.z64 \
      --bank /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin \
      --bank-sha256 ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc \
      --expected /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt \
      --output /Volumes/NVM/Tensor64-Private/working/b-7bk-fpga-fixed-b1 \
      --verify-timeout 1200 --wait-timeout 3600

## Host parser commands, after captures

For the second attention sample required by held-out calibration, **after all three ordered gate runs pass**, rerun the second console command with only `--output` changed to `/Volumes/NVM/Tensor64-Private/working/b-7bk-attn-fixed-b2`. Do not use zero-clock bisect results as calibration. The decoder stores T75 IDs and CRCs in SRAM `telemetry.txt` (32-KiB cap); probes emit `guest_usb.log` after the timed section. Invalid FPGA samples emit `T64PROF,SKIP` with state/reason; good `META/REC` remains capped at four windows. This separation protects T75 from log truncation. Verify the real DP_CLOCK frequency against a physical clock bridge; nominal RSP frequency alone is insufficient. The parser refuses missing T75/duplicate/ambiguous DP wrap. The
CLI now takes the retained mode-6 bridge log and matching ROM instead of a
free-form numeric frequency. It recomputes the aggregate rate against nominal
46.875 MHz CPU Count and checks the five emitted intervals, total, and DONE.
The other 75 interval pairs were not printed; this is a ratio against Count,
not an independent absolute frequency calibration. Separate run provenance
and the remaining perturbation/overlap/wall controls are still required.

    cd /Volumes/NVM/AI_Coding_Projects/Tensor64
    BRIDGE=/Volumes/NVM/Tensor64-Private/working/dp-clock-bridge-20261112
    python3 -m codesign.tick_e2e.probe_attn_chunk.parse_probe attention \
      --train /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-fixed-b1/guest_usb.log \
      --train-t75 /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-fixed-b1/telemetry.txt \
      --heldout /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-fixed-b2/guest_usb.log \
      --heldout-t75 /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-fixed-b2/telemetry.txt \
      --expected-t75 /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt \
      --clock-capture "$BRIDGE/guest_usb.log" --clock-rom "$BRIDGE/profiler.z64" \
      --out codesign/tick_e2e/attention_service_calibration.json

    python3 -m codesign.tick_e2e.probe_attn_chunk.parse_probe fpga \
      --capture /Volumes/NVM/Tensor64-Private/working/b-7bk-fpga-fixed-b1/guest_usb.log \
      --out codesign/tick_e2e/probe_attn_chunk/fpga-timeline.json

Each leg must include its own completed SRAM T75 dump: ordered indexed CRC
rows and an observed matching `G3_SUSTAINED_DONE`. The fit refuses duplicate
ordered (token, kind, delta) vectors even when USB payload framing, line order,
or the raw timestamp origin changes. It also refuses reuse of the same SRAM
telemetry bytes. The v2 candidate records hashes of both USB logs, their
canonical timing vectors, and both SRAM dumps. Different hashes do not prove
that the inputs came from independent physical runs; retain original capture
receipts tied to each ROM/run and the clock bridge.

Calibration JSON preserves existing isolated arms and adds the separately labeled rsp_attention_chunk_in_situ candidate with an affine fit and held-out MAE. Do not enable Tick prices from it until the plain/null-bracket/instrumented/null-bracket/plain perturbation sequence, <=1% wall difference, separate SP DMA overlap bounds, clock bridge, complete windows, 255/255 guards and physical 128/128 CRC checks pass. This first probe measures RSP body clocks, not exact exclusive RSP usage or last-BUSY/first-IDLE DMA bounds. FPGA zero-window groups may mean no PI overlapped the selected stage and are labeled as such.

## Local no-hardware commands

    python3 -m unittest -v codesign.tick_e2e.probe_attn_chunk.test_probe
    python3 benchmarks/n64/g3_champ16k_runtime_v1/test_sustained_staging.py
    cmp codesign/tick_e2e/probe_attn_chunk/control-before-probes/g5l2/x5v6_g5l2.z64 codesign/tick_e2e/probe_attn_chunk/control/g5l2/x5v6_g5l2.z64
    cmp codesign/tick_e2e/probe_attn_chunk/attention-bisect-host-t75.txt /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
    cmp codesign/tick_e2e/probe_attn_chunk/attention-fixed-host-t75.txt /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
    cmp codesign/tick_e2e/probe_attn_chunk/fpga-fixed-host-t75.txt /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
    shasum -a 256 codesign/tick_e2e/probe_attn_chunk/{attention-bisect,attention-fixed,fpga-fixed}/g5l2/x5v6_g5l2.z64

The pinned identity test uses the local pin-source-sha/git wrapper to pin only the historical eight-character Git revision stamp (3491a003). It does not change the generated decoder, model inputs, output SHA, or normal console probe builds. Do not use the stamp wrapper for physical production labeling.
