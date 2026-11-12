# G3 SFT-A sparse probes: console runbook

Hardware owner only: t64-hw-sonnet. This coding lane did not contact, flash, or run the SC64. All commands below start in /Volumes/NVM/AI_Coding_Projects/Tensor64. The runner acquires the SC64 lease, verifies the existing SD bank, runs T75, collects SRAM telemetry and USB logs, then parks/releases the console.

## Frozen inputs

- Attention ROM: codesign/tick_e2e/probe_attn_chunk/attention-ready/g5l2/x5v6_g5l2.z64 (SHA-256 0fc6850029350d57feb150a46636251ef6aead3bb88622d010166bb2da3c2bb8).
- FPGA ROM: codesign/tick_e2e/probe_attn_chunk/fpga-ready/g5l2/x5v6_g5l2.z64 (SHA-256 0a4bfe24af8ccb2c9ee8d8106dca2179a632a01151facba26b0606eea7b1d1a5). Requires SC64 profiler bitstream 4d450c6e867a installed and confirmed.
- Previously verified SFT-A bank: /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin. SHA-256 ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc.
- Existing bank verify ROM: /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/sd_verify_build/sd_file_verify.z64 (SHA prefix 39f63391).
- CPU oracle T75: /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt. Historical physical control ROM has SHA prefix e79a90fa. New default-off unmodified control has SHA prefix 7abd9742 when its original Git provenance stamp is pinned.

## Hardware seat console commands

Use fresh output directories, no firmware/FPGA flashing from this lane. The first two commands are independent attention captures for training and held-out validation.

    cd /Volumes/NVM/AI_Coding_Projects/Tensor64
    python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py \
      --build codesign/tick_e2e/probe_attn_chunk/attention-ready/g5l2 \
      --verify-rom /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/sd_verify_build/sd_file_verify.z64 \
      --bank /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin \
      --bank-sha256 ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc \
      --expected /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt \
      --output /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-a1 \
      --verify-timeout 1200 --wait-timeout 3600

    python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py \
      --build codesign/tick_e2e/probe_attn_chunk/attention-ready/g5l2 \
      --verify-rom /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/sd_verify_build/sd_file_verify.z64 \
      --bank /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin \
      --bank-sha256 ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc \
      --expected /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt \
      --output /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-a2 \
      --verify-timeout 1200 --wait-timeout 3600

Confirm the FPGA profiler bitstream prefix 4d450c6e867a before this command.

    python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py \
      --build codesign/tick_e2e/probe_attn_chunk/fpga-ready/g5l2 \
      --verify-rom /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/sd_verify_build/sd_file_verify.z64 \
      --bank /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin \
      --bank-sha256 ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc \
      --expected /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt \
      --output /Volumes/NVM/Tensor64-Private/working/b-7bk-fpga-a1 \
      --verify-timeout 1200 --wait-timeout 3600

## Host parser commands, after captures

The decoder stores T75 IDs and CRCs in SRAM telemetry.txt with a 32-KiB cap; both probes emit sparse timing records via debugf to guest_usb.log after the timed window. This separation protects T75 from log truncation. Verify the real DP_CLOCK frequency against a physical clock bridge; nominal RSP frequency alone is insufficient. The parser refuses missing T75/duplicate/ambiguous DP wrap. Substitute a physically measured counter frequency for MEASURED_DP_HZ.

    cd /Volumes/NVM/AI_Coding_Projects/Tensor64
    MEASURED_DP_HZ=<physically_verified_rate_in_clocks_per_second>
    python3 codesign/tick_e2e/probe_attn_chunk/parse_probe.py attention \
      --train /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-a1/guest_usb.log \
      --train-t75 /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-a1/telemetry.txt \
      --heldout /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-a2/guest_usb.log \
      --heldout-t75 /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-a2/telemetry.txt \
      --expected-t75 /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt \
      --dp-clock-hz "$MEASURED_DP_HZ" \
      --out codesign/tick_e2e/attention_service_calibration.json

    python3 codesign/tick_e2e/probe_attn_chunk/parse_probe.py fpga \
      --capture /Volumes/NVM/Tensor64-Private/working/b-7bk-fpga-a1/guest_usb.log \
      --out codesign/tick_e2e/probe_attn_chunk/fpga-timeline.json

Calibration JSON preserves existing isolated arms and adds the separately labeled rsp_attention_chunk_in_situ candidate with an affine fit and held-out MAE. Do not enable Tick prices from it until the plain/null-bracket/instrumented/null-bracket/plain perturbation sequence, <=1% wall difference, separate SP DMA overlap bounds, clock bridge, complete windows, 255/255 guards and physical 128/128 CRC checks pass. This first probe measures RSP body clocks, not exact exclusive RSP usage or last-BUSY/first-IDLE DMA bounds. FPGA zero-window groups may mean no PI overlapped the selected stage and are labeled as such.

## Local no-hardware commands

    python3 -m unittest -v codesign.tick_e2e.probe_attn_chunk.test_probe
    python3 benchmarks/n64/g3_champ16k_runtime_v1/test_sustained_staging.py
    cmp codesign/tick_e2e/probe_attn_chunk/control-before-probes/g5l2/x5v6_g5l2.z64 codesign/tick_e2e/probe_attn_chunk/control/g5l2/x5v6_g5l2.z64
    cmp codesign/tick_e2e/probe_attn_chunk/attention-ready-host-t75.txt /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
    cmp codesign/tick_e2e/probe_attn_chunk/fpga-ready-host-t75.txt /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
    shasum -a 256 codesign/tick_e2e/probe_attn_chunk/{attention-ready,fpga-ready}/g5l2/x5v6_g5l2.z64

The pinned identity test uses the local pin-source-sha/git wrapper to pin only the historical eight-character Git revision stamp (3491a003). It does not change the generated decoder, model inputs, output SHA, or normal console probe builds. Do not use the stamp wrapper for physical production labeling.
