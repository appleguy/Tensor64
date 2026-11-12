CHANGED: One guarded G3 decoder builder with two default-off flags, --g3-attn-chunk-probe and --g3-fpga-prof; live pipelined Key/Value DP24 sparse mailbox samples, SC64 mode-3 per-stage arm/freeze snapshots, USB probe records, held-out affine parser and 7 synthetic checks.
VERIFIED: Attention and profiler host SFT-A replays are both 128/128 exact (SHA-256 b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd); 7/7 probe tests pass; default-off ROM is byte-identical to its pre-change control when the original 8-byte Git revision stamp is pinned; physical guest CRCs are not yet measured.
ROMS: attention-ready/g5l2/x5v6_g5l2.z64 SHA-256 0fc6850029350d57feb150a46636251ef6aead3bb88622d010166bb2da3c2bb8; fpga-ready/g5l2/x5v6_g5l2.z64 SHA-256 0a4bfe24af8ccb2c9ee8d8106dca2179a632a01151facba26b0606eea7b1d1a5; all relative to codesign/tick_e2e/probe_attn_chunk/.
MEASURED: Attention RSP IMEM 2648/4096 B (64.6484%); DMEM 3376/4096 B (82.4219%); original physical baseline 783.774520 ms/token with PI-window 91.399%; Tick priced-domain 794.083285 ms/token; probe physical ms/clock-bridge and exclusive utilization are not yet available.
NEXT: t64-hw-sonnet performs one controlled SC64 session using RUNBOOK.md (two attention captures plus the FPGA profiler under bitstream 4d450c6e867a), then runs parse_probe.py attention/fpga with SRAM T75, USB timing and physically verified DP frequency; null-bracket/overlap/perturbation validation remains the price-adoption gate.

## Scope and safety

Beads b-7bk.8.8 and b-7bk.14. Modified only scripts/build_g3_stream_decoder_v1.py and the named probe_attn_chunk directory; unrelated uncommitted files were left untouched. No SC64 console access, flashing, SD writes, firmware changes or model servers were used. Both probe flags are off by default and fail closed if the physical guarded/sustained/T75 scheduled-attention configuration is missing. The attention probe is rejected if attention is fused or the live pipeline is disabled. Sampling uses the fourth existing 16-byte RSP command argument, two 16-byte RSP scratch transfers per selected token, and no additional DMEM buffer. The profiler arms around one short, real decoder stage for every even token, leaves odd tokens unarmed, and reads at most 4 FPGA windows after the timed section. Empty-window stages are labeled without assuming zero work.

## Local exact verification commands

From the Tensor64 repository root:

    python3 -m unittest -v codesign.tick_e2e.probe_attn_chunk.test_probe
    python3 benchmarks/n64/g3_champ16k_runtime_v1/test_sustained_staging.py
    cmp codesign/tick_e2e/probe_attn_chunk/control-before-probes/g5l2/x5v6_g5l2.z64 codesign/tick_e2e/probe_attn_chunk/control/g5l2/x5v6_g5l2.z64
    cmp codesign/tick_e2e/probe_attn_chunk/attention-ready-host-t75.txt /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
    cmp codesign/tick_e2e/probe_attn_chunk/fpga-ready-host-t75.txt /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
    shasum -a 256 codesign/tick_e2e/probe_attn_chunk/{attention-ready,fpga-ready}/g5l2/x5v6_g5l2.z64

Default-off byte identity is verified with the pre-change Git provenance stamp 3491a003 via the local pin-source-sha/git shim; unpinned builds from a different Git HEAD naturally vary by exactly those eight ASCII provenance bytes. Do not use the shim for production firmware.

## Hardware run command and parser command

Full literal commands, bank SHA, ROM SHA, verified SD ROM, capture paths, and required null-bracket caveats are in codesign/tick_e2e/probe_attn_chunk/RUNBOOK.md. The hardware owner runs this executable via sc64_session, with the exact absolute inputs and outputs given there:

    python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py --build codesign/tick_e2e/probe_attn_chunk/attention-ready/g5l2 --verify-rom /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/sd_verify_build/sd_file_verify.z64 --bank /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin --bank-sha256 ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc --expected /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt --output /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-a1 --verify-timeout 1200 --wait-timeout 3600

The second attention run uses output b-7bk-attn-a2. The FPGA run changes only --build to fpga-ready/g5l2 and --output to b-7bk-fpga-a1, with the correct SC64 profiler bitstream already installed. Neither action has been executed by this coding lane.

    python3 codesign/tick_e2e/probe_attn_chunk/parse_probe.py attention --train /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-a1/guest_usb.log --train-t75 /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-a1/telemetry.txt --heldout /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-a2/guest_usb.log --heldout-t75 /Volumes/NVM/Tensor64-Private/working/b-7bk-attn-a2/telemetry.txt --expected-t75 /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt --dp-clock-hz VERIFIED_DP_CLOCK_HZ --out codesign/tick_e2e/attention_service_calibration.json
    python3 codesign/tick_e2e/probe_attn_chunk/parse_probe.py fpga --capture /Volumes/NVM/Tensor64-Private/working/b-7bk-fpga-a1/guest_usb.log --out codesign/tick_e2e/probe_attn_chunk/fpga-timeline.json

VERIFIED_DP_CLOCK_HZ is a placeholder that must be replaced with a physically validated clock frequency. Probe records go to USB, full T75 CRCs remain in the original 32-KiB SRAM telemetry buffer. The parser merges an explicitly provisional in-situ chunk candidate while retaining existing attention calibration arms. Existing PI/SP DMA measurements remain separate; no resource occupancy or performance improvement is asserted from host tests. The DP sample records the compute body only: last-BUSY/first-IDLE SP-DMA bounds, null-bracket timestamp self-cost, source placement perturbation and physical RDRAM guard acceptance are still required before feeding these values into Tick.
