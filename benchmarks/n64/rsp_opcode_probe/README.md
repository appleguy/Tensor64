# HOST — RSP Opcode Conformance Probe (b-7bk.12.2, probe 9)

Builds a reproducible libdragon ROM (`t64_rsp_opcode_probe.z64`) that runs `VMULQ`, `VMACQ`, `VRNDP`, `VRNDN`, 20 neighboring/reserved VU function codes (`18, 22, 23, 24..28, 30, 31, 46, 47, 56..63`), and 6 known reference opcodes isolated with known `vs`, `vt`, `ACC`, and `VCO/VCC/VCE` state, paired against equal-retired-count NOP `null` controls over 7 shuffled repetitions.

Each sample captures `vd`, `ACC` high/mid/low (`VSAR` e=8,9,10), `VCO/VCC/VCE` (`CFC2`), full DMEM FNV-1a32 hash, and `CP0 Count` ticks.

## Build and offline tests

```sh
cd benchmarks/n64/rsp_opcode_probe
make host-test
make -j4 PROBE_BUILD_ID=rsp-opcode-v1
```

## Physical SC64 run (after review and console reservation)

```sh
python3 benchmarks/n64/rsp_opcode_probe/run_probe.py --execute --capture /Volumes/NVM/Tensor64-Private/working/rsp_opcode_probe/capture.log
python3 benchmarks/n64/rsp_opcode_probe/verify_capture.py \
  --log /Volumes/NVM/Tensor64-Private/working/rsp_opcode_probe/capture.log \
  --case-list benchmarks/n64/rsp_opcode_probe/build/case_list.json \
  --build-receipt benchmarks/n64/rsp_opcode_probe/build_receipt.host.json
```
