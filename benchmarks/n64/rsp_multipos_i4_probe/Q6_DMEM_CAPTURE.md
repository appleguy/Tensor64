# Q6 raw DMEM capture contract

This diagnostic trace ROM exports each saved 0xDA0-byte RSP DMEM state after a
completed eight-group sequence. It does not time the sequence. The trace ROM
identity from the host build for this contract is:

- ROM: `benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6_value_trace.z64`
- SHA-256: `19395aa324c9b92d654888f9c076b637c0cf7bb9b21f84af998ba528519bbfeb`
- Input manifest: `benchmarks/n64/rsp_multipos_i4_probe/q6_dmem_input_manifest.json`
- Input manifest SHA-256: `f787c541b16af3ad99f1391f694a901cfced14ac86941eb869c2f74663894adf`

The ROM's `T64MPQTRACE,START` line carries the compiled input-manifest hash.
Each `T64MPQTRACE,DMEM` line identifies `(fixture,m,schedule,repeat,group)`, a
byte offset, and up to 64 bytes as lowercase hexadecimal. The exporter and
replayer are pinned to the ROM and input-manifest SHA-256 values above. They
require the declared full run/group matrix and exact chunk order, reject
missing, extra, duplicate, reordered, malformed, or truncated records, and
write the original decoded bytes as `.dmem` files. They record and verify the
raw capture digest and byte count, ROM digest, input-manifest digest, and each
snapshot hash.

For a deterministic HOST fixture, export the raw stream without editing it:

```sh
python3 benchmarks/n64/rsp_multipos_i4_probe/export_q6_dmem_capture.py \
  <capture.log> \
  --input-manifest benchmarks/n64/rsp_multipos_i4_probe/q6_dmem_input_manifest.json \
  --rom benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6_value_trace.z64 \
  --output <new-evidence-directory> \
  --evidence-class HOST
```

Use `EMU` or `SIM` only when that is the actual source of the capture. This
tool does not prove capture provenance.

Replay the exported snapshots against the same identities:

```sh
python3 benchmarks/n64/rsp_multipos_i4_probe/replay_q6_dmem.py \
  <new-evidence-directory>/manifest.json \
  --input-manifest benchmarks/n64/rsp_multipos_i4_probe/q6_dmem_input_manifest.json \
  --rom benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6_value_trace.z64 \
  --capture <capture.log>
```

This verifier does not authenticate physical acquisition for this diagnostic
ROM. Do not relabel a physical capture as HOST, EMU, or SIM to pass it through;
the exporter rejects `PHYS`, and the replay tool rejects PHYS because no
separate acquisition-verifier receipt is implemented. A manifest label alone
cannot elevate HOST, EMU, or SIM evidence to PHYS. Generated fixture success is
HOST-only and is not captured execution evidence. No physical capture is
included by this implementation.
