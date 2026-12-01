# SCO-180 report — N8 sustained visible-generation harness

**Evidence label: HOST synthetic harness. State: UNCLEAN.** Residuals: no current integrated candidate ROM pinned to N2/N4; no guest-side N8 emitter or physical runner adapter; no current-profile calibration receipt verified for a future run; no same-export active-quality-screen pin attached to an integrated candidate. No console, SC64, emulator, upload, lock, reset, power cycle, firmware/voltage, GPU, training, teacher scoring, or spend action was performed.

## Result

Implemented a strict receipt schema and offline parser with wrap-safe accumulation of each short uint32 CP0 Count delta into a wide total. The receipt records prompt ingest, decode start, each committed output, rejected proposals, render and VI high-water, context eviction policy/state digests, memory high-water and guards, errors, finish reason, model/tokenizer/ROM/runtime pins, calibration/profile binding, and separate host teardown/restoration evidence.

The parser excludes rejected proposals, BOS/EOS, padding, controls, and synthetic benchmark positions from successful generated-text counts. It validates UTF-8 bytes from committed token pieces, detects duplicate/missing output indices, stale run IDs/nonces, ambiguous counter intervals, stalled output, incomplete context turnover, guard/error failures, mismatched quality export/screens, and failed ROM restoration. It reports generation-only duration and full prompt-to-output duration separately, plus raw ticks, token count, and UTF-8 bytes. Nominal seconds remain labelled `nominal_unverified`; they cannot pass PHYS rate acceptance.

Added a four-arm paired comparison for sparse/dense telemetry × display on/off. It requires identical ROM/model/tokenizer, N2 schedule, N4 policy, public prompt, seed, calibration and output/eviction traces across arms; it reports instrumentation and VI/display timing deltas. Display-off arms remain diagnostic and do not qualify as visible acceptance.

## Deliverables

- `receipt.schema.json` — versioned event and host teardown receipt schema.
- `n8_receipt.py` — parser and JSON summary writer.
- `compare_arms.py` — four-arm paired analysis.
- `test_receipt.py` and `fixtures/` — synthetic wrap, rejected proposal, duplicate/missing output, stale receipt, stall, guest error, restore failure, and paired-arm streams.
- `RUN_SHEET_LEAD_NONEXECUTED.md` — exact entry pins, paired design, expected outputs, stop rules and restoration checks for the Tensor64 Lead.
- `QUALITY_EVIDENCE_CHECKLIST.md` — binds N8 receipts to the active screen for the same export.
- `README.md` — schema semantics and local offline commands.

## Inputs and dependency findings

Canonical sources were read at Tensor64 commit `36535959556f294ff1246cb8a17dab60f9d9fb89`:

| Input | SHA-256 / finding |
|---|---|
| `SPEC.md` | `bdf2cec6a949d417b4665d7e1cfe22c1c196055194945bfb5f809a4ac2fabcc3` |
| `missions/n64-runtime/slices/03-bit-exact-deployment/SPEC.md` | `2dff8aad09c4e253d8b59762f70ec4a20f5c8caa241a128780f1e3e33a0b60d0` |
| `missions/n64-runtime/slices/03-bit-exact-deployment/PROGRESS.md` | `59c9afb9699c76263ba36c384433d6f27ef7c3dd70133333bfdba20457bed5d4` — still placeholder; no current N8 integrated candidate is pinned |
| `docs/PHYSICAL_N64_BENCHMARK_LADDER.md` | `ea760f0f1d86f518f40b81b469ead3a85480f2ea9381ab939792cf852e5f3c0d` |
| `scripts/run_e2e_decoder_v1_physical.py` | `d2d3bc81c97e111d90f5a73af4ccb96d69e6e21736798da494d642a3672feb41` — established passive completion/capture contract; does not emit N8 per-token output or VI receipt events |
| `scripts/sc64_live.py` | `41bbc7439a2e0229e3c715041ddee2be82c99fe1cdcb48e1839a793271c2028a` |
| `scripts/sc64_capture.py` | `07cb42f863a782b64b092e4269f51ce065090575696b1bb46dea8f3f9fcfa675` |
| `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md` | `9b8701cf81210996de981031ba9b485c2eb18351d47d3bc2896332a878a7a84c` |
| `docs/ACTIVE_CODESIGN_EXECUTION_PLAN.md` | `b460a45b2f14d24cdcb33d193d7e0b8895412bd11fe685645749c0a2056d0be6` — records accepted calibration ID `t64:count_calibration:v1:3ff7f99a72e857d4ea29200f` and binding `t64:count_clock_binding:v1:668f638c3f3679cb18735deb`; current hardware-profile match/raw receipt still must be checked |

The saved SCO-154 report (revision `d9e34e14-a0fc-4ca6-b498-f9b9db2b0608`) describes a **HOST-BUILD** and a preregistered Count calibration ROM. It explicitly says the ROM has not been run. SCO-174/N2 and SCO-176/N4 are still in progress and had no saved report documents at this run; their complete schedule and exact context/transaction policy remain required receipt pins. The old Falcon 24-token verification artifact is historical and is not pinned against those N2/N4 deliverables. Therefore the run sheet is complete as a recipe template, but PHYS remains dependent on a current integrated ROM, the N8 guest event emitter/runner adapter, N2/N4 artifacts, profile-matched Count calibration, and the same-export active quality screen.

## Synthetic validation

Command:

```bash
cd /Volumes/NVM/Paperclip/workspaces/tensor64/novel_n8_visible_generation
python3 test_receipt.py --write-fixtures
python3 -m unittest -v test_receipt.py
python3 -m py_compile n8_receipt.py compare_arms.py test_receipt.py
```

Result: **9 tests passed**. The valid stream crosses the 32-bit CP0 Count boundary twice using per-event deltas and verifies the wide total exceeds `2 × 2^32`; it excludes a rejected draft and BOS while counting 2 committed/VI-visible text tokens and 3 UTF-8 bytes. Other fixtures verify duplicate and missing output rejection, stale run identity, stalled output, guest error retention, restore/readback failure, and paired four-arm trace equality. Schema and all fixture JSON parsed successfully.

This proves only synthetic parser/harness behavior. It does not establish N64 timing, a sustained token rate, integrated state exactness, ROM restoration in a physical session, or language quality.

## Exact next step

Wait for the N2 complete schedule (SCO-174), N4 policy/state transaction artifact (SCO-176), and a genuinely integrated candidate ROM to be pinned. Add the N8 event emitter and runtime-selectable telemetry/display controls to that candidate/runner in its assigned integration scope, then populate all run-sheet pins including a calibration bound to the observed hardware profile and the active quality screen for the same export. The Tensor64 Lead owns the later four-arm PHYS session under the existing shared SC64 lock/restore procedure. Keep all four raw runs and failures; accept the primary result only after full visibility, at least 512 committed text tokens, two context evictions, matching paired traces, intact restoration, and ≥1.0 VI-visible committed text token/s.

## Commits and hashes

Workspace implementation commit: `7211ec9bba93f8a3e05fe7c5d27e210ae8aa7e01`. This report-provenance update is committed separately after that implementation commit. Both commits are scoped to `novel_n8_visible_generation/`.

| Deliverable | SHA-256 |
|---|---|
| `receipt.schema.json` | `dbc01083e404edafe774c39a80254a3553266a0dd761025e4bd15a1505fd5a32` |
| `n8_receipt.py` | `3411f575dcf970094d768498552f877908d39e5e4c91595f02f0d02f68c8a919` |
| `compare_arms.py` | `b8b088fad53c2ce4a8087c82c71849d9ed89b22b194aa61a7f1b2eab2d5fd36c` |
| `test_receipt.py` | `ee4c5f44080f345733731141146d9ef2f4f4833ba6d7df26648b93cda46bb95a` |
| `fixtures/valid_wrap_and_reject.json` | `82c468db46870b4f983a73572f41317ec82724d147bff7c0f8db3413268b32ef` |
| `fixtures/paired_manifest.json` | `e57b7b782393451b341edcf07ae9b39a79faecf990587d4dff58d3e007267365` |
| `RUN_SHEET_LEAD_NONEXECUTED.md` | `6290453dd5453f3f5a06d9cd54905825eea94e64fcb8d94c00a069b211cbeb6f` |
| `QUALITY_EVIDENCE_CHECKLIST.md` | `b110fcf9e33fc7c20700d71dbc39637b98a42cdbc6b74a4d5c6d0c176c98f807` |
| `README.md` | `27a8820d80472d81004d4dcd475ba7f9b22905bf551a2b3402d945de74372732` |

The Paperclip issue `report` document records both commits and the final workspace report hash after commit.
