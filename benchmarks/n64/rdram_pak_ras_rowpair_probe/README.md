# SCO-225 Expansion Pak RAS row-pair probe

This host-built Nintendo 64 program runs exactly one boot with three phases over Expansion Pak addresses: stock row-access timing `1/7/10/4`, candidate timing `1/2/2/2`, and boot timing restored. It asks whether the matched, same-bank row-conflict load penalty changes. It reuses the register write, readback, and restore helpers in `../rdram_ras_probe/main.c`; it does not add a register access path. The SCO-248 addendum clarifies the dynamic `REF_ROW` and MODE current-control comparison masks and requires visible per-chip change counters while retaining exact `RAS_INTERVAL` checks.

The frozen design and decision bands are in `preregistration.json`; the SCO-248 comparator clarification is in [`2026-10-29_rdram_pak_rowpair_sco248_mask_preregistration_v2.md`](../../../docs/research_notes/2026-10-29_rdram_pak_rowpair_sco248_mask_preregistration_v2.md). The case generator keeps 12 load/store cases, 7 repetitions, and the same per-repetition case and control order in each phase. Samples retain raw CP0 Count values. Data digests and v2 register-state comparisons are checked by `verify_capture.py`. Every emitted non-boot state boundary compares other fields exactly, counts per-chip REF_ROW differences and MODE-mask changes, and checks those counters against the raw words.

All build artifacts are **HOST** and **UNCLEAN**. A future physical capture is **UNCLEAN** and has no independent review. The experiment cannot show streaming-workload behavior, results on other consoles, tokens per second, the effect of an individual RAS tuple field, or an isolated DRAM row-buffer mechanism.

## Host checks

Run the arithmetic oracle, strict transcript fixture checks, and execution-refusal check with:

```sh
python3 benchmarks/n64/rdram_pak_ras_rowpair_probe/test_probe.py
```

`dry_run.py --dry-run` calls the physical runner's offline preflight and exits before the live guard, lock, USB transport, upload, or console. `dry_run.py --execute` always exits with refusal.

## Lead-only physical run recipe

Build and preregistered artifacts are host-side inputs. The roadmap session's Lead owns the physical run. For a fresh private run directory, set these paths from the committed build receipt:

```sh
ROM=/Volumes/NVM/Tensor64-Private/working/physical-sc64/rdram-pak-ras-rowpair/build-sco248-20261029-v2/t64_rdram_pak_ras_rowpair.z64
BUILD_RECEIPT=/Volumes/NVM/AI_Coding_Projects/Tensor64/benchmarks/n64/rdram_pak_ras_rowpair_probe/build_receipt.json
RUN_OUT=/Volumes/NVM/Tensor64-Private/working/physical-sc64/rdram-pak-ras-rowpair/runs/<unique-UTC-run>
ROM_SHA256=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["rom_sha256"])' "$BUILD_RECEIPT")
```

First use the offline preflight, then the single locked run command:

```sh
python3 benchmarks/n64/rdram_pak_ras_rowpair_probe/dry_run.py --dry-run \
  --rom "$ROM" --build-receipt "$BUILD_RECEIPT" --output "$RUN_OUT"

python3 scripts/run_rdram_probe_physical.py \
  --rom "$ROM" --expect-sha "$ROM_SHA256" \
  --done-prefix 'T64RAS,DONE,status=passed' \
  --build-receipt "$BUILD_RECEIPT" --output "$RUN_OUT" \
  --purpose 'SCO-225 one-boot Pak RAS row-pair probe'
```

The existing runner acquires the canonical shared SC64 lock, uploads the ROM, captures raw USB bytes into the private run directory, reads the uploaded ROM back and compares its SHA-256, then performs the normal park-ROM teardown under the lock. The Lead should follow the shared lock, ROM readback, private raw capture, and park-ROM procedure. Do not copy raw capture files into this source repository.

After the runner completes, the strict verifier command is:

```sh
python3 benchmarks/n64/rdram_pak_ras_rowpair_probe/verify_capture.py \
  --log "$RUN_OUT/usb_guest_raw.txt" --rom "$ROM" \
  --case-list /Volumes/NVM/Tensor64-Private/working/physical-sc64/rdram-pak-ras-rowpair/build-sco248-20261029-v2/case_list.json \
  --build-receipt "$BUILD_RECEIPT" \
  --preregistration benchmarks/n64/rdram_pak_ras_rowpair_probe/preregistration.json \
  --output "$RUN_OUT/offline_summary.json"
```

Expected private evidence files include `usb_raw.bin` (UUID-bound raw bytes), `usb_guest_raw.txt` (extracted guest transcript), `usb_log.txt` (timestamped view), `run_meta.json`, `strict.json`, `uploaded_rom_readback.z64`, `readback.log`, and `session_stderr.log` recording lock and park-ROM teardown. The offline summary may be kept beside these private files. The runner also records whether its strict checks passed.

## Offline summary

The summary reports the pooled candidate change and restore change in Count ticks per uncached load, the two address-specific penalties, the preregistered band, and all seven repetition values. A pass means only that the registered case/control and register checks completed. Do not label the result clean or turn it into a speed claim.

## Owner-reset PHYS follow-up (v3; October 29, 2026)

After a successful new known-good Pak slow-control ROM, the SCO-248 row-pair ROM booted but stopped at `stock_phase_start_state_mismatch` before the first timing sample. Original raw capture and strict failure remain immutable under `/Volumes/NVM/Tensor64-Private/working/physical-sc64/rdram-pak-ras-rowpair/runs/owner-reset-rowpair-20261029`. At the failed stock-start check, `RI_REFRESH` changed from `007e3634` to `007f3634` (bit 16 only); all four per-chip REF_ROW cursor values changed (already permitted by v2). Device IDs, all other RI/PI static fields, RAS stock readbacks, nonmoving RDRAM fields, canaries and normal park-ROM teardown passed. No candidate RAS write or timing samples happened.

The prior SCO-188 strict PHYS state-mask experiment already established that **only RI_REFRESH bit 16** is dynamic. V3 therefore masks this one bit in guest and host RI_REFRESH comparisons, continuing to print the complete raw register word and rejecting changes in any other RI_REFRESH bit. The original 12 cases, seven repetitions, stock/candidate/restored phases, strict RAS equality, data CRCs, restore requirements and hypothesis bands are UNCHANGED. `preregistration.json` carries the new explicit mask rule; rebuild with a fresh identity and source-pinned receipt before another physical boot. Do not replay the failed ROM under a revised verifier or relabel its zero-sample failure as a timing result.
