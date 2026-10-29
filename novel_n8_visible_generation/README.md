# N8 sustained visible-generation receipt

**Evidence label:** HOST synthetic harness. **State:** UNCLEAN; residuals are listed in each receipt and in the report. No console, SC64 session, upload, lock, emulator, GPU, training, or scoring operation was performed.

This directory defines an offline receipt contract for a future integrated candidate run. It accumulates each bounded 32-bit CP0 Count delta into Python's wide integer total, checks all committed output and VI visibility events, records memory/guard/error/teardown evidence, and compares four paired telemetry/display settings. The fixture parser cannot establish runtime behavior or language quality.

## Files

- `receipt.schema.json` — JSON Schema for one arm's receipt.
- `n8_receipt.py` — identity-aware receipt parser and summary generator.
- `compare_arms.py` — same-artifact comparison for sparse/dense telemetry and display on/off.
- `test_receipt.py` — synthetic event-stream tests and fixture regeneration.
- `fixtures/` — valid wrap/rejection stream, malformed/failed streams, and a four-arm synthetic pair.
- `RUN_SHEET_LEAD_NONEXECUTED.md` — pinned, nonexecuted Lead recipe and stop/restoration checks.
- `QUALITY_EVIDENCE_CHECKLIST.md` — ties the same model export to the active quality screen.
- `report.md` — task report and current dependencies.

## Event and counting rules

Every event carries its run ID and raw unsigned 32-bit Count value. Adjacent event intervals must remain at most the declared `max_sample_gap_ticks`, which must be below half the counter range. The parser computes each delta as `(current - previous) mod 2^32` and adds every delta to a wide cumulative total. A missing checkpoint that leaves an ambiguous interval fails; a long run never relies on subtracting only its endpoints.

Only `token_committed` events classified `text` count as generated text. Draft proposals count only after target commit; a rejected proposal never contributes. BOS, EOS, padding, control tokens, and synthetic benchmark positions are excluded. `text_piece_hex` carries the exact UTF-8 byte pieces so multi-byte characters can span token boundaries and byte count is exact. Display-on arms additionally require every committed output to pass through a render event and a later VI-present high-water mark.

For display-on arms, generation-only duration is `decode_started` to the final committed text token; generation-visible duration ends at the final VI-present frame. Full prompt-to-output duration begins at `prompt_ingested` and ends at that final VI-present frame. Display-off controls end at the final committed token and never qualify as visible acceptance. Raw tick totals remain in every summary. Accepted seconds require a calibration artifact bound to the pinned runtime hardware profile; a nominal conversion may be shown only as `nominal_unverified` and cannot pass a PHYS rate check.

## Offline use

From this directory:

```bash
python3 -m unittest -v test_receipt.py
python3 n8_receipt.py fixtures/valid_wrap_and_reject.json \
  --expected-run-id n8-synthetic-run-001 \
  --expected-run-nonce 0123456789abcdef0123456789abcdef
```

The second command is synthetic harness validation only. A physical paired summary uses a freshly prepared manifest with four receipt paths and independently generated run IDs/nonces:

```bash
python3 compare_arms.py /private/capture/<pair-id>/pair_manifest.json \
  --summary /private/capture/<pair-id>/pair_summary.json
```

The active candidate artifact, N2 schedule, N4 policy, quality evidence, current-profile Count calibration, and guest-side N8 event emitter are prerequisites for a PHYS run. They are not present as a single pinned integrated candidate today.
