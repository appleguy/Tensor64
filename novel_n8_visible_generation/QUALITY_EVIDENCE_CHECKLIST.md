# N8 same-export quality evidence checklist

This checklist links one sustained physical generation export to the active Tensor64 quality screen. It adds no privacy or independent-review stage. Public or already-sanitized prompt evidence follows ordinary handling rules; lockbox-role material stays excluded.

## Before the physical run

- [ ] Pin `quality_export.export_id` and SHA-256 for the exact exported candidate.
- [ ] Record the export's model and tokenizer SHA-256 values; require exact equality with `pins.model.sha256` and `pins.tokenizer.sha256` in every N8 arm.
- [ ] Pin the active quality-screen ID, version/report SHA-256, and pass status. The screen record must name the same `export_id` and model/tokenizer hashes.
- [ ] Pin the screen's public/sanitized evaluation-set and scorer/config hashes. Preserve its complete report and residual list.
- [ ] Confirm no lockbox-role examples or private text enter the N8 prompt set, runtime log, screenshot, or public handoff.
- [ ] Choose the N8 public prompt by a stable ID. Store its SHA-256, UTF-8 byte length, tokenization policy, and role. Keep identical prompt bytes across all four paired arms.

## After the run

- [ ] Verify all four receipts retain the same `quality_export`, `quality_screen`, model, tokenizer, prompt-set, ROM, runtime, N2 schedule, and N4 policy pins.
- [ ] Verify `quality_screen.tested_export_id == quality_export.export_id` and the quality export's model/tokenizer hashes equal the receipt pins. The parser rejects mismatches.
- [ ] Record quality-screen metrics and scope next to the N8 throughput, token count, UTF-8 byte count, context eviction trace, and failure list. Quality and runtime are separate findings tied to the same export.
- [ ] If the quality screen is missing, stale, or names another export, leave quality as **unmeasured for this N8 candidate**. A visible-generation receipt cannot substitute for it.
- [ ] Label all candidate/data evidence UNCLEAN and carry its residual list. Do not make a clean-data claim or use a parser pass as quality evidence.

## Evidence index fields

| Field | Source |
|---|---|
| Model export ID and SHA-256 | Active export receipt |
| Model and tokenizer SHA-256 | Export manifest and N8 receipt pins |
| Quality screen ID, status, and report SHA-256 | Active quality-screen report |
| Evaluation set/scorer/config hashes and role | Quality-screen manifest |
| N8 prompt ID, hash, byte length, and role | Public prompt-set manifest and N8 receipt |
| N8 arm token stream, visible text bytes, and throughput | Per-arm receipt and parser summary |
| Paired cost deltas and trace equality | `pair_summary.json` |
| UNCLEAN residuals and failures | Quality report plus every N8 arm receipt |
