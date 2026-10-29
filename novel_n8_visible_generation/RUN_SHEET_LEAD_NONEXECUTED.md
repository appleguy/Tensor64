# N8 Lead run sheet — NOT EXECUTED

**Owner:** Tensor64 Lead only. **Evidence target:** PHYS. **Status:** planning template; prerequisites are not satisfied. **Current artifact state:** the bit-exact deployment slice is still marked `placeholder`; no ROM has been pinned as the integrated candidate against the pending N2 schedule and N4 context/transaction policy. The older Falcon hardware-verification image is a preserved prior candidate and does not supply those missing pins.

This sheet specifies a later physical session. It does not authorize or perform console access, SC64 lock acquisition, upload, reset, power cycle, firmware/voltage changes, GPU work, training, teacher scoring, or spend. A parked-to-run launch remains a warm/parked start and must not be described as a thermal cold start.

## Entry gate: required pins and output contract

Do not schedule the physical run until all rows are available and immutable. Preserve hashes in each arm receipt and pair manifest.

| Required item | Pin in each receipt | Entry check |
|---|---|---|
| Integrated candidate ROM | `pins.rom.sha256`, `build_id` | Exact model-bearing ROM from the current candidate; local size/hash/build ID agree with its build manifest. A placeholder slice or legacy Falcon image is insufficient. |
| Matching ELF and runtime | `pins.elf.sha256`, `pins.runtime_source.commit` | Exact debug symbols and full source commit for the ROM. |
| Model and tokenizer | `pins.model.sha256`, `pins.tokenizer.sha256` | Exact exported weights and tokenizer included by the ROM. |
| N2 complete schedule | `pins.n2_schedule.issue = SCO-174`, `schedule_id`, SHA-256 | Use the saved complete candidate schedule when N2 publishes it; it must match the integrated build. Current SCO-174 has no report document. |
| N4 exact policy | `pins.n4_policy.issue = SCO-176`, `policy_id`, SHA-256 | Use the saved causal state/transaction policy when N4 publishes it. The ROM must emit at least two matching eviction records. Current SCO-176 has no report document. |
| Hardware profile and Count clock | `pins.hardware_profile`, `run.clock.calibration` | Use an accepted calibration artifact SHA and binding for this exact CP0/PI/RI runtime profile. SCO-154 currently supplies a host-built calibration probe, not a new physical calibration. The historically accepted binding can be used only after its profile identity matches the run. Otherwise preserve raw Count ticks and classify absolute rate as unscorable. |
| Active quality screen | `pins.quality_export`, `pins.quality_screen` | Same `export_id`; screen status is `pass`; export model/tokenizer SHA values equal the ROM's model/tokenizer pins. Follow `QUALITY_EVIDENCE_CHECKLIST.md`. |
| Public prompt and expected text | `pins.prompt_set`, `prompt` | Prompt is public or already sanitized, with exact prompt hash and UTF-8 byte length. No private text or lockbox-role data. |
| Restoration target | `pins.park_rom.sha256` | Existing stock/park image and digest are available to the established SC64 teardown path. Record pre/post ROM readback and release state. |
| N8 emitter and parser | guest implementation/build ID, this schema and parser hashes | Guest emits each committed text output, rejection, decode start, context eviction, render/VI, periodic counter checkpoint, memory/guard sample, error, finish, and teardown record. The current standard E2E runner captures a bounded strict SRAM receipt but has no per-token N8 stream; an N8 adapter is a prerequisite. |

## Fixed paired design

Use one integrated ROM with runtime-selectable instrumentation/display modes. Hold the model, tokenizer, schedule, N4 state policy, prompt, seed, output limit, cache state, and all other run settings fixed. Only `telemetry_mode` and `display_mode` change. If those settings require four different ROM builds, the pair is not equivalent under this recipe; produce a runtime-configurable build or document the variant as a separate experiment.

Run these four arms in a randomized order saved in the pair manifest:

| Arm | Telemetry | Display | Purpose |
|---|---|---|---|
| `sparse_display_on` | Minimal per-commit output record; memory/guard details at start, evictions, and finish; timer checkpoints at least every 5 s | Normal text rendering and VI | Primary visible-generation acceptance arm |
| `dense_display_on` | Detailed per-token resource telemetry plus the same output events | Normal text rendering and VI | Instrumentation cost with display active |
| `sparse_display_off` | Same sparse telemetry as primary | Text rendering/VI disabled; committed text still captured | VI/rendering cost with sparse telemetry |
| `dense_display_off` | Same dense telemetry as dense-display arm | Text rendering/VI disabled; committed text still captured | Instrumentation cost without display and interaction check |

The four arms use the same public prompt and deterministic generation seed, and each requests 512 committed text tokens with a 600 s arm timeout and 30 s maximum output stall. The receipt parser preserves timeout/stall failures. It excludes rejected draft tokens, BOS/EOS, padding, control tokens, and synthetic positions from the text count. Each completed arm must include at least two context evictions under the pinned N4 policy. The complete committed token stream, text bytes, and eviction-state digests must match across arms; a difference invalidates the paired cost attribution and remains a failure record.

The sparse arm still records every committed text token and its text bytes. “Sparse” controls resource detail and host logging cadence; it does not permit missing output events. Keep guest events buffered and passively captured using the existing SC64 runner contract. Do not poll AUX or SRAM during timed execution.

## Session sequence

1. Re-open the pins and confirm the entry gate. Calculate the SHA-256 of the ROM, ELF, model, tokenizer, schedule, policy, active quality export/screen, public prompt set, hardware profile/calibration, parser/schema, and park ROM. Save a new UUID `pair_id` and four independent arm run IDs/nonces immediately before the session.
2. Use the Tensor64 Lead's established shared `sc64_session` path, preflight, and repository guard. Keep the session under the canonical shared lock. Record device/SC64 identity and boot/stock readbacks before timing.
3. Upload the pinned candidate ROM through that runner. Read back the staged ROM and require its SHA-256 to equal `pins.rom.sha256` before starting any arm.
4. For each randomized arm, clear only the run's guest state through its documented prompt/session initialization. Reuse the exact N4 policy and prompt/seed. Start a fresh run ID and nonce. Capture the prompt ingest, decode start, every committed output, all draft rejections, at least two context evictions, render/VI activity for display-on arms, raw Count checkpoints, memory high-water/guard samples, errors, and terminal reason. Each arm ends only on its durable completion marker or its 600 s timeout.
5. Keep each raw USB/SRAM capture, display recording, upload/readback log, and failed partial artifact in a new private, create-only Lead capture directory. Preserve failure bytes before any offline parsing. Never overwrite a prior arm or retry a failed arm in place.
6. Follow the existing SC64 session teardown path. Store host teardown metadata outside the CP0 event timeline. Require candidate readback identity, pinned park ROM upload/readback equality, passing guest integrity/restore evidence, and released SC64 lock. Do not reset or power-cycle as part of this recipe. Any failed restoration or missing integrity evidence ends the session and is reported to the Lead for recovery under the existing procedure.
7. Outside timed execution, parse each arm and compare the pair. Example commands, after the private receipts and manifest exist:

   ```bash
   python3 /Volumes/NVM/Paperclip/workspaces/tensor64/novel_n8_visible_generation/n8_receipt.py \
     /private/capture/<pair-id>/<arm>/receipt.json \
     --expected-run-id "$ARM_RUN_ID" \
     --expected-run-nonce "$ARM_RUN_NONCE" \
     --summary /private/capture/<pair-id>/<arm>/summary.json
   python3 /Volumes/NVM/Paperclip/workspaces/tensor64/novel_n8_visible_generation/compare_arms.py \
     /private/capture/<pair-id>/pair_manifest.json \
     --summary /private/capture/<pair-id>/pair_summary.json
   ```

8. Retain every raw arm, parse failure, pair mismatch, timeout, guard failure, and restoration receipt. Link the same model export and active quality-screen receipt in the evidence checklist. Do not state a speed/quality result from the synthetic fixtures or from any artifact mismatch.

## Stop rules and expected outputs

Stop the current arm on corruption, guard/checksum failure, unexplained state mismatch, output-stream or eviction digest mismatch, guest error, stale identity, missing counter checkpoints, an output stall over 30 s, or a 600 s timeout. Preserve the failed arm. A PHYS acceptance also fails if the `sparse_display_on` sustained VI-visible text rate is below 1.0 committed text token/s, or if integrity/restoration proof is missing. If clock calibration is absent or bound to another hardware profile, retain the raw ticks and leave the rate unscorable; nominal seconds cannot turn it into a pass.

Expected per-arm artifacts: immutable input pin manifest, raw capture and its hash, exact ROM upload/readback hashes, public prompt identity, token/text transcript and UTF-8 byte count, event receipt, parser summary, full raw Count interval ledger and cumulative tick totals, live RDRAM high-water/guard records, model/tokenizer/ROM/runtime identity, error list, VI/render log (including explicit display-off mode), termination status, stock/park restoration readback, lock-release receipt, and all failure logs. Expected pair artifacts: four arm summaries, identical token/text and eviction trace checks, sparse-vs-dense telemetry deltas, display-on vs display-off deltas, and active-quality-screen linkage for the exact same model export.

This recipe is nonexecuted. Its output will be PHYS only after the Lead runs the integrated candidate with complete pins. A successful parser fixture remains HOST synthetic harness evidence only.
