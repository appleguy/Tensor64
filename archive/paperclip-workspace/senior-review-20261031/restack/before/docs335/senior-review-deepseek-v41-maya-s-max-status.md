# DeepSeek V4.1 Maya-S Max: frozen-review completion and validation receipt

**Status:** Completed and published as a **source-and-format-qualified ADVICE review**, not physical N64 acceptance.

**Full review:** [DeepSeek Maya-S Max review](https://Scotts-Mac-Pro.local/SCO/issues/SCO-335#document-senior-review-deepseek-v41-maya-s-max-v1)

## Identity, source, continuity
- Original OpenCode session: `ses_tensor64_senior_deepseek_v41_max_20261031_v2`, successful final outcome; model recorded `native-fleet/wrx80/deepseek-v4.1-flash-maya-s-4090` with `max` variant.
- Frozen packet: 38,369 bytes, SHA-256 `4b0af354d4d41180674a68169b155eab3f3fd533dcd96a481e9d40f1a65096d6`.
- Frozen original prompt: SHA-256 `dde0ae24b1b836dde3a05937b0fbbe5dc2d0109322eb6c2e3f8db3573ae271fe`.
- The 3090-origin conversation was salvaged as OpenCode messages and resumed on the RTX 4090. This was **not** a portable KV/recurrent-state restoration: the 36,233-token long prompt required fresh prefill.
- The first 4090 answer segment ended `length` at 8,192 output tokens; the next Max continuation ended `stop`. Both segments matched the native OpenCode event log. A truncated duplicate D4 prefix was omitted, and the complete D4 from the final segment was retained.
- The private source export has 17 messages, outcome `succeeded`; **only one recorded successful read tool** opened the pinned packet. No other recorded tools. No paid inference was dispatched by this validation.

## Checks and limitations
- The resulting markdown has one each of sections 1–5, one each of decisions D1–D5, and the evidence labels PHYS, HOST, SIM, ANALYTIC and ADVICE.
- Numeric cross-checks against the frozen packet include strict memory `7,597,480 B`, nearest scenario `7,618,456 B` (+20,976 B), 14,795,024 B PI scenario, and 248,320-way teacher distribution.
- OpenCode model/effort identification comes from exported session metadata and the actual 4090 route. These are not independent provider attestations.
- The packet itself contains prior Sol/Astra advice, so this is **not** a statistically blind independent reviewer.
- Recommendations, calculations and cited hardware measurements still require verification against the original physical/host sources before deployment or acceptance.
- Automatic compaction is configured (`auto=true`, retain 12,000 tokens); a real compact-and-continue cycle was not verified.
- The original final-export helper conflicted with the pre-existing OpenCode managed-service port. Export now uses `session export --standalone`; no live OpenCode service was stopped, reconfigured, or restarted. The stored completion helper has been repaired likewise.

## Hashes, local receipts and retention
- Published report SHA-256: `6ff9cef35d0fd25d670ef2fe988a6ec64956bd7a16d82fdd77d8f579adff78af`.
- Private OpenCode export SHA-256: `9d9c060adc52aa351e3473ecdff06b043c80676a69d1a737fc83ee41b96cf8c3`.
- The published Paperclip body was fetched back and its SHA-256 independently matched the report above.
- Local report: `/Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/deepseek-v41-maya-s-max-review/DEEPSEEK_MAYA_S_MAX_REVIEW_v1.md`.
- Local machine-readable receipt: same directory, `DEEPSEEK_MAYA_S_MAX_REVIEW_v1.receipt.json`.
- Private raw session export and event log remain local, mode 0600; neither is published. Keep them for audit through the Stage B synthesis; review retirement under existing NVM curation policy afterward.
- No issue-status transition, owner reassignment, extra reviewer dispatch, service restart, or GPU session interruption was performed.

**Recommended next step:** compare this model-generated ADVICE review to the Argon and GLM baselines, then choose one or two source-backed discriminating Tensor64 experiments without altering the held-out baseline.
