# T-39 author matrix — partial text calibration

HOST / UNCLEAN. Six Codex cells produced 36 pairs (72 answers); **zero pairs admitted**. This is a timing/usage baseline, not a quality ranking or a completed corpus.

| Evidence row / author | Effort | Pairs | Batch seconds | Seconds/raw pair | Model input/output tokens | Mean words/answer (proxy) | Text marker | Acceptance | Mean student tokens | Native EOS | Factual errors | Persona | Cost/accepted |
|---|---|---:|---:|---:|---|---:|---|---|---|---|---|---|---|
| C1 / `codex:gpt-6-luna:high` | high | 6 | 14.84 | 2.47 | 22488 / 647 | 29.75 | 12/12 | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |
| C2 / `codex:gpt-6-luna:low` | low | 6 | 13.23 | 2.21 | 22488 / 550 | 28.00 | 12/12 | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |
| C3 / `codex:gpt-6.1-sol:high` | high | 6 | 30.46 | 5.08 | 24588 / 991 | 32.67 | 12/12 | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |
| C4 / `codex:gpt-6.1-sol:low` | low | 6 | 17.80 | 2.97 | 24588 / 582 | 30.08 | 12/12 | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |
| C5 / `codex:gpt-6.1-terra:high` | high | 6 | 12.82 | 2.14 | 24524 / 543 | 27.58 | 12/12 | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |
| C6 / `codex:gpt-6.1-terra:low` | low | 6 | 23.79 | 3.97 | 24524 / 562 | 29.50 | 12/12 | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |
| L1 / `fleet:qwen3.8-27b-3090` | low/off | 0 | — | — | — | — | — | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |
| L1 / `fleet:qwen3.8-27b-3090` | high/on | 0 | — | — | — | — | — | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |
| L2 / `fleet:deepseek-v4.1-flash-maya-s-4090` | low/off | 0 | — | — | — | — | — | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |
| L2 / `fleet:deepseek-v4.1-flash-maya-s-4090` | high/on | 0 | — | — | — | — | — | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |
| L3 / `maya:glm-5.3-flash` | low/off | 0 | — | — | — | — | — | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |
| L3 / `maya:glm-5.3-flash` | high/on | 0 | — | — | — | — | — | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |
| F1 / `factory:sonnet` | low/off | 0 | — | — | — | — | — | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |
| F1 / `factory:sonnet` | high/on | 0 | — | — | — | — | — | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |

Deferred cells:

- L1: Advertised loaded; fresh exact GPU mapping/queue admission not established through the checked read-only model surface. No inference submitted.
- L2: Documented Maya route uses GPU0; no fresh non-GPU0 attestation. Excluded by this issue's GPU0 prohibition.
- L3: Loaded on Mac, but both live observations showed active=1 and queued=4. Deferred without adding load or changing residency.
- F1: T-25 remains in progress; its landed CLI is inspect/plan only. Reuse the end-to-end route after it lands; no fork or independent Sonnet runner created.

Measured Codex generation total: 112.96 seconds, 36 raw pairs, 143200 model input tokens and 3875 output tokens. Each receipt preserves cached/reasoning usage separately. Usage is model telemetry, not student length or quota points. Cost per accepted pair and accepted pairs/hour are undefined until review and admission.

## Missing coverage and qualification

- Every Codex cell covers 6/40 requested source families; the remaining 34 lack the requested ready pilot input. T-25's existing planner reports only four pairable credited clusters. This independent text calibration uses six approved TRAIN starter packets (including fiction and persona), with source hashes checked against the frozen credited registry; it does not represent the T-25 pilot. No held-overlap, dev, selection, confirmation or lockbox content was opened for authoring.
- Observed topic counts are retro 2, science 1, English/story 1, conversation 1, persona 1. These are not the target 35/25/20/15/5 shares. No 40-family or population-quality claim follows.
- The tokenizer-of-record artifact/path/SHA/EOS is not supplied by T-25's current adapter. The old b6f63c50 control is deliberately not substituted. Student length, expressive-vocabulary filtering and native EOS remain unmeasured. A literal `<EOS>` is only a text boundary; 72/72 markers do not prove native EOS compliance.
- T-34 is in review, but its assigned canonical directory contains only README.md at this run's check. Its `score_panel.go` and rubric were not available for reuse. No held-out question panel was read.
- All Codex variants are conservatively classified as the OpenAI family. No same-family semantic scoring was performed. `pending-cross-family-review.json` binds 36 review items to exact answer hashes and embedded sources, planned judge family Qwen. It is a durable pending packet, not a running inference job, admission receipt or scheduled retry.
- Raw drafts, prompts, CLI argv, events, stderr and receipts are private and write-once in `raw/`. The author command refuses an existing run directory. This run never modifies the accepted ledger.
- No paid API, Runpod, GPU0 request, model load/unload, admission change, WRX shell command or console action occurred.

## Spot sample

Two of 36 pairs (5.56%) were manually inspected by the S3 Sol agent: Luna-high/controller-versions and Terra-low/ultra-identity. The controller pair preserves the original-versus-Switch distinction and optional Rumble Pak; the identity pair states no vision or past-session memory. No issue was observed in those narrow checks. This is an agent spot check, not independent human review or cross-family scoring; it does not establish an error rate or qualify any answer.

## T-26 recommendation

Keep the production author mix unchanged until native-token and independent review evidence exists. For the next *calibration*, prioritize Luna-low C2, with matched controls Terra-high C5 and Sol-low C4; these rows expose different timing/output budgets, not demonstrated quality differences. Complete Qwen L1 and GLM L3 as both authors and cross-family judges once serving capacity is available; keep DeepSeek L2 excluded until a permitted non-GPU0 route is attested. Reuse T-25 F1 when its full author/critic route lands. Randomize order, repeat batches, and rank by accepted pairs/hour and usage/accepted pair after qualification. Do not choose a production mix from this single, serial, unrandomized batch.

## Evidence and continuation

Private root: `/Volumes/NVM/Tensor64-Private/working/author_matrix_v1/t39-s3/`. `summary.json` contains machine-readable metrics; `sources.json` freezes source packets; `pending-cross-family-review.json` holds the 36 pending reviews; local models/status snapshots and T-25/T-34 issue snapshots record the limits. `evidence-manifest.json` binds file sizes and digests. Raw responses must be reused, never regenerated over their paths. The accepted directory intentionally contains no admitted JSONL yet.
