# Argon handoff: how many facts can Engram hold on the N64? (2026-10-16)

The owner wants a recommendation, backed by evidence, on how far hashed n-gram Engram memory can scale knowledge stored on the cartridge or SD card while keeping 1.0–1.5 tok/s on a real N64. This is a principal-level analysis and design task. The coordinator runs the queue and the console.

## Known facts (verify; don't assume)
- Read first: the top of `docs/research_notes/2026-10-13_principal_architect_cursor.md` (Review Index), `ULTRA_DECISION_LEDGER.md`, `2026-10-14_principal_architecture_thinking_v2.md`, `2026-10-16_engram_parity_root_cause_v1.md`, `2026-10-16_lane_m_models_quality.md`.
- **Engram v2 design:** DeepSeek-style hashed 2/3-gram, 4 heads, zero-init, context gate, prefetchable from token IDs.
- **Hardware performance (measured):**
  - L110+Engram runs bit-exact on hardware at 433.41 ms/token. Engram costs about +8.1 ms/token.
  - The SOL5 default library runs at 439.8 ms/token.
  - Cartridge PI DMA runs at 14.76 MB/s (PWD=5). The streamed-FFN overlap is 96.9–99.7%.
- **Training results so far:**
  - Engram gave −0.21 NLL in training.
  - Factual eval: 600 MC + 100 free-form, chance 0.245, SE ≈ 0.018. At 5B tokens the factual signal was small (0.308).
- **Existing Engram runs:** L110 (resident core + Engram), L150 (Engram, full head), L160 (Engram x4). Each has matched non-Engram neighbours in the same queue.
- **Data rule:** the final model uses clean refined_v3 bases only (L220, L231). The knowledge corpus is knowledge_v1 (Simple English Wikipedia plus Wikidata paraphrases). New training data must exclude code, math and non-English.

## Deliverables
1. **Evidence review.** Compare L110, L150 and L160 against their matched controls on factual MC and free-form accuracy, val NLL, and IFEval-lite. Report the factual gain per MB of table, with SEs. If x4 > x1 is not significant, say so. Results live in `docs/research_notes/*scorecard*`, `*factual*` receipts and Tensor64-Private. Anything only on WRX80 can be read with the owner-approved route `sudo -n ssh -F /Users/tech/.ssh/config -l tech -o UserKnownHostsFile=/Users/tech/.ssh/known_hosts WRX80 "<read-only command>"`. Queue state is at `T:\z-scratch\t64q1\queue\english_facts_long_20261013\state.json`. Never write on WRX80.
2. **N64 cost model.** Model table size against bytes fetched per token, PI/SD latency, RDRAM residency and ms/token. Build it on the calibrated simulator, label every number MEASURED / SIMULATED / ANALYTIC, and include SC64 SDRAM vs SD card access, plus whether the SD path has a measured rate (say "unmeasured" if not). Find the largest table that keeps 1.5 tok/s, and the largest that keeps 1.0 tok/s.
3. **Engram v3 sweep design.** Cover table size, n-gram orders, heads, INT4 table quantization and the knowledge-corpus mix, on clean refined_v3 bases matched to L220/L231. Each job must be ≤6 h on an RTX 4090.
   - Write the job specs as JSON in the queue's appended_jobs format (see `experiments/t64_quality/queue_english_facts_long_wrx80_v2.py`) to `experiments/t64_quality/engram_v3_sweep_jobs_v1.json`.
   - Do not append them yourself: the coordinator queues them. The GPU is currently reserved for a GLM eval.
   - Any trainer changes go in scoped commits with host tests.
4. **Recommendation memo:** `docs/research_notes/2026-10-16_engram_capacity_recommendation_v1.md`. Lead with the decision; ≤2 pages plus appendices.

## Delegation (please use it)
- Your own reasoning goes on design, statistics and the recommendation. Delegate mechanical work to a cheaper model running headless:
  `agy -p --model gemini-3.8-flash-high --dangerously-skip-permissions "<bounded task with exact inputs, outputs and a file path to write>"`
  Delegate things like parsing eval JSONs into tables, regenerating fixtures, writing test scaffolds and sweeping simulator configs.
- Give each delegated task one file to write and a finish line you can check. Spot-check its artifacts before you trust them: a cheaper model once fabricated an audit with an empty output directory.
- Keep your context lean. Read excerpts, not whole logs, and save raw outputs to files instead of pasting them.
- Don't build new infrastructure (queues, coordinators, wrappers) when the existing queue and simulator already do the job.

## Rules
- Work on `main` only, behind the upstream guard (`scripts/check_upstream_main_only.sh`). Stage only your own files, and never stage `training_material/sources/nintendo_power/` or another agent's dirty files.
- Short scoped commits, with no model names in commit messages. Keep measured, simulated and analytic numbers separate.
- Don't use the N64 console. The coordinator runs any hardware check you request: give the ROM SHA and exact command.

## Done
Append to the State list in the cursor:
`- ARGON_ENGRAM_CAPACITY_DONE <UTC> <commit> — <one-line recommendation>`
If you're interrupted, write `ARGON_ENGRAM_CAPACITY_PROGRESS` with where you stopped instead.
