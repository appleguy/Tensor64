# T64-CS recovery execution cursor: 2026-10-11

**Owner lane:** M (Models & Quality). **Priority:** protect existing filtered-data training, then improve evaluation and architecture discrimination. **Snapshot:** about 13:21 US/Eastern on 2026-10-11 (logs are timestamped 10:21 PDT). Treat all step counts and ETAs here as historical; always poll the live JSON before reporting current status.

## Source of truth and ownership

- Canonical repository: `/Volumes/NVM/AI Coding Projects/Tensor64`, **main only**; run `./scripts/check_upstream_main_only.sh` before any new mutation.
- Previous Claude session: `/Users/tech/.claude/projects/-Volumes-NVM-AI-Coding-Projects/779246fa-8676-52c2-9435-4573ed2022e0.jsonl` (2.63 MB). Extract selected decisions programmatically, rather than ingesting 698 records at once.
- Reviewed earlier handoffs, `AGENTS.md`, `docs/USER_REQUIREMENTS.md` section 5, persona bible, data contract, data generation and acquisition prompts, and the looped-depth/Engram literature note. The old `docs/CODESIGN_EXECUTION_CURSOR.md` describes a **superseded** 195k training snapshot.
- `training_material/sources/nintendo_power/` is untracked **and separately owned**. The three scripts catalog.py, discover.py and select.py are preserved untouched. External downloader completion and ownership have not been verified. Do not claim or modify them without checking first.
- Three owner-approved audience edits were inspected, validated, and committed in `f053931`: requirements, Ultra persona bible, data contract. Shares now include n64_games 16%, encarta 18%, smalltalk_play 6%; total is 100%.
- A new queue verifier/runner V2 is a **future cutover candidate**; **the live Windows V1 queue runner was deliberately not replaced or interrupted**. V2 must not be started concurrently.

## Verified live training (timestamped snapshot, not eternal truth)

| Host | Run | Progress | Tokens/s | Final checkpoint | Periodic checkpoints | Next |
| --- | --- | --- | --- | --- | --- | --- |
| WRX80 native Windows, 4090 | `T:\z-scratch\t64q1\runs\t64cs_hybrid_50k_nr_20261011` | 11,800/50,000, ~96.67M tokens | 52,702 | Not yet expected | 5k and 10k `ckpt_step` plus 4.26 GB `latest.pt` | Five 10k pilots, then 50k no-engram |
| Mac Pro M2 Ultra MPS | `/Volumes/NVM/Tensor64-Private/working/t64q1/runs/dense5l_busmatched_50k_nr_mps_20261011` | 33,300/50,000, ~272.79M tokens | 75,805 | Not yet expected | 5k through 30k; 219.6 MB `latest.pt` | Recurrent-only chained successor |

- WRX80 training PID **9276**, child Python PID **5640**, queue PID **26660**; WRX80 checkpoint `ckpt_step_10000.pt` was present and progress timestamp advancing at 10:21 PDT. GPU peak reported ~10.91 GB; ETA reported ~1.65 h.
- Mac trainer PID **1715**; chained successor shell PID **19587**; snapshot 10:21 PDT, ETA ~0.50 h. The shell waits for PID exit, **not for success**. Inspect dense `final.pt` and final validation before reporting it succeeded. Do not kill either.
- WRX80 pending files: `11_p0_hybrid_10k.cmd`, `12_p1_tied_10k.cmd`, `13_p2_tied_l6_10k.cmd`, `14_p3_kvshare_10k.cmd`, `15_p4_elastic_10k.cmd`, `30_noengram_nr.cmd`. Running: `10_hybrid_nr.cmd`. There were no completed queue entries when verified.
- Both host repositories were at `9747e45` when inspected. The Mac has subsequently advanced with the recovered persona commit and new safe tooling; **do not pull into the active WRX80 queue without confirming what will execute next**.
- The 6-loop WRX80 pilots set `--batch-size 16 --grad-accum 2 --seq-len 256` = 8,192 tokens/optimizer step. The trainer parses these flags and accumulates gradients correctly in its source. Avoid any concurrent heavy GPU job or inference checkpoint switches.
- The actual `_nr` corpus includes the filtered Alpaca instruct data. Older unfiltered training and checkpoints are historical, not replacements.

## Immediate operational risk and fix prepared

The **running** `T:\z-scratch\t64q1\queue\runner.cmd` uses `call` then moves every job to `done` regardless of its exit code. It logs `exit=%errorlevel%` but doesn't gate success. Its own file was not edited live.

Files prepared in `experiments/t64_quality/`:

- `verify_t64cs_job.py`: GPU-free completion check: valid `final.pt`, resumable `latest.pt`, run metadata, last JSONL with final validation, and exact step/token counts including gradient accumulation. Non-zero exit for incomplete/invalid jobs. It **does not deserialize the checkpoint**; model integrity still needs a later strict checkpoint-load test.
- `wrx80_queue_runner_v2.cmd`: sequential, no duplicate execution for already-validated final artifacts; failed command or missing final postconditions goes to `failed` and **stops**, leaving unstarted jobs in pending.
- `test_verify_t64cs_job.py`: five passing tests, including negative scenarios.

**Safe cutover:** When no V1 runner is alive and no training job is active, synchronize tested code to WRX80, inspect status of every pending/running/done/failed file, reconcile any valid final checkpoints, then start V2 **once**. Never launch V2 while V1 is running, and do not interpret V1 `done` as success without the verifier. A transition before the current queue drains needs an explicit controlled stop/handoff procedure, not an opportunistic script replacement.

## Scientific evidence, uncertainty and contradicted claims

- **Contradicted:** persona score 1.5/100 arose from a silently misloaded model; strict loader corrected the reference baseline to 38.2 overall, 39.3 held-out, 37.0 seen. **Do not restore the invalid score**.
- **Invalid target:** the old 15-item keyword score is not calibrated for correct facts, long-session coherence, or charm. Gold responses average 82.4 and irrelevant fluent text ~31.6. Old >=75 target is retired as a primary goal; retain metric only as an explicitly labeled *legacy* comparison.
- **Contaminated:** 7 of 15 prompts overlap the tiny synthetic 19-QA training pool. The heuristic `seen`/ `held_out` partition is not a truly topic-disjoint evaluation dataset. Build the new held-out set **before** new persona training, seal its IDs and hashes, and prevent training generators from seeing it.
- **Supported:** both original filtered-data runs were progressing and checkpointing as of the snapshot. Hybrid shows workable GPU training and measurable routing/Engram statistics; this **does not** prove real-N64 inference speed or generalization superiority.
- **Unresolved:** 3 vs 6 loops; expert-route tying vs no tying; looped KV sharing; engram usefulness; hybrid vs matched dense/recurrent-only; output-head bus cost. The earlier 10k model sweep has too few validation tokens to resolve most small differences.
- **Physical warning:** use sustained PI rate (~11.7-11.98 MB/s depending on workload), not optimistic 13.99 MB/s peak, in N64 pipeline decisions. The 9.25 MB/token original estimate is variant-specific; 2.11 MB/token output head is a candidate for compression or residency.
- **Long-session concern:** full per-loop KV is roughly 3 KB/token at INT8 for 12 effective layers, leaving little space for ~1k turns/tokens without KV sharing, sliding memory or recurrence. Audit actual framebuffer, CPU/RSP scratch, double-buffers and runtime allocation before claiming a resident budget.
- **Literature:** 225-line `LOOPED_DEPTH_KV_ENGRAM_LITERATURE_2026-10-11.md` is hypothesis inventory, not independently verified evidence for the N64 micro-scale.

## Persona and acquisition state

- Ultra believes the date is **September 2002**, inhabits the N64 cartridge, loves Nintendo, Sega, Dreamcast, Pokemon and SGI-derived visuals; targets demo attendees and retro experts **plus** general knowledge (18% Encarta domain). Default 1-3 sentences, longer on request.
- Canonical persona and training layout: `persona/ultra/{ULTRA_PERSONA_BIBLE.md,DATA_CONTRACT.md,EXTERNAL_GENERATION_PROMPTS.md}`.
- Generation program targets ~800 topic records, 400 single-turn tests, 300 MC questions, 60 long sessions and ~1,000 conversations/shard, with deliberate eval/train topic disjointness. At verification, Phase A JSONL outputs were **absent**. Run `python3 persona/ultra/validate_ultra_data.py --require-eval-ready`: it now fails unless counts reach 720 topics / 360 singles / 270 MC / 54 sessions and the judge rubric is present. This *readiness* gate is separate from permissive partial-shard validation. It currently fails as intended; never call partial PASS a completed evaluation suite.
- Data acquisition prompts cover Nintendo Power, Usenet, kid-level encyclopedic material, other period magazines and GeoCities. Preserve provenance, rights and bulk-private storage boundaries.

## Next steps by expected information gain

1. **Highest, low cost:** validate live checkpoints and queue on both machines at the next snapshot; confirm every run's `final.pt`, progress tail, metadata and final validation. For live V1 failures, report and preserve state, don't silently restart.
2. **Highest, modest cost:** add a strict completion/readiness check for new Ultra evaluation assets and a blinded evaluation harness with held-out answer NLL, choice log-likelihood, persona-break, length, memory probes and anchored judgment. Run it on historical *completed* checkpoints without stealing training GPU time.
3. **High, bounded GPU cost:** use queued P0–P4 to compare tied routing, six loops, KV sharing and elastic recurrence. Match effective training tokens, data hash, seed and eval samples; compare improvements against confidence intervals and storage/compute costs. Each of five 10k pilots consumes 81.92M tokens (10k x 8192); the separate 50k no-Engram control consumes ~409.6M tokens.
4. **High, ~410M tokens:** no-Engram 50k study to isolate hashed lookup value; compare with hybrid and check knowledge and multi-turn probes separately.
5. **High, data-production effort:** Phase A topic-disjoint eval and independent quality-gated SFT shards, especially general knowledge and long dialogue. Scale only after contamination checks and gold/reference calibration.
6. **Hardware-dependent:** physical CPU/RSP/PI measurements for chosen survivors and real RDRAM layout; prove >1 tok/s empirically before making runtime claims.
7. **Secondary:** output head factorization/tiny-vocab tradeoffs and loop-specific KV cache layouts, with frozen-quality baseline for statistical comparison.

## Single immediate next action

**Inspect both hosts' live progress + queue exit semantics, then decide whether V2 can be deployed without touching active jobs.** Separately, implement the new Ultra evaluator readiness and reproducibility gates on main. Advance a durable milestone cursor each turn, and preserve owner-controlled acquisition work.

### One-word follow-up

Reply **Next** to resume from this cursor. The next turn should aggressively: (1) reconcile all newly completed 50k runs, (2) verify WRX80 queued pilot progress and failure markers, (3) bring up the new full evaluation suite without leaking prompts, (4) run statistical architecture comparison on existing data, (5) publish a cost/quality/latency Pareto table, and (6) commit all nonconflicting progress without interrupting training.
