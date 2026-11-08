# Tensor64 Lead cursor
Updated: {{dt}}

## Goal
**11-07, plan moved to Beads.** `/Volumes/NVM/Beads` is the only work ledger; Paperclip is a frozen archive and SCO-864 (Tensor64 major thread) is cancelled. The Lead owns `t-demo` and `t-runtime`. `t-demo` depends on `t-train` (owner tensor64-training). Current-state notes are on each (`bd --readonly comments t-demo`).

**t-demo state:** the device-vs-host divergence is solved. The 11-01 ctx-256 L110 ROMs lacked the Engram table. With a compact prompt-specific T64ENG02 table staged at 8 MiB, all 5×128 runs are bit-exact on the real N64 at 2.09 tok/s with a 7.44 MB high-water. Evidence: `Tensor64-Private/working/sco292_l110_engfix_v1/REPORT.md`. The build guard is Tensor64 e936e650. t-demo stays open until the t-train student ships, because the table is prompt-specific and the L110 model is not the student. Next for t-demo: bind streamed 16K input and the r128 head so the student fits (`g3_synth_champion_v1/final-comment.md`).

**t-train gate:** the production trainer refuses G2-B at `experiments/cloud_probe/train_t64cs.py:569`. The fix is `t-train.1`, which platform-lead-outside dispatched to ChatGPT Web. The Lead keeps GPU1 and runs the GPU1 resume check after it lands.

**Other:** the x1 GPU2 qwen relocation was ACKed (quiescent, on t-train and in the x1 INBOX). a-repo-reconcile.1 went to the Platform Lead. The SC64 is parked on 019da4e5, and the Lead holds no lock.

Everything below this paragraph is the Paperclip-era index.

SCO-864 (Tensor64 major thread): deliver the owner-authorized N64 language-model mission. Target Nov 30, 2026; coherent, factual, charming short answers at >=1 committed tok/s on physical N64. Authority: `/Volumes/NVM/AI_Coding_Projects/Tensor64/SPEC.md`; detailed plan is SCO-864 document `plan-nov30`. This cursor is an index, not another work queue.

## Now
- Owner GPU0 utilization request d370577f: T-53/T-54 are DONE, grant9 released; do not repeat their benchmark. Q15 CUDA116 pass; eager B8 A/B/C medians 8.263988/9.384435/8.367698 s, C/A1.01255, commits07e663ba/befb4daf. No B32/compiled/production-rate claim. Two fresh Lead snapshots show GPU0 0 MiB/0%, no compute/training PID or advancing job; Qwen GPU1/GPU2 preserved. Selected SCO-302 G2-B job is blocked by train_t64cs.py:1117–1119's explicit non-fixture tokenizer refusal. T-55 existing Terra4 run9ee9fe55 owns qualified production replay/DEV/resume and real launch binding from0e22fc1f; no bypass or new synthetic keep-busy job. Board six-line report saved on SCO-552, comment11f27829. Existing Training was asked on SCO-302 for any already-qualified alternative/exact blocker; none claimed launched. Evidence: `/Volumes/NVM/Tensor64-Private/working/gpu0-readiness-v1.6vUaJn/`. No Lead lease/job/Stop/service/model/spend action. Plan d821d971 and card56f25079 supersede old slot status.
- Captured context-efficiency question answered on SCO-1060 eaf4ffcd: observed dispatch/restore failures do not by themselves prove the basic issue model broken. Cross-seat runtime/owner records were presented as open to this Tensor64 seat; both close attempts returned no open record. Reopened existing SCO-1008 under Board, todo/high, for current-state/role-routing regression; no outside-seat identity adopted or controller fence bypassed. This is not a new Tensor64 workstream.
- T-74 source-plan review APPROVED; done, plan rev 03c4a972. Quotas 300, admitted zero, exact shortfall 300; no data selection. Magnetism RC1 certification is already recorded, but diagnostic-role/fit relationships remain unverified. Ready metadata-provenance follow-up saved on T-74 document followup-brief rev f8a1e93d. Issue creation failed first payload validation then paused-assignee admission; no follow-up issue exists. DeepSeek is paused with no assigned queue; do not claim all lanes queued or unpause it. Operator routing is required before assigning this brief.
- SCO-1144 burst refill is DONE; saved/read-back `reconciliation` rev 10f177c4, Board notified on SCO-585. Only concrete unowned gap found: T-78 (B12 Q6 test import repair), Luna xhigh XS/0.25 points, now in_progress. Closing dependency-ready declared supply Sol23/Terra0/Luna3/Astra0, plus T-78's 0.25 in flight; native burst status/dry-run Sol0, this run cannot qualify quota (403; dry-run weekly quota unknown). Legacy Sol shortfall57 declared/80 native is explicit; no manufactured frontier work or pacing/runtime changes. No other workable Lead assignment at closing rescan. Evidence is the issue document, not a new queue.
- T-76 CPU continuation study is scoped in its saved `plan` document (revision 254398d0). T-77 is assigned to Engineer, todo/local-qwen, behind high-priority T-75: implement and execute original-LFM BF16/Q8_0/Q8_K_XL scoring for 24 frozen contexts with query/time caps and independent verification. Lead waits on its receipt; no scores or teacher launches yet. SCO-634 establishes cheap enumeration, not measured teacher-forward CPU feasibility. WRX preflight confirms original BF16/Q8_0 files and about 60 GiB free at inspection, not a reservation. Evidence: `/Volumes/NVM/Tensor64-Private/working/t76_continuation_v1/lead_preflight_v1/`.
- SCO-864 remains blocked on T-75's assigned reference/oracle receipt; SCO-868 is complete. T-55 now has the concrete production execution prerequisite and existing run9ee9fe55. No dependency-ready Lead assignment at closing rescan. Resume on changed implementation/receipt rather than poll or restart workers; GPU0 being free alone does not unblock the production trainer.
- Live seat verified: codex_local, gpt-6.1-sol, modelReasoningEffort high, keepConversation true. Keep the conversation/stateDir; never restore Opus. The runtime explicitly reports a context rotation; do not claim identical provider-thread persistence from configuration alone.
- Shared-thread proof file now exists; session prefix 01a1af54-49cc matches the handoff's previous session. It is saved state, not independent proof of this active runtime's thread identity. T-69 remains with Board/outside Platform for acceptance.
- SCO-868 is DONE. Reviewed 960 HOST/UNCLEAN outputs / 48 cells and hash-checked report c7b15369b7ef, results c0b8f1d6f61e and receipt e59b82c5d2df. No arm reaches 10/20 coherence. A2/raw rep1.3 reaches 7/20 [3,11], severe repetition 0/20, material factual errors 14/20. CE 0/20 and KD 1/20 under that arm. G2 remains FAIL; training changes remain necessary.
- Lead selects provisional deterministic multiplicative rep1.3 + greedy. Full prompt/response-prefix seen state, no window eviction; sign-dependent penalty once per distinct token. SCO-872 is additive/window64 and its combined 144.7 ms estimate does not apply. T-75 is assigned to Engineer, todo, local-qwen, CPU-only reference/oracle; decoder wiring and physical cost follow after review.
- T-57 description now owns the R1 deterministic-primary amendment: one distinct trajectory per prompt/checkpoint, five stochastic seeds inapplicable, unchanged >=10/20 and both training seeds, hard greedy repetition secondary. Bind tokenizer EOS, cap, context and actual G2-B training chat template. Raw formatting is legacy diagnostic only. No gate-panel tuning.
- Decision card latest saved revision **56f25079**; plan-nov30 d821d971. T-68 physical P1 result is NOT accepted: 5x128 tokens at nominal Count 2.088-2.098 tok/s; sampled high-water 7,433,104 B; host matches 1/128 then four 0/128; all text incoherent. Historical segmented-RSP/host equivalence unproven. Headers PWD7, not requested PWD4; external per-prompt wall/byte counts missing.
- T-68 Lead direction: preserve pinned historical PWD7 capture; reconcile host arithmetic first. Separate instrumentation-only derivative is authorized if needed, with immutable originals, distinct pins, an issue note before console use and existing admission. Do not repeat uninstrumented captures expecting absent telemetry.
- T-66 ctx128/256 ares builds fail allocation (62ce57fc); real path keeps dense 16K table and lacks rank128 binding. T-70 runtime and T-71 layout adapter own fixes. SCO-303 now explicitly blocked by T-66 and T-68; no duplicate build/console run.
- G2-B corpus: T-65 bound at fe37b104, 851,765,788 unique TRAIN tokens supports full 3.0B under four epochs. Mix is DCLM only, retro 0.8%, Ultra 0%; Q&A supply is still the long pole. T-50 tokenizer 21e89114 bound; no later exploratory tokenizer slice changes it.
- T-55 source/token provenance checks landed0e22fc1f; original Terra4 run9ee9fe55 is continuing. Full-store bounded CPU canary exists but uses only tiny admitted-document/synthetic-chat samples; full token-by-token audit, real production replay/DEV/resume, 5M/19,465 boundaries and actual launch binding remain unfinished. The trainer's non-fixture G2-B refusal remains the first executable blocker. Phase chat/labels remain blocked by T-39/T-55. Earlier missing-builder snapshots are history, not current completion state.
- Local queue check: Engineer T-72/T-75/T-77 remain tagged/assigned/todo. T-73 is DONE (56126d32); its justified CPU capture-writer follow-up T-79 is now assigned/todo/local-qwen behind Training's active SCO-302 work. T-79 is implementation only, not GPU utilization or permission for a teacher pass. T-74 approved/done; DeepSeek paused with no assigned queue and GPU0 serving owner-disabled; saved follow-up remains on T-74, no override. Preserve live work/SCO-576 and model state. Quota403 remains UNKNOWN. Latest T-55 run observed157fb32e; existing owner unchanged, production refusal still the known prerequisite.
- No Lead-held GPU or SC64 resource. Only the durable sampler decision note is a canonical source change this wake; no spend or compute launch. Runpod $100 all-in through Nov 30 is authorized in the prior plan; last recorded remaining $92.14 is stale, verify authority and balance before spend. GPU0 training-only. Physical console has exclusive admission.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| T-76 / T-77 | Original-LFM bounded conditional C1 scores | Lead / Engineer | waiting | T-77 receipt -> review source/backend qualification, 72 private rows and residual/EOT conservation -> SCO-413 |
| SCO-864 / T-75 | Selected sampler reference and oracle | Engineer / Lead | waiting | T-75 receipt -> review numerical contract and commission decoder integration |
| T-68 / SCO-292 | Qualify physical 8K P1 and reconcile replay/timing | Terra Worker 1 | open | CPU replay reconciliation; distinct instrumented build if needed |
| T-66 / T-70 / T-71 / SCO-303 | Real synthetic 16K ctx128/256 build and checked allocation layout | Sol XHigh / Terra 4 / Terra 2 | blocked | Runtime + adapter land -> T-66 ares, then physical after P1 |
| T-55 / T-57 / SCO-869 | Freeze G2-B trainer and eval bindings by Nov 9 | Terra 4 / Luna XHigh / Lead | waiting | P2 canary event, production contracts, phase labels and sampler |
| T-53 / T-54 / T-41 | Q15 GPU cost and head-rank qualification | Sol XHigh / Training | mixed | T-53/T-54 done; no repeat. GPU0 next scientific execution blocked by T-55 production refusal; T-41 CPU-only status separate |
| T-67 / T-25 / T-26 / T-39 / T-27 | NAR ModelInvoker -> factory -> Q&A supply -> matched training | Board / Luna / Sol / Training | blocked | Invoker lands; >=5M unique labels, Q&A from shard one |
| T-59 / SCO-591 / SCO-592 / SCO-340 / T-13 / T-2 | Independent ABI graphs/parity -> physical trained 16K acceptance | Runtime / Sol XHigh / Lead | waiting | T-59 lands -> 591 -> assign backlog 592 -> T-13 |
| T-18 / T-4 | Physical A/B/A console service proof and nightly routine | Runtime | open | Exclusive SC64 admission, durable proof, park restoration |
| T-24 / T-6 | Physical superoptimizer winner check | Runtime | waiting | SC64 queue after current run |
| T-60 / T-20 / T-5 | Physical workload calibration -> kernel sweep | Runtime / Luna | waiting | SC64 calibration -> rerank sweep |
| T-35 / T-10 | Convention demo shell | Sol XHigh | blocked | Follow live blocker; T-34 scorer is done |
| T-32 / T-9 | Dream cadence host/Ares qualification | Sol XHigh | blocked | Follow exact assignee-owned frontend qualification; no console |
| T-38 / T-11 | FPGA observability Verilator/resource study | Sol High | blocked | Follow exact assignee-owned frontend qualification; no flashing |
| T-64 | W1 rights/split certification | Sol XHigh | waiting | Review certificate; P2 editorially closed 155 accepted/5 dropped |
| T-42 | Persona taste round one | Terra Worker 3 / owner | waiting | Existing Steering card answer; do not ask again |
| T-72 / T-73 / T-74 / T-79 | Panel audit; KD tail evidence; panel sources; capture writer | Engineer / Training / DeepSeek | mixed | T-73/T-74 done; T-79 queued CPU implementation after active SCO-302, T-72 queued; DeepSeek paused with saved brief |
| T-63 / T-69 | Lost-tag-port check; continuous Lead-thread acceptance | Board / outside Platform | watch | External proof, not another Lead experiment |

## Triggers
- T-77 receipt -> review actual 24-context/model results, caps and replay drift; publish accepted aggregate hashes on T-76/SCO-413. No probability midpoint for unresolved intervals.
- T-75 done -> review exact multiplicative numerical contract; commission decoder wiring. T-57 binds deterministic primary before G2-B freeze.
- T-68 changed receipt -> compare exact replay and both timing classes; never promote nominal Count alone to accepted G1.
- T-70/T-71 done -> wake T-66; only its qualified build can unblock SCO-303.
- T-55 event -> inspect result once; no polling its CPU builder.
- T-67 done -> unblock factory/author matrix and fill admitted phase chat.
- Freeze bindings ready -> Lead freeze review; Training admits GPU and Runpod arms under existing authority.
- Any queued local slice completes -> review receipt and keep each local lane fed with bounded Tensor64 work.

## Standing rules
- Current Paperclip assignments define scope; no legacy OpenRig queue/identity. Delegate with assigned issues, not extra session dispatchers.
- Canonical source main at `/Volumes/NVM/AI_Coding_Projects/Tensor64`; this workspace has no remote and is not a result destination. Commit only own paths. No new worktrees.
- No clean-data claims; label UNCLEAN/residuals. Never train on/score lockbox; no gate-panel reuse for exploratory selection.
- Preserve original pins, live sessions, GPU leases, SC64 admission and park; PHYS/HOST/SIM/ANALYTIC remain distinct.
- Preferred owner links are `https://mac.local/`. Owner questions only at real pivots, through native cards; persona card already pending.
- T-69: keep Sol High and keepConversation, stateDir `/Volumes/NVM/AI_Agent_Runtime/state/paperclip/codex-tensor64-lead`.
- No live agent-diet change before Nov 30 (SCO-889); new briefs use compact objective/inputs/acceptance/next-action ordering.

## Pointers
- Current decision: https://mac.local/SCO/issues/SCO-864#document-decision-card (revision 56f25079, primary next read; about 12 KB).
- G2-A decision: canonical `docs/research_notes/g2a_sampler_decision.md`; complete results `/Volumes/NVM/Tensor64-Private/g2a_decoding/results.json` (read projections only). T-75 owns implementation; T-57 owns evaluation/prereg amendment.
- Decision note commit c330e13b is pushed to origin/main. No other agent's dirty paths were committed. Current drafts are in `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-lead-g2a-decision/`; keep text as history and archive rather than deleting.
- Plan: https://mac.local/SCO/issues/SCO-864#document-plan-nov30 (read changed sections only, not every wake).
- T-68 evidence: `/Volumes/NVM/Tensor64-Private/working/sco292_l110_physical_v1/REPORT.md` and SHA256SUMS (text report about 10 KB; raw captures binary, do not inline).
- Tokenizer follow-up basis: `Tensor64/missions/headrank-english-tokenizer-20261103/study-v2/followups/PANEL_RECONCILE_v1.md` sections 0/1/7 (read ranges).
- This wake's creation drafts and saved card: `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-lead-r77/` (incident/progress text retained; authoritative tasks are in Paperclip).
- Older cursor is archived by cursor rewrite-check; consult only for a missing historical locator, never reload at startup.
- Ranked restart reads: this cursor -> changed issue heartbeat/comment delta -> decision-card delta -> only the cited worker receipt. No transcripts or bulk model/capture binaries.
