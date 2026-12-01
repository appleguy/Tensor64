# Tensor64 retrospective v2: what changed decisions, what fooled us, and tool use

Scope is historical SCO-335 retrospective plus live restack audit completed at 2026-11-01 04:09Z. Preserves original `senior-retrospective-v1`, SCO-334 raw/source receipts and all six sealed reports unchanged. Never infer inaccessible hidden reasoning from model traces.

## Real advances vs artifacts that signaled too much

**Demonstrated:** trained physical L110 generation (433.4 ms/token with 160 host-matching tokens), production INT4/PI/SD/Engram measurements, champion-shaped synthetic CDB3 at 835.5 ms/token and 8,126,704 B, bounded Q6 numerical fix with 256 samples over two boots, finished CE/KD 16K checkpoints, source-verified calculator with passing unit tests.

**Misleading:** SCO-228 marked done although the prepared CE/KD eval was not executed; SCO-173/N1 marked done although it reported **parity FAIL/ABI missing**; an older strict-fit analytic overage was treated as impossibility despite the owner-approved measured stretch tier; Q6 tile timing incorrectly extrapolated to complete decoder; 1.276 draft acceptance (Dory replay) was treated as if it belonged to the trained N64 model; a source packet omitted later measurable physical decoder evidence. Physical, HOST, SIM and advice must be distinct rows in any gate.

**Reliability:** SCO-334 counted 50 relevant run records Oct 28–30: 28 succeeded, 14 interrupted, 8 failed (44% non-success), but 12 raw native candidate sessions yielded no *proven completed Tensor64 assistant transcript* because of attribution gaps. Preserve private Astra protobuf role ambiguity; no new native assistant text was invented. Source-family leakage is still designated `UNCLEAN`, and the protected lockbox remains excluded. Do not promote a dataset to clean without an independently verified boundary.

## Visible reasoning and deterministic-tool audit

| Route | Reachability/authorization | Calls observed | Visible arithmetic burden | Interpretation |
|---|---|---|---|---|
| DeepSeek V4.1 Maya-S Max OpenCode | read and bash permitted, shell calculator reachable | 1 read, 0 bash | 29,168 / 67,170 visible reasoning characters on arithmetic lines (43%); 49 explicit equations | Significant mechanical arithmetic substituted for tools; first output-cap segment contained only reasoning; a 172.6× tile undercount survived |
| GLM Maya-L xhigh OpenCode | read and shell permitted | 1 read, 1 shell (hash only) | 12,420 / 35,931 (35%) | Tool availability did not create calculator use; false source absence and wrong residual survived |
| GLM Maya-L low | read and shell offered | 1 read | 220 reasoning characters | Small sample, no extrapolation |
| Qwen Quality OpenCode | OpenCode defaults; project-local overrides absent | No completed Tensor64 A/B yet | Unknown | SCO-341's first Qwen attempt ended `Transport: ECONNRESET` and had an improperly tool-forbidding baseline prompt; invalid comparator |
| Codex Tensor64 agents | Mac native shell, included Codex route | Successful normal shell operations, per-run logs | Not exhaustively scored | Go CLI is reachable from operator shell, not yet proven integrated across all native agent sessions |
| Claude/Opus Stage A | Remote Desktop Commander, sealed packet read | Reported tool metadata within sealed review | Not a raw private reasoning capture | No hidden trace, unknown beyond observed metadata |

**Test actually executed:** existing `tools/t64calc` Go code passed `go test ./...` in the current source checkout (six regression cases in v1 audit; current test runner prints PASS). Direct calculator spot-checks: PI 0.760279 s for 14,795,024 B @19.46 MB/s; 3,452 tiles for 56,557,568 MACs; CDB3 1.196888 measured synthetic tokens/s. Receipt SHA `fd5e70241f561419ff1433614d2b60e7c4877956baeb1f8287194ce3cca15e6a`. A calculator verifies arithmetic only; it does NOT prove complete decoder scheduling or N64 fit.

**A/B remains open:** SCO-341's A1 attempt used an accidental `Do not use tools` sentence and ended after 15m36s with `ECONNRESET`, producing no answer, usage or success. The corrected prompt is stored, and issue `in_review` awaits a healthy Qwen heavy-model slot; no B arm was launched. Acceptance is ≥2/8 more correct answers or ≥25% reduced output/work for equal correctness, with matched 8-question × two-arm × two-rep design. Do not report a calculator productivity win before that test or jam a live Qwen slot.

## Fresh control-plane failure investigation and repairs

Three Runtime issues (SCO-292/303/340) were blocked after two automatic `deliberate_wait_without_target` recovery attempts with `unchanged_source_state_exhausted`. These are **orchestration failures**, not evidence that their physical/ABI task is complete. The supported `pc issue recovery:resolve` owner operation, with exact active action IDs and source-specific HOST next steps, resolved all three Board-owned actions without a secret Board token. Original owners remained Tensor64 Runtime, and the runtime generated new queued/running work. Do not repeat automatic deliberate waits; a successor should either perform the named action or record a first-class non-self-resolving blocker.

SCO-342 was created after the first restack and targeted a paused Claude Tensor64 Lead. Two attempted new owners, Evidence Reviewer and Model Research, failed instantly at `setup_failed`. Detailed run inspection established the precise cause: `Project is private and the actor is not an access member.` Their agents had no right to this project's private workspace; the CLI had allowed assignment but invocation enforced privacy. **Fix applied:** existing Tensor64 Data, verified project member with prior successful SCO-295 runs, was assigned, the Board-owned action resolved, and its new run started successfully. No access grants, Board credentials or model service changes were performed. This is also a concrete lesson for future Paperclip restacks: validate candidate owner *project membership and invokability* before assigning a private project.

## Retrospective actions, acceptance and follow-up

1. **Evidence receipts before status:** require named PHYS/HOST/SIM/ANALYTIC claims, exact input/output hashes, independent postcondition and a complete provenance chain before marking scientific success. Owner: coordinator SCO-342; Nov 7 review checks all G1/G2/G3.
2. **Native tool discoverability and permission:** make `t64calc pi/rate/ledger/macs/rsp/tiles/union` available through shell advice in existing route-specific agent instructions. Do not teach direct-shell agents Desktop Commander quoting. Owner: Model Research SCO-341; gated A/B, no forced Qwen worker.
3. **Private-project membership preflight:** include project access check in restack owner selection. Owner: SCO-342 (Tensor64 Data) to report; platform issue only if broad software correction proven. No global membership broadening.
4. **GPU admission clarity:** owner already approved per-free-4090 teacher work concurrently with a different WRX GPU. Fresh named-GPU lease, driver health and 20 GiB E: floor still apply; current Nov 1 11:08 Pacific check remains. Owner: Tensor64 Training, SCO-339/301/309.
5. **Retire duplicate review rounds:** freeze more model panel synthesis until the trained student text quality and physical export pass or fail. The senior adjudication is a decision record, not a new held-out review.

**Milestones:** Nov 7 (G1/G2/G3 outcome with sources and crosswalk), Nov 14 (SCO-341 A/B result or documented unreachable-slot stop), Nov 30 (trained, coherent 16K physical generation or explicit dense/pivot verdict). No new simulator/job success was claimed by this retrospective.
