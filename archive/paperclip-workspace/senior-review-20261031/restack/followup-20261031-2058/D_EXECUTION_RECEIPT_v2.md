# Tensor64 restack v2: verified mutations, 128-row crosswalk, recovery and rollback

**Operator:** owner-authorized senior reviewer via connected Remote Desktop Commander on `Scotts-Mac-Pro.local` and supported authenticated native Paperclip CLI; no Board credentials were read or used. This is a chronological follow-up to the earlier SCO-335 `senior-restack-execution-receipt-v1`, which remains unchanged. All changes are scoped to Tensor64 issue records; original six review reports, source captures and old crosswalk are preserved.

## First pass: immutable historical restack

The earlier senior reviewer already implemented the 125→127 initial restack (SCO-292/303/335 ownership/status and priority, new SCO-339/340 and cross-project SCO-341, low-priority teacher deferrals, cancel SCO-330, original complete 127-row crosswalk, original rollback). SCO-342 was then created separately, bringing the live project to **128**. No original work was duplicated, and the original 125 baseline cannot be accurately described as the new before snapshot.

## This turn's verified operator mutations

| Issue | Source prior state | Supported operation | Immediate verified effect | Later scientific/continuation status |
|---|---|---|---|---|
| [SCO-303](https://Scotts-Mac-Pro.local/SCO/issues/SCO-303) | blocked, high, Runtime, Board action `c673c633-e43f-4d47-9130-4d494b17e271` exhausted | `pc issue recovery:resolve --outcome restored --source-issue-status todo` with exact action and named CPU-only next step | action resolved `handed_back`, status todo; actual Tensor64 Runtime run `27cfc498-2742-47a1-8ea7-ef2387b0f1ff` launched | New compiled joint Engram/MoE replay prototype and tests, source-only; issue moved `in_review`. G3 real ROM, fit and latency **UNMEASURED**; follow-on hand-back anomaly remains |
| [SCO-292](https://Scotts-Mac-Pro.local/SCO/issues/SCO-292) | blocked, critical, Runtime, Board action `da3c631c-82de-4a9b-b533-8161327bc44e` exhausted | Same supported recovery operation; exact pre-boot ROM readback and 5×128 trained-text follow-on | original action resolved `handed_back`, issue returned todo and Runtime work was queued/attempted | No physical/model run. A **new** exhausted Board recovery `2ce90c44-cea8-4cef-9dfe-5e79dc7fa04d` reblocked the issue at 04:10:31Z; G1 UNMEASURED. Do not claim permanent unblock |
| [SCO-340](https://Scotts-Mac-Pro.local/SCO/issues/SCO-340) | blocked, high, Runtime, Board action `a68c432a-e305-4bf8-a46e-24c9488c8ec6` exhausted | Same supported recovery operation; precise independent packed/RSP CPU-only parity next step | action resolved `handed_back`, Runtime run queued and then active | New discriminating 704-value quantization regression and five passing tests; packed full-model parity still OPEN. New recovery `d7b089b7-0341-4e65-987d-009351f7f860` observed agent-owned after hand-back; don't loop it |
| [SCO-342](https://Scotts-Mac-Pro.local/SCO/issues/SCO-342) | blocked, medium, paused Tensor64 Lead, Board recovery `c11727e9-40d5-49d8-b7f6-d4dd6110b986` | Raised priority to high; attempted reassign Evidence Reviewer, then Model Research; both supported restores accepted but runs failed `setup_failed` | Exact run errors: `Project is private and the actor is not an access member.` These attempted owners were **not authorized members**, so setup never ran | Finally reassigned to **Tensor64 Data**, a pre-existing authorized member with successful prior SCO-295 runs, no permission grant. Resolved latest Board action `6922a94a-e896-4d2a-8285-de59b77f5b93` → `restored`; real authorized run `ff952cf2-027d-4f0a-87d2-79eda22911ac` started and published gate ledger (SCO-342 report); no new model/console run. Bounded coordinator deliverable marked done at 04:10:06Z, scientific gates stay UNMEASURED |

The two uninvokable-owner attempts are preserved as negative execution receipts, not wiped from history. Evidence Reviewer incidentally entered `error`; no forced restart was used. We did not add users/agents to private-project membership. No Board key was disclosed. Original Tensor64 data/access and unrelated project sessions were preserved.

## Current crosswalk and counts

The **complete 128-row**, source-linked follow-up before/after crosswalk is `CROSSWALK_tensor64_followup_128.json` with Markdown mirror `CROSSWALK_tensor64_followup_128.md`, published as SCO-335 `senior-restack-crosswalk-v2`. Before is the 128-row read-only project snapshot taken around 04:02–04:04Z on Nov 1; after is a later live snapshot, not a retroactive claim that all agent activity has stopped. Every row shows issue identity, title, Goal, status, priority, agent owner and observed mutations, with the unchanged 127-row historical v1 crosswalk retained. Historical blocked-by edges carry an explicit **not freshly verified** qualifier. No issue IDs were added or lost in these follow-up snapshots.

At the first follow-up snapshot: 97 done, 19 cancelled, 9 blocked, 2 in_review, 1 in_progress. At 04:11Z, agent activity additionally reached 98 done, 19 cancelled, 6 blocked, 3 in_review, 2 in_progress; these counts are observations, not an assertion that the remaining gates passed. **One private Project with five designated Goals**; seven historical issues lie outside those Goal IDs (4 with null Goal and 3 linked to the broader company Goal). They were preserved intentionally. Original six primary reviews and previous A/B/C/D documents stayed byte-identical; no raw GPU/OpenCode transcript was published.

### New source receipts after recovery

- SCO-303 `sco303_memory/build_integration/joint_replay/REPORT.md`: real-Engram+10-expert routing prototype compiles and rejects malformed indices/banks; incomplete integration and no physical timing.
- SCO-340 `sco340/PROGRESS.md` (sha256 `d4b83e05d1de319f1960b0d7192089b512d3bb2ee0c610b0ae7a118f23213cb9`): rounded reciprocal discriminating 704-value quantization fixture, five compiled checks pass, full ABI remains unresolved.
- SCO-342 `report` document: G1/G2/G3 all UNMEASURED; coordinator initially marked crosswalk FAIL because only old 127-row artifact was available. **This operator generated and published the missing 128-row follow-up crosswalk separately; the older coordinator snapshot is retained as a historically accurate initial check.**
- Go deterministic calculator `tools/t64calc`: local tests passed and direct PI/RSP/tiles arithmetic checks verified. Receipt `cal...` SHA `fd5e70241f561419ff1433614d2b60e7c4877956baeb1f8287194ce3cca15e6a`. The calculator is a HOST accounting tool only.

## Recovery, reversibility and live jobs

- Reversible operator mutations: SCO-342 priority/owner/description, issue statuses derived from resolving Board-owned actions; original JSON `before/SCO-N.json` and `before/SCO-N.recovery.json` plus `before/tensor64_issues.json` are saved under `restack/followup-20261031-2058/`. A separate `SCO-342.before.description.md` preserves the exact original description. The prior v1 rollback recipe and its mutation log are unchanged.
- A **blind** rollback now would erase new agent work or reinstate a paused/nonmember owner. To revert, fresh-read each issue and active recovery, stop or finish any *Tensor64-only* running checkout through supported operations, restore SCO-342 description/owner/priority only if a verified eligible agent is selected, and use supported recovery resolution for genuine Board-owned issues rather than manipulating protected Board state. Verify one mutation at a time; never reset other agents' checkouts, private access, hardware, SC64 lock or Git working tree. Original closed review evidence must not be altered.
- We did **not** cancel/interrupt any Tensor64 live run, change GPU assignment, launch a model evaluator, touch SC64, manipulate power/fans, restart Paperclip or deploy code. An already-idle Runtime agent resumed after action resolution, produced source evidence, and later re-entered the Paperclip liveness issue. This is an execution-restack result, not a claim that the full 30-day plan has finished.
- Pending explicit platform issue: Runtime's repeated `deliberate_wait_without_target`/`disposition_recovery_retry_stale` trap (SCO-292/303/340). No further blind retries until the source issue has a genuine new disposition or the platform hand-back route is repaired. SCO-339 remains bounded by WRX health/admission and SCO-341 by Qwen slot.

## Audit metadata

Before issue snapshot SHA: `dbe6cbe20b8222154bd6f37ca7f160e5db1f8bf268d26f94818ceded49217afd`.

After issue snapshot SHA: `69000cce5fac0cd9034743f61d72dafe45146bd447c2ec9b7a7ec0d4527510c5`.

Complete 128-row JSON SHA: `855cbe084bef726e0283b7d15198625fae2ceca8247c3a0f93406d68a5f453c5`.

All local artifacts: `/Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/restack/followup-20261031-2058/`. User links use HTTPS .local. This receipt records only effects independently observed in live Paperclip and pinned sources; Board policies and project privacy remain enforced.
