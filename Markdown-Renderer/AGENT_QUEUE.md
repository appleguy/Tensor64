# Historical snapshot — Tensor64 Markdown Renderer Paperclip queue

This 2026-11-03 queue and its issue/run references are retained as historical context; the queue is not an active Tensor64 work ledger.

Updated 2026-11-03 03:10 Pacific. This is an **existing Tensor64 project** in Paperclip, not a new mission, lead, or replica.

## Active work

| Issue | Owner | Status at queue creation | Objective |
| --- | --- | --- | --- |
| [SCO-488](https://Scotts-Mac-Pro.local/SCO/issues/SCO-488) | Tensor64 Lead | Blocked, but a native run still active | English visual acceptance and integration, without passing PNGs to its text-only DeepSeek backend |
| [SCO-489](https://Scotts-Mac-Pro.local/SCO/issues/SCO-489) | Tensor64 Runtime | In progress, native run active | Reproduce/fix unmatched-link quadratic parsing and offscreen overdraw, sanitizers, bounded memory and regression fixtures |

A previously diagnosed issue caused Lead `adapter_failed` loops when DeepSeek without a vision encoder was sent a PNG. A separate Paperclip integration agent set its model modalities to **text-only**, preserving the existing session. Do **not** reintroduce image input or restart the provider casually.

## FIFO, per-agent backlog

The next issues are actual assigned Paperclip `backlog` objects, **not** six parallel launches:

| Queue | Agent | Issue | Prerequisite(s) | Deliverable |
| --- | --- | --- | --- | --- |
| R1 | Runtime | [SCO-497](https://Scotts-Mac-Pro.local/SCO/issues/SCO-497) | SCO-489 done | 3/4/5/7-font Pareto experiment: compressed bytes, style quality and high-res receipts |
| R2 | Runtime | [SCO-498](https://Scotts-Mac-Pro.local/SCO/issues/SCO-498) | SCO-497 done | Compact optional RGB565 sink, clipping/alpha tests, analytically costed future N64 framebuffer |
| R3 | Runtime | [SCO-499](https://Scotts-Mac-Pro.local/SCO/issues/SCO-499) | SCO-498 done | Bounded incremental Markdown/LLM streaming with chunk-invariance and adversarial stress tests |
| L1 | Lead | [SCO-500](https://Scotts-Mac-Pro.local/SCO/issues/SCO-500) | SCO-488 **and** SCO-489 done | Frozen English Tensor64 Markdown corpus, objective screenshot/hash/overflow acceptance |
| L2 | Lead | [SCO-501](https://Scotts-Mac-Pro.local/SCO/issues/SCO-501) | SCO-500 **and** SCO-497 done | Measured smallest viable rasterizer choice (MCUFont vs small alternative), preserve good readability |
| L3 | Lead | [SCO-502](https://Scotts-Mac-Pro.local/SCO/issues/SCO-502) | SCO-501 **and** SCO-498 done | Integration API and realistic host/CROSS/N64 resource budget; no physical-console claim |

No two simultaneously launched tasks for an agent. Owner direction: prioritize **high-quality English, small source and font footprint, actual working output**; don't let process ceremony supplant renderer progress.

## Queue promotion policy

`tools/queue_guard.py` performs a bounded, fail-closed **local** pass. It does **not** run models. It is allowed to promote at most one `backlog` issue to `todo` per agent, *only* when:
1. Every listed prerequisite has `done` status, verified from current Paperclip state.
2. The assignee is `idle` and lifecycle `ready` (not paused/error).
3. No other assigned `todo` issue is pending for the same agent; existing open issues are also checked for live execution before any promotion.
4. The target remains `backlog` in a fresh read and has the expected assignee/project.
5. No conflicting active `queued`/`running` Paperclip heartbeat is detected for that agent.
6. A bounded monitoring window has not expired. The guard will never pause, kill, resume, recreate or switch a model/provider, reset a session, release a lease, or mutate issue comments.
7. If anything is uncertain, it records an issue/queue warning and **does not mutate**.

The guard uses the pre-connected Paperclip CLI over its existing board authentication. No credentials are embedded in repository files or process command lines. Its local launchd job is a **temporary** 10-minute interval monitor ending at **2026-11-03 noon PST**; time must be extended explicitly later. The hourly ChatGPT automation independently checks blocked/stale agents and reports outcomes; it is advisory, not a second queue writer.

## Runtime and monitor verification

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
python3 Markdown-Renderer/tools/queue_guard.py  # defaults to dry-run; no issue mutation
make -C Markdown-Renderer test demo
```

Local receipts (outside Git): `/Volumes/NVM/AI_Agent_Runtime/state/markdown_renderer_guard/`. See guard JSONL and launchd stdout/stderr. Every promoted issue must be re-read and checked; a silent `todo` status is not proof of a successful model run.

## Known limitations / escalation

- Current SCO-488 is marked blocked despite an apparently active NAR session, so it requires a real settlement/review before any L1 successor is promoted.
- Paperclip/agent code has previously survived SIGTERM by rejoining but also experienced repeated server shutdowns. Do not assume `running` means useful model progress; inspect run IDs, last provider message, tool completion or file diffs.
- If a plan quota, provider conflict, native session divergence or unreachable Paperclip API is observed, record a concise blocker in the issue and alert the owner rather than launching duplicate heavyweight inference.
- The current Mac-host baseline remains: `make test demo` PASS; 1920×1080 PNG matches reference SHA256 `7ae3f2ba...`, 707 glyphs, zero clipped runs, zero overflow, ~1.25ms/page over 100 passes. These are host observations only.


## 2026-11-03 06:35 PST: Runtime adapter incident and in-place repair

- **SCO-489 is now blocked, not in progress.** Its original native run 529558ec-2280-4c76-8db3-1e768cf6c16a failed at 06:26:10 PST. Subsequent retries exhausted the bounded retry budget by 06:30:05 PST. The Runtime agent status was error; no fresh live run was present.
- Independently read the persistent GLM OpenCode session `ses_65bbaab03e751251c917c690ec`. Its last productive assistant/tool work at 06:26 PST called an image-reading tool, followed by exact provider error `provider.invalid-request: this server was started without the vision encoder`. The same error recurred on each rejoin and compaction. This was a **model input-capability mismatch**, not a C renderer crash or provider outage.
- **Repair applied without dispatching a run:** in `/Volumes/NVM/Paperclip/backends/opencode-glm-medium/config/opencode/opencode.json`, the *existing* `maya-metal/glm-5.3-flash-maya-l` model now declares `attachment: false` and `modalities: {"input":["text"],"output":["text"]}`. An authenticated `POST http://127.0.0.1:19403/api/location/reload` returned **HTTP 204**; subsequent `GET /api/location` returned **HTTP 200**. The live Maya Metal process PID 38482 remained running. No provider restart, native-session reset, or NAR prompt was made. This matches the prior proven fix for the Lead's text-only DeepSeek backend.
- Future Runtime work must **never submit PNG/image parts** to the text-only GLM backend. Use objective PNG hashes, `file`, `sips`, geometry and host-tool metrics; route subjective image inspection to a vision-capable reviewer or the owner.
- **Avoid external owner-side Paperclip comments to SCO-489 without a wake review:** `server/src/services/issue-comment-wakeup.ts` intentionally considers comments on `blocked` issues wakeable. A routine comment could create another native input turn, contrary to the no-duplicate-prompt requirement. This diagnostic is recorded durably here without waking anyone. A controlled integration owner can later reconcile the now-idle native session and settle/rejoin SCO-489 once, with no replay, preserving its uncommitted `renderer.c`, `markdown.c`, and test edits. The issue must not be marked done merely because the model metadata was corrected.
- **Lead:** SCO-488 completed native run `9ee7e813` successfully at 05:38 PST, committing `5b6b7fbc`. The issue remains blocked pending Runtime and the owner's scrolling/paging choice. A separate legacy run `e66650aa` remains queued but unstarted; do not emit a second prompt. SCO-497 through SCO-502 remain assigned in backlog.
- **Independent HOST checks:** `make test demo` passes (native C PASS, 10 Python tests), reference 1920x1080 PNG SHA-256 `7ae3f2ba1509db5f58159f57402528607a37eaf20a19249f789af27d1b94089c` unchanged, 707 glyphs/23 lines/0 clipping/0 overflow. The guard's eight unit tests pass. Five existing `build/cross/*.o` files are **MIPS-III big-endian relocatable objects**, not a physical N64 run. No physical console test or new N64 speed result was obtained.
- The queue guard has completed 20 launchd runs, last exit code 0, latest 06:27 PST, no stderr, zero production promotions while SCO-488/489 remain unfinished. Tests demonstrate at most one per agent per pass. The local guard remains the **only** queue promoter.


## 2026-11-03 08:28 PST: Runtime committed, redundant wake safely retired

- **Runtime SCO-489 work passed and committed** as `f3122383` at 07:53 PST: bracket-link lookahead is now linear on repeated unmatched opening brackets, and paragraphs over 32 KiB no longer abort the whole rendering. Original native heartbeat `7fdcc96f-eec6-4afc-896b-fe5abd0a177e` **succeeded** at 07:59:15 PST. Its final receipt includes native C, Python 10/10, ASan/UBSan, and MIPS cross-object results. See the exact commit and issue comments.
- **Why the finished issue reappeared as `todo`:** final completion comment `bcdaac60-6f2b-465c-a7b2-2d3a009ec8fe` was attributed to the *board user*, not the native agent/run. The comment wakeup created **legacy** heartbeat `3ff37d62-fe08-450b-9ce8-d14ace2a33bd` for the completed issue. This run was queued but **never started**. Without intervention it could have sent a duplicate prompt to the same native session.
- **Narrow repair completed:** independently verified the issue was `todo`, the queued run was from the completion receipt with `startedAt=null`, the preceding run succeeded, and the underlying native OpenCode session had reached idle at 07:59:10 PST. Set **only SCO-489** to `done` via the preauthenticated Paperclip CLI with *no new comment*. Then used the board's supported single-run cancellation endpoint to cancel **only** redundant, never-started run `3ff37d62…`. HTTP **200**; reread confirmed run `cancelled` and issue `done` with no execution/checkout run. No model prompt, provider restart, or session interruption; **no successor issue manually promoted**.
- **Fresh HOST acceptance independently passed:** `make -C Markdown-Renderer test demo` yields native C PASS, Python 10/10, 23 lines, 707 glyphs, zero clipping/overflow; 1920×1080 PNG exactly matches committed SHA256 `7ae3f2ba…4089c`. A 100-run host benchmark averaged **1.259 ms/page**, without PNG encoding. These are host measurements, not physical N64 evidence. Existing `build/cross/*.o` files are big-endian MIPS-III relocatables, **CROSS objects only**, not a linked N64 ROM.
- **Lead's product choice is now fixed:** the owner instructed SCO-488 at 08:11 PST to use **extra measures plus paging**. Measure each answer, split it into screen-fitting pages, and provide next/previous buttons and a conditional page indicator. One-page answers show no navigation. SCO-488 is `todo` with a previously queued, never-started run `e66650aa…`; **do not cancel this legitimate request or inject another prompt**. Paging implementation remains uncommitted.
- **Guard health:** 31 scheduled local launchd runs as of 08:22 PST, latest exit code **0**, stderr empty and no premature promotions. Read-only guard check at 08:26 PST correctly refused R1/SCO-497 because Runtime agent status is `running` due to separately active SCO-303 N64 memory-fit heartbeat (`9e453a7f…`). Lead is also occupied by SCO-396 (`47012157…`, reconnecting); SCO-488 remains unfinished. **The local guard remains the only successor promoter.** SCO-497 through SCO-502 remain in `backlog`.
- **Operational concern:** Paperclip comments may requeue completed agent work if the agent posts a completion receipt under board credentials. Prefer run-scoped agent attribution for future receipts, or set the final done status only after board-authored commentary. Avoid new monitoring comments that could wake completed issues.
- Do not force agent status idle, cancel unrelated SCO-303/SCO-396 runs, or bypass the guard. Resume renderer successors when the owners become genuinely free.
