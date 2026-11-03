# Tensor64 Markdown Renderer: durable Paperclip execution queue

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
