# NAR tools-disabled transport and admitted non-Claude Q&A routes — audit

**Date:** 2026-11-25 (audit date; note filename uses the assigned date)
**Bead:** t-qa.4 (parent t-qa P0, store /Volumes/NVM/Beads)
**Lane:** t64-nar-route (`/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/t64-nar-route/`)
**Scope:** read-only audit. No hardware, no GPU, no service restarts, no admission decisions.

## Verdict

**NAR does not expose a provider-level tools-disabled/isolated transport.** The
standalone NAR adapter (`StandaloneNAR`) invokes the shared-daemon Codex app-server
with `--sandbox read-only --web-search disabled` and passes `dynamicTools: []` and
`capabilities: { goals: false, dynamicTools: false }` to the driver. It does **not**
disable provider built-in tools. The receipt attests `provider_builtins_disabled: false`.
The smallest compliant path is the **local tool-free HTTP invoker**
(`LocalChatInvoker`), which sends exactly one user message with no tools, no system
text, no conversation history, and no reasoning content, and attests
`provider_builtins_disabled: true`.

**Recommended option:** keep t-qa authoring on the local tool-free HTTP routes
(`local-sabi-author/glm-critic`, `local-deepseek-author/glm-critic`, and the
Sabi→DeepSeek-Maya-S critic variant). Do not treat the NAR/Codex transport as a
tools-disabled route. Do not bypass the stale-gate or the same-family labeling.

## Question 1 — Does NAR expose a provider-level tools-disabled/isolated transport?

**No.** Evidence:

- `experiments/convention_curriculum_v1/factory_v1/internal/factory/nar_codex.go:48-51`
  invokes `/opt/homebrew/bin/node /Volumes/NVM/Paperclip/master/packages/paperclip-runner/scripts/run-standalone-codex.mjs`
  with `--sandbox read-only --web-search disabled`. Only `codex/gpt-6-luna` and
  `codex/gpt-6.1-terra` are allowed (line 26); local Qwen is refused (line 27).
- `nar_codex.go:62` attests
  `Isolation{FreshContext: true, WebSearchDisabled: true, DynamicToolsDisabled: true, ProviderBuiltinsDisabled: false, Sandbox: "read-only", WorkingDirectory: scratch}`.
- `README.md:14` states explicitly: "The Codex adapter uses the existing standalone NAR:
  a fresh thread, empty scratch working directory, read-only sandbox, disabled web search
  and disabled dynamic tools. **Provider built-in tools are not disabled.**"
- The shared-daemon path in
  `/Volumes/NVM/Archive/Paperclip-20261119/master/packages/paperclip-runner/src/standalone/codex-standalone.ts:269-277`
  passes `conversationMode: "direct"`, `baseInstructions: ""`,
  `includeSkillInstructions: false`, `includeCollaborationModeInstructions: false`,
  `dynamicTools: []`, `capabilities: { goals: false, dynamicTools: false }`,
  `sharedDaemonSandbox: sandbox` (default "read-only"), `sharedDaemonWebSearch: webSearch`
  (default "disabled"), `approvalPolicy: "never"`.
- The driver's `#providerDynamicTools()` (`codex-app-server-driver-impl.ts:187-189`)
  returns `[]` when `dynamicTools` capability is false. The thread config uses
  `createSkilllessCodexThreadConfig` with `project_doc_max_bytes: 0`,
  `web_search: "disabled"`, `"features.hooks": false`
  (`codex-app-server-driver-impl.ts:295-302, 705-716`).
- `SKILLLESS_BASE_CONFIG` (`codex-security-config.ts:185-194`) disables
  `skills.include_instructions`, `include_apps_instructions`, `features.apps`,
  `features.plugins`, `features.multi_agent`, `features.memories`,
  `features.image_generation`. Note: `include_collaboration_mode_instructions: true`
  in the base config is overridden to `false` in the shared-daemon path.
- The isolated path (`createIsolatedCodexAppServerArgs`,
  `codex-security-config.ts:253-370`) sets `--disable image_generation` and
  `web_search="disabled"` when `disableWebSearch` is true, but it is **not** the path
  NAR uses. NAR uses the shared-daemon path.
- The pipeline isolation check (`pipeline.go:974`) requires
  `FreshContext + WebSearchDisabled + DynamicToolsDisabled + Sandbox == "read-only" + WorkingDirectory match`
  but does **not** require `ProviderBuiltinsDisabled`.

**Smallest compliant path:** the local tool-free HTTP invoker.
`LocalChatInvoker` (`local_chat.go:67-79`) sends exactly one user message with no tools,
no system text, no conversation history, and no reasoning content. It attests
`ProviderBuiltinsDisabled: true` (`local_chat.go:305`). The wire body is a single
`{"model": ..., "messages": [{"role": "user", "content": prompt}], "max_tokens": ...}`
(`local_chat.go:136-152`).

## Question 2 — Which non-Claude routes are actually admitted for Tensor64 Q&A authoring?

From `routes.go` (`knownModel`, `RouteBinding.Validate`, `ID`, `ReviewClass`,
`sabiSelfReview`) and `README.md`:

| Route ID | Author | Critic | Review class | Status |
|---|---|---|---|---|
| `local-deepseek-author/glm-critic` | `local/deepseek-v4.1-flash` | `local/glm-5.3-flash` | cross-family | admitted |
| `local-sabi-author/glm-critic` | `local/w680-sabi-noema` | `local/glm-5.3-flash` | cross-family | admitted |
| `local-sabi-author/sabi-critic-owner-approved` | `local/w680-sabi-noema` | `local/w680-sabi-noema` | same-family (owner-approved 2026-11-10) | admitted, labelled same-family |
| `luna-terra` | `codex/gpt-6-luna` | `codex/gpt-6.1-terra` | same-family (fallback) | admitted, labelled same-family, not independent admission |
| `local-sabi-author/deepseek-maya-s-4090-critic` | `local/w680-sabi-noema` | `local/deepseek-v4.1-flash-maya-s-4090` | cross-family | admitted (qa-panel-review) |

**Not admitted / unavailable:**

- `native-fleet/qwen@qwen3.8-27b-3090` — catalog-recognized (`routes.go:26-27`) but
  unavailable: `nar_codex.go:27` refuses with "NAR local Qwen transport unavailable:
  existing 3090 route not connected".
- Claude/Sonnet/self-review combinations — rejected (`routes.go:64-66`,
  `README.md:12`).
- Qwen/GPT cross-family binding — recognized but Qwen invoker not implemented
  (`README.md:12`).
- Historical v1 Luna/Sonnet plans and receipts — preserved but cannot execute
  (`README.md:12`).

**Evidence locators:**

- `routes.go:20-40` — `knownModel` catalog (7 models).
- `routes.go:52-74` — `RouteBinding.Validate()` (same-family prohibition except
  Luna/Terra fallback and sabi self-review; local model cross-family critic rules).
- `routes.go:79-81` — `sabiSelfReview()` (owner selector 2026-11-10).
- `routes.go:82-96` — `ID()` (route ID strings).
- `routes.go:97-101` — `ReviewClass()` (same-family vs cross-family).
- `README.md:12` — "The explicit Luna/Terra fallback is **same-family** review, not
  independent admission... Claude, Sonnet, self-review and other same-family combinations
  are rejected."
- `README.md:14` — NAR adapter description (provider built-in tools not disabled).
- `README.md:18-58` — local cross-family cutover (DeepSeek→GLM, Sabi→GLM, Sabi→DeepSeek-Maya-S).
- `README.md:60-93` — evaluation-only correctness authoring (qa-panel prepare/validate/author/collect/review).
- `qa-panel-author/main.go:174` — Sabi author ModelRequest (`local/w680-sabi-noema`,
  `local/w680-sabi`, qwen family, author role).
- `qa-panel-author/main.go:214-222` — Sabi endpoint/model env checks and
  `T64_SABI_SLOTS=4`.
- `qa-panel-author/main.go:266-267` — `LocalChatInvoker{PoolDir: factory.DefaultLocalPool}`
  with 4 workers.
- `qa-panel-review/main.go:97` — DeepSeek Maya-S critic ModelRequest
  (`local/deepseek-v4.1-flash-maya-s-4090`, `local/deepseek-maya-s`, deepseek family,
  critic role, author family qwen, author model `local/w680-sabi-noema`).
- `qa-panel-review/main.go:153` — `LocalChatInvoker{DisableThinking: true}`.
- `local_chat.go:92-133` — `endpoint()` switch (author/critic/sabi/maya-s/glm routing).
- `local_chat.go:154-305` — `Invoke()` (one user message, no tools, attests
  `ProviderBuiltinsDisabled: true` at line 305).
- `pipeline.go:974` — isolation check (does NOT require ProviderBuiltinsDisabled).
- `pipeline.go:1221-1253` — route-transition code (DeepSeek→Sabi cutover, immutable
  `route-transition.json` / `route-transition-sabi.json`).

## Question 3 — Receipt evidence

Receipts under `/Volumes/NVM/Tensor64-Private/working/qa-pilot/`:

- **6,345 receipts** with `provider_builtins_disabled`: **2,029 true** (local tool-free
  HTTP routes), **4,316 false** (NAR/Codex routes).
- `p2-luna-terra-v1/units/g1-624748/ultra/calls/author-v0/receipt.json` —
  `provider_builtins_disabled: false`, `codex/gpt-6-luna`, `critic_family: same-family`.
- `shard1-w4/run/run-report.json` — routes = `local-sabi-author/glm-critic` (232 concept_units,
  560 drafts, 8 critic_accepts, 164 held_units, 2,001,527 tokens known) and `luna-terra`
  (270 concept_units, 876 drafts, 685 critic_accepts, 199 held_units, 29,826 tokens unknown);
  `admission: not_admitted`, `native_compile: not_run`.
- `p2-luna-terra-v1/run-report.json` — 15 requested, 15 available, 6 unit_results;
  routes = `luna-terra` (6 concept_units, 40 drafts, 36 critic_accepts, 2 held_units,
  785,273,282,121 wall nanos, usage unknown); `admission: not_admitted`, `native_compile: not_run`.
- `shard2-run-v2/s2-r-g1-1112357` — `provider_builtins_disabled: true`,
  `local/w680-sabi-noema`, cross-family.
- `critic-calibration-sabi-v1` first/retry — `provider_builtins_disabled: true`,
  `local/w680-sabi-noema`.
- `shard1-w4/author-v0` — `provider_builtins_disabled: false`, `codex/gpt-6-luna`.
- `shard1-w4/qa-critic-pass-v4-sabi` — `provider_builtins_disabled: true`,
  `local/w680-sabi-noema`, cross-family, endpoint `http://10.0.0.101:19129/v1/chat/completions`.

## Recommended option

**Option 2 (keep authoring blocked on NAR) is not required.** The local tool-free HTTP
routes are admitted and tool-free. The recommended path is:

1. **Keep t-qa authoring on the local tool-free HTTP routes**
   (`local-sabi-author/glm-critic`, `local-deepseek-author/glm-critic`, and the
   Sabi→DeepSeek-Maya-S critic variant). These attests `provider_builtins_disabled: true`.
2. **Do not treat the NAR/Codex transport as a tools-disabled route.** It attests
   `provider_builtins_disabled: false` and does not disable provider built-in tools.
3. **Do not bypass the stale-gate or the same-family labeling.** The Luna/Terra fallback
   is same-family review, not independent admission. The Sabi self-review is owner-approved
   but labelled same-family.
4. **Do not attempt to build a provider-level tools-disabled NAR transport** as the
   smallest compliant path. The local tool-free HTTP invoker already exists and is admitted.
   Building a new NAR transport would be a larger change with no clear benefit.

## Flip finding

The question card's flip finding — "a provider config or receipt showing tools disabled
per request on an admitted route" — is **not** present for the NAR/Codex transport.
The only receipts showing `provider_builtins_disabled: true` are the local tool-free HTTP
routes. The NAR/Codex transport receipts all show `provider_builtins_disabled: false`.

## Decision delta

`shift` — the belief "no provider-level tools-off control exists today, so t-qa authoring
stays blocked" is refined: no provider-level tools-off control exists in NAR, but t-qa
authoring is **not** blocked — it is admitted on the local tool-free HTTP routes.
