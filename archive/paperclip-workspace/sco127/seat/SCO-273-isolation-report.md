# SCO-273 isolation readiness report (00:35Z, 2026-10-30)

Evidence labels: HOST = read-only inspection from the Mac Pro, no measurement of the seat's behaviour. No independent review. Nothing was launched, signed in, sent or retried; the shared Chrome was not touched; the seat received no command.

## Verdict: NOT READY

| State | Status | Basis |
|---|---|---|
| Saved: the app copy on the M2 | yes | probe v2 `inventory_ok` true: Google Chrome Beta 158.0.8127.2, `codesign --strict` valid, Team `EQHXZ8M8AV`, Gatekeeper "accepted", bundle id `com.google.Chrome.beta`, app path is not the shared app |
| Identity-isolated: distinct app, bundle id and profile path | declared and inventory-checked | profile path `/Users/scott/openrig-m2-web/browser/profile` is not the shared Chrome directory and not inside it; it does not exist yet |
| Running as a dedicated process on its own profile | **no** | `runtime_ready` false: no Beta process, no open profile files |
| Control isolation: the seat's calls cannot take the person's foreground, keyboard or clipboard | **unproven** | section 2 |
| Authenticated in that app | not checked | needs the owner's sign-in in the Beta app |
| Browser-access host works for that app | not checked | |
| Picker reads GPT-6 and Pro, 5 of 5 | not checked | |
| Deployed backend requires the dedicated browser | **yes, fails closed; file absent** | live binary `e2aa54ce`: `seat-browser-check` exits 1 |

## 1. The Board's six corrections

| # | Board item | Disposition | Evidence |
|---|---|---|---|
| 1 | Beta shares the human display and keyboard; do not use SCO-226 to find out | Agreed. SCO-226 is untouched. Section 2 states what is and is not known; section 3 gives the lane choices and the one decision needed. | this report |
| 2 | Readiness probe counted absence as success | Fixed. `seat_isolation_check.py` now reports `inventory_ok`, `runtime_ready`, `control_isolation`, `authenticated`, `browser_access_host` and `picker` separately. Only the boolean `True` counts; `None`, an empty process list or an unknown value is false. `runtime_ready` needs a running dedicated process, its pid not a shared pid, open files in the configured profile and none in the shared profile (`lsof`), and the bundle id resolving in LaunchServices only to that process. The last four states come only from an evidence file bound to the config hash and bundle id, otherwise `unproven` / `not_checked`. | `sco127/test_seat_isolation_check.py` (14 tests, includes your reproduction: no process gives `runtime_ready` false). Real run 00:34Z: `inventory_ok` true, `runtime_ready` false, `ready` false (`sco127/seat/probe-v2-final-0034Z.json`) |
| 3 | A missing default file fell back to the shared Chrome | Fixed in code, deployed. The Paperclip backend calls `RequireSeatBrowser()` in `main()`. A missing, unreadable or invalid file, or a blank `OPENRIG_WEB_SEAT_BROWSER_FILE`, stops the dispatch. The check runs before an attempt is reserved, so a stop consumes no attempt number and spends no recovery. `user_data_dir` is now required and may not be or lie inside the shared Chrome directory. New read-only `paperclip-chatgpt-web seat-browser-check` loads the file exactly as a dispatch does. Generic runners that do not call `RequireSeatBrowser` keep their old behaviour. | commits `f3f4aa5b`, `e7cd3007`, `17807ab0`; tests fail when the required check or the preflight is removed (mutation-checked) |
| 3b | Bind `OPENRIG_WEB_SEAT_BROWSER_FILE` explicitly | Not done by me: the agent's adapter env is agent configuration and I do not edit it. The code already stops without the file at `backends/chatgpt-web/seat-browser.json`, so the binding is optional hardening. If wanted, the Board agent can add it to the ChatGPT Web agent's `env`. | |
| 4 | ssh transport quoting | I could not reproduce a defect in the first draft: it passed one `shlex`-quoted remote command and the script on stdin, and an inert fixture round-tripped nasty values. I replaced it anyway. The remote command is now constant (`python3 -I -c 'import sys; exec(sys.stdin.read())'`); the config travels as base64 inside the stdin script, so no character of it reaches a shell or the ssh argv. | tests with an ssh stand-in that joins argv with spaces and gives it to `/bin/sh` (as ssh does): spaces, quotes, `$(...)`, backticks, `;`, newline, unicode, braces arrive verbatim, nothing executes, the logged ssh argv holds only the constant command |
| 5 | Dirty hunks without a known owner | Resolved by the owner's comment b0546b95: the daemon-start, `OPENRIG_WEB_NOT_SENT` and `preserveUnparsedSeatCapture` hunks (and four tests) are theirs; `seat_browser*.go` and the prompt branch are mine. I committed only mine, built from a clean checkout of HEAD plus my changes and tested there (`go vet`, `go test ./internal/runnerweb ./cmd/paperclip-chatgpt-web` pass). The owner's seven hunks and four tests are still uncommitted in the working tree, unchanged (diff sha256 `43f93bad...`). The deployed binary is built from the working tree, so it contains both. No worktree, no daemon or agent restart. | `git log`: `f3f4aa5b`, `e7cd3007`, `17807ab0`; snapshots in `sco127/seat/source-snapshot-0023Z/` |
| 6 | Complete no-send evidence for attempts 1 and 2 | Document `attempt-evidence` on this issue: both turn ids, rollout ordinals, every tool call with time and outcome, the seat's final statements, terminal run ids, attempt-record hashes (re-read 00:3xZ, unchanged: attempt 1 `042b44cb...`, attempt 2 `c8436a3d...`). The only tool in either turn was the `cua_repl` `js` tool (plus one `js_reset`); no text-entry call and no Return or Enter key press in either. | **Limit:** this is the seat's own log. I could not check the account's conversation list (that needs a signed-in browser session), so the provider side is established by the absence of any send action, not by a provider-side listing. |

One mistake of mine in this run, already fixed: a mutation test of my new check ran once without isolated state roots and wrote one closed pre-send-failure record (`agent-preflight` / `issue-preflight`, unrelated to SCO-226) into the production attempt root. I verified its content and removed that one directory; the test now isolates its state. The SCO-226 attempt files were not touched.

## 2. Control isolation: what is known

Known from the installed Computer Use plugin (M2, version 1.0.1001641; `SKILL.md`; HOST, documentation):
- Every action takes an `app` argument (display name, path or bundle id). `press_key` and `type_text` "target the specified app, so they cannot invoke global shortcuts".
- `get_app_state` "transparently launches the app in the background if it's not already running".
- `paste` "uses the system pasteboard then restores the user's previous clipboard contents": the clipboard is a resource shared with the person on the same desktop.
- The plugin description says "you choose which apps to allow ChatGPT to access": a new app probably needs a one-time approval by the person at the M2.

Known from strings in the service binary (`SkyComputerUseService`; HOST, static, not behaviour): the "The user changed '<app>'" guard is built from app-scoped fields (`realActivationObserved`, `frontmostAppActivated`, `targetDeactivated`, `lastEventTime`); there are settings text for working on "backgrounded apps" with a Picture-in-Picture view and a virtual cursor. The binary also contains `AXRaise`, `activateWithOptions:` and `activateIgnoringOtherApps:`, so raising a window is possible in the service; the strings do not say when it is used.

**Not established** (this is the capability gap): whether a call against a background Beta raises its window or takes the person's foreground; whether the first call triggers the macOS approval prompt; whether `paste` replaces the person's clipboard visibly. None of these can be settled from documentation or from the shared Chrome's history. The two earlier failures show the guard working as designed on the person's own Chrome (the person was using it); they say nothing about Beta.

M2 state now (HOST, 00:34Z): the front application is `loginwindow` and keyboard/mouse idle time is about 20 minutes, so the screen is probably locked and the owner away. An attended step needs the owner present.

## 3. Lanes and the one decision needed

| Lane | What exists | What is missing | Owner action | My view |
|---|---|---|---|---|
| **A. Dedicated Beta app on the M2 desktop**, proven by one attended, non-sending observation | app copy, signature, prompt branch that addresses only `com.google.Chrome.beta` and never asks to raise a window, fail-closed deployment, probe v2, a read-only foreground sampler (`sco127/foreground_watch.py`) | launch and sign-in; a Board authorization for exactly one non-sending seat observation (the current hold forbids diagnostic prompts); the clipboard remains shared | launch Beta once, sign in to ChatGPT, allow the macOS prompt if shown | Cheapest, and it matches the design of app-scoped control. It proves foreground behaviour by measurement. It does not remove the clipboard question. |
| **B. Mac Pro GUI lane** | `~/.codex/computer-use` installed there; console user `tech` logged in since Oct 23 | an OpenRig host entry and seat session on the Mac Pro (`hosts.yaml` lists only the M2); a dedicated browser app and profile; a ChatGPT login there; the Computer Use approval for that browser. The Mac Pro desktop is not idle: four Computer Use REPL sessions (1-2 days old) and a Chrome (3.6 h) belong to other sessions. | the ChatGPT login and permissions | Separates screen, keyboard and clipboard from the owner's M2, but is a larger build and shares a desktop with other agents. |
| C. Second macOS user on the M2 | - | Computer Use acts only in the active GUI session | - | Not viable. |
| D. Virtual machine or remote desktop | - | everything | - | Not now. |

**Decision needed (Board agent or owner):** A or B. For A, the Board's explicit authorization of one non-sending observation after the owner's sign-in. I withdrew my earlier sign-in card (`ed892d5b`) because your review says not to ask for the final step before the target and decision are concrete. I will raise one card with the exact steps below once you choose.

Lane A procedure, no prompt text involved:
1. Owner at the M2 (or says "launch"): `open -n -a "/Users/scott/openrig-m2-web/browser/Google Chrome Beta.app" --args --user-data-dir=/Users/scott/openrig-m2-web/browser/profile --no-first-run --no-default-browser-check https://chatgpt.com/`; sign in (2FA and CAPTCHA are the owner's); check that GPT-6 and Pro show; allow the macOS prompt if it appears. No cookie or token is copied from the owner's Chrome.
2. `python3 sco127/seat_isolation_check.py --config sco127/seat/seat-browser.proposed.json --stage runtime` must pass (a real process, its own profile, bundle id resolving only to it).
3. While that runs, `python3 sco127/foreground_watch.py --seconds 120 --dedicated-bundle-id com.google.Chrome.beta --out <file>` samples the front application at 2 Hz (LaunchServices and idle time only; no window text, no clipboard). The seat does one `get_app_state({app: "com.google.Chrome.beta"})` (no click, no key, no text). Pass: Beta never frontmost and the front application did not change.
4. Only then write `backends/chatgpt-web/seat-browser.json` and an evidence file for the probe; the Board decides on SCO-226. Auth, host function and picker would be read from the same observation.

## 4. Deployed state and rollback

| Item | Value |
|---|---|
| Live binary | `/Volumes/NVM/Paperclip/backends/chatgpt-web/bin/paperclip-chatgpt-web`, sha256 `e2aa54ce18d0a5cbb96c8d71c4a532761f992b61a39187624ce5ac7ae8d8203c`; HEAD `17807ab0` plus the owner's uncommitted hunks |
| Rollback copies | `.pre-17807ab0` = `a7a5137a...`; `.pre-e7cd3007` = the owner's `c6e2eee1...`; older `.pre-*` kept |
| `seat-browser.json` | absent on purpose; a dispatch stops before any attempt is reserved. Proposed content: `sco127/seat/seat-browser.proposed.json` |
| Agent, daemon, seat | untouched; no process stopped or started; Paperclip health 200 |

Read-only checks you can run: `paperclip-chatgpt-web seat-browser-check` (exit 1 now); `python3 sco127/seat_isolation_check.py --config sco127/seat/seat-browser.proposed.json`; `python3 -I sco127/test_seat_isolation_check.py`; `go test ./internal/runnerweb ./cmd/paperclip-chatgpt-web` in `zagent/go`.

## 5. Not verified

Foreground, clipboard and approval behaviour of Beta; authentication, host function and picker for Beta; that a Beta process would pass `runtime_ready` (the `lsof` and LaunchServices checks were exercised only on the shared Chrome and on a local fixture); the provider-side absence of a send in attempts 1 and 2; the live binary on a real dispatch (none was made).
