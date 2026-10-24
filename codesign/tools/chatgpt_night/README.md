# ChatGPT Web overnight dispatcher (2026-10-24)

Owner 2026-10-24 ~1:5x AM PDT: "Make sure you are dispatching to ChatGPT Web High one prompt every 30 minutes tonight until 9AM and write me a report of the full night of Tensor64. They can include follow up turns to go deeper and benefit from the long context that ChatGPT Web has. You can use it for anything - developing Tick, distillation analysis or strategy, microcode, research, or even cleanup."

- `run_night.sh`: waits for each slot time in `docs/research_notes/chatgpt_night_20261024/MANIFEST.json` (Pacific, 2026-10-24 02:00..08:30, 14 slots), copies that slot's prompt into its own queue dir and runs `zagent/ops/fleet/zd_thread_driver.py` on it in the background (multi-turn thread, High power, class turn defaults capped at 4 for repo-work and 3 otherwise so at most two threads are live). Skips a slot whose queue dir exists (safe to restart). Logs to `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/chatgpt-night-20261024/runner.log`.
- `digest.sh`: rebuilds `digest.md` from MANIFEST + `state/zd/thread-driver.jsonl` + each task's `result.json`, merges a hand-written `findings.md` (synthesis) when present, and publishes it with `owner_report.py` as slug `tensor64-night-20261024`.
- Results: `/Volumes/NVM/AI_Agent_Runtime/state/zd/<task>/` (`turn-N.result.md`, `result.json`); repo-work slots also leave commits on locked worktrees (Lead integrates; never pushed).
- Scripts are bash + jq on purpose (pacing and file glue only, no ecosystem need for Go or Python).
