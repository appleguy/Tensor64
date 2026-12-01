# Tensor64 Lead bootstrap state

Date: 2026-11-21

## Session and migration

- Native Codex thread and provider session: `01a1fff8-1fdd-7a83-90b1-71e280ddd47e` (environment CODEX_THREAD_ID / CODEX_SESSION_ID; `logs/BOOTSTRAP_CODEX.jsonl` thread.started). Short reference: `01a1fff8`.
- This bootstrap's parent process is `codex exec` with `-m gpt-6.1-terra`, `model_reasoning_effort="medium"`, and `model_auto_compact_token_limit=200000`. These are observed launch arguments, not independent runtime readback of effective settings or proof of persistence.
- `com.tensor64.codexrc` is running under launchd; `run-remote-control.sh` independently supplies the same three settings, and `logs/rc.stdout.jsonl` reports connected to `mac.local`. No evidence observed that this server is paired to this native thread; do not claim pairing, stable resume, or Gas City supervision. The global Codex config differs (Luna, xhigh, 170000), so the launch overrides matter.
- Older Gas City Studio Tensor64 session stays asleep/drained as directed. Do not create another active lead or alter services during bootstrap.

## Current task and decisions

- Owner selected W8 and 128 context; W5/W6 promotion in older comments is superseded. Falcon-specific optimization remains paused. Bootstrap portfolio lane X; later technical work routes to H/C as appropriate.
- Product acceptance is root `SPEC.md`: actual physical N64 throughput/replay and frozen convention quality remain separate; host tests and inherited PI priors are not physical results.
- `b-v2qma` (Pebble-25M token latency at accepted fidelity) is open and assigned to tensor64-lead; `b-9jicq` (Pebble checkpoint and N64 incremental trial) contains 10M/25M lineage. Its old description does not by itself authorize resource use. The 25M W8 GPTQ result fails the strict 10M surrogate gate; 25M acceptance is undefined. Do not weaken the gate or imply quality acceptance. Pebble 2,048-token vocabulary differs from the program's 16,384-ID tokenizer of record.
- Priority: (1) Web engineer owns W8 tail/packing correctness for 608/1216/2432 and safe bounded accumulation; (2) calibrated PI overlap and end-to-end cost with physical/simulated distinctions; (3) establish an appropriately owned, frozen 25M quality evaluation and reconcile model/tokenizer contract. No duplicate kernel implementation. The source of the engineering constraints is workspace `AGENTS.md` and bead `b-v2qma`; see `b-9jicq` for experimental provenance.

## Coordination and next steps

- Agent Mail to `guidance` requested the prior response and guidance corrections; send returned stored for hook/waker, not a read receipt. Inbox check found no new Guidance reply. Check for reply on next turn; do not edit Guidance files.
- Agent Mail `15540` sent to `web-t64-codesign` with W8 priorities and ownership boundary; await its result. No receipt of execution claimed.
- Verify actual RC pairing to this exact thread and stable resume using supported evidence before claiming migration complete; coordinate with lead/dispatch if needed. Do not manufacture binding or restart services.
- Preserve GPU, SC64, model, and repository leases. This bootstrap made no repo edits, commits, Beads status changes, GPU/console runs or service changes.
