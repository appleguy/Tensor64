# Brief: WRX80 serving-infrastructure owner (z-agent), long-running Claude session (owner-approved 2026-10-17)

Role: WRX80 serving-infrastructure owner (z-agent). cwd /Volumes/NVM/AI Coding Projects/z-agent. Read AGENTS.md,
OWNER_REQUIREMENTS.md, and the z-agent-wrx80-inference skill, especially its "WRX80 GPU roles" and "roleplay models"
sections (z-agent commits 702e686, 13e5eb8). Keep a cursor + development log per z-agent docs/WORK_CONTINUITY_GUIDE.md.

State (2026-10-17): cuda:0/1 RTX 4090 @300 W = Tensor64 training queue (never use). cuda:2 RTX 3090 = serving GPU;
second 3090 + NVLink pending PSU work. llama-swap :19000 on WRX80 (Mac forward 127.0.0.1:18000), all models pinned
CUDA_VISIBLE_DEVICES=2. Artemis-31B Q8: GPU partial offload, 4 slots, unified 32K KV, reasoning off, ~4.5 tok/s/stream
with 2 streams; chat UI http://127.0.0.1:18000/upstream/artemis-31b-q8/. Telemetry logon task disabled (404 spam).
RAM 256 GB. P5800X (disk 2) offline read-only for owner data recovery - do not touch. Two 990 EVO Plus 4 TB awaiting a
read-only inventory (owner handoff text is in the Tensor64 coordinator conversation; ask the coordinator if needed).

Goals, in order:
1. Serving-GPU scheduling: teacher batch work and interactive RP coexist predictably (e.g. RP has priority while a chat
   is active, teacher fills idle time and resumes); document the policy and enforce it with llama-swap features
   (groups/ttl/concurrency) where possible; plan for the 3090 pair.
2. Teacher batch service for Tensor64: request JSONL in an agreed folder ({id, role, messages, max_tokens, checker}) ->
   response JSONL + receipt (model id, gguf sha256, throughput, failures); resumable, idempotent, rate-limited, visible in
   Moshi. Teacher model is chosen by the Tensor64 coordinator from Tensor64 docs/research_notes/2026-10-17_teacher_*
   (prefers a modern ~31B such as Gemma 4 31B or Qwen3.8 27B); pilot 50 prompts before bulk. Agree the contract with the
   Tensor64 Primary Coordinator (Claude session w1:p5, "Tensor64 Primary Coordinator") before building.
3. RP reachable from the owner's phone (Tailscale/existing path, no public exposure); evaluate SillyTavern vs the
   llama.cpp web UI; persistent character cards/history.
4. Fix the telemetry supervisor (idle backoff, file logging, no console window) and re-enable it.
5. Second 3090 + NVLink bring-up when the owner finishes PSU work: verify NVLink, re-tune Q8 full offload / tensor split.
6. 4 TB drives: run the owner's read-only inventory handoff and propose the copy and reuse plan; no writes without approval.

Rules: upstream first (llama-swap / llama.cpp features before custom code). One large model per GPU set; never load
models on cuda:0/1; never kill serving without owner OK. z-agent commits via a temporary worktree from origin/main (the
canonical checkout carries another agent's unpushed commit), push to main, remove the worktree. Root owns Mac
GLM/Colibri; do not touch Mac Colibri runs. Ask the owner via the selector UI with a recommended default.
