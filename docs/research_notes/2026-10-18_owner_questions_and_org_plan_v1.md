# Owner questions log + research organisation plan (2026-10-18, T64 Lead)

Purpose: keep every open owner question visible until it is answered with evidence. Linked from the cursor top block.
Status: OPEN, ANSWERED (with where), or IN PROGRESS (owner of the work).

## Owner questions, 2026-10-18 (newest first)

| # | Question (owner's words, condensed) | Status |
|---|---|---|
| Q17 | Plan one much larger corpus and select subsets per run instead of rebuilding; store it on the 990 stripe; which sources/trade-offs? | DONE 13:25: 150B superset + views; F: stripe; persona allowed (revisit regularly); + conversational, reference/how-to, Gutenberg if not too old |
| Q16 | Qwen3.8-Next (largest) may have an Engram-like concept; include related concepts like Lngram | IN PROGRESS: added to Sol review + Research Lead priority list |
| Q15 | How do we build experience with which models are best at each role (mechanical, research, senior ML, senior RSP, ...)? | IN PROGRESS: role scorecard below |
| Q14 | How do we fully use cheap, persistent research agents (Luna) while preparing senior ML architecture audits by stronger models (Argon, Opus Extra, Sol xhigh, GLM Full, maybe Fable)? | IN PROGRESS: plan below |
| Q13 | Should model research be a separate agent, or inline with the T64 Lead? | DONE 13:15: owner chose a Luna xhigh Research Lead (brief `2026-10-18_research_lead_brief_v1.md`) |
| Q12 | Should we set a new long-running Tensor64 goal that represents these questions? | DONE: goal memory updated 2026-10-18 13:05; this doc |
| Q11 | Question assumptions; be deep in SOTA research, incl. Engram-style releases from DeepSeek, Qwen, Z.ai; is this one of the first SLMs with engrams? | IN PROGRESS: Sol review `2026-10-18_memory_and_data_sota_review_sol_v1.md` (requested 12:50) |
| Q10 | Do we need a much bigger training machine; what would cloud cost? | ANSWERED 12:55: not yet (owner chose); revisit when a run > ~2 days. H100 ~$3.99/GPU-h, B200 $6.69-7.99 (Oct 2026) |
| Q9 | Is the data strategy right; are we filtering too much; is the total-data target high enough? | ANSWERED: filters keep 91-95% of edu sources; target raised to 50B unique (owner 12:50); Data Lead running G1 5B + G2 50B |
| Q8 | Can we train effectively on dual 4090s? | ANSWERED 14:56: not with native Windows DDP. Gloo 2-GPU = 33.6K tok/s aggregate vs 187K single (18%). Use the two 4090s as 2 independent runs (2x experiments). The only remaining route is WSL2+NCCL, which is a host change (owner decision pending) |
| Q7 | How much faster is a 4090 than a 3090 for training? | OPEN: needs a clean 3090 timing when ifc1 frees it (~15:00) |
| Q6 | Use all GPUs well when z-voice needs only 1 slot of N | DONE 10:35: z = 4th Artemis slot on 3090; both 4090s train |
| Q5 | Senior review? Learn from publications; larger runs + deep research on training/data best practice | DONE (Sol a807693, adopted); GLM Full run on Mac tonight; later compare Opus 5.5 Extra |
| Q4 | Best practice for keeping the owner updated with steering options | DONE: Claude Doc "Tensor64 Progress"; fleet rule O-045 |
| Q3 | What has GLM done and contributed? | ANSWERED 08:50 (chat); grades in `2026-10-18_glm_*_grade_v1.md` |
| Q2 | z-voice must not own a whole 4090 (correction) | DONE 10:35 |

Earlier standing asks still in force: keep WRX80 GPUs busy; delegate to cheaper agents and spot-check; Luna/Sol usage
authorised; console (Flash) Engram probes; Sol INT4 Engram N64 runtime port; Muon arm (Luna A); teacher pipeline (Artemis).

## Proposed organisation (Q13-Q15)

Roles (one owner each; T64 Lead coordinates and decides, never duplicates):
1. **T64 Lead** (this session, Opus): decisions, queue, GPU allocation, owner page, grading, ledger.
2. **T64 Data Lead** (Claude Sonnet, long-running, since 10:58): corpus growth to 50B unique.
3. **T64 Research Lead** (PROPOSED: Luna xhigh, long-running, cheap and persistent): owns a living literature base
   (`docs/research/library/`: one note per paper, key numbers with page refs, relevance to Tensor64), a running
   "assumptions register" (what we believe, the evidence, what would change it), and prepares **audit packets**.
4. **Senior auditors** (periodic, not long-running): Sol 6.1 xhigh, GLM-5.3 Full, Opus 5.5 Extra, Argon (agy), optionally
   Fable 5.1 for the highest-stakes calls. Each gets the SAME audit packet, answers independently, and is graded blind.
5. **Specialists on demand:** Luna/Sonnet for mechanical code (DDP, sampler); Sol for N64/RSP runtime; Flash (agy) for
   console probes.

Audit cycle (proposed, ~2x/week or at milestones):
- Research Lead builds a packet: current ledger facts, the 3-5 open decisions, relevant papers with excerpts, and
  pre-registered questions with word caps (like the GLM bounded prompts).
- 2-3 seniors answer the same packet independently. The T64 Lead grades each on a fixed rubric, writes a reconciliation
  (agreements -> adopt; disagreements -> cheapest experiment that decides) and logs the cost.

## Role scorecard (Q15)

One table per role in `docs/research_notes/MODEL_ROLE_SCORECARD.md` (and mirrored to z-agent COORDINATOR_PLAYBOOK §2):
role, model, task, date, grade (useful / partly / not), specific errors (fabrication, scale error, missed evidence),
wall time, cost class, spot-check result. Roles: mechanical code, data engineering, literature research, senior ML
architecture, senior RSP/N64 systems, console HIL, teacher/judge. Seeded with today's evidence:
- Sol 6.1 xhigh, senior ML review: useful; 2/2 citations spot-checked correct; 5 min.
- GLM Flash (bounded design Qs): useful x4; noise estimate too high. GLM Full (P2): useful, one scale error, 2.4x slower.
- Luna xhigh, DDP build: tests pass on spot-check; GPU speed unmeasured.
- Sonnet (Data Lead): survey + sizing sound so far; caught a sampler scale limit.
- Haiku (earlier): fabricated a corpus audit (memory: require artifacts).

## Owner decisions 13:10
- Research Lead: Luna xhigh (long-running).
- Auditors per packet: Sol 6.1 xhigh + GLM-5.3 Full.
- Cadence: frequent early (packet every 1-2 days while research builds), then taper to training checkpoints with new research passes there.

## Review regularly (owner)
- Persona/roleplay text policy (allowed since 2026-10-18 13:25).
- Source mix and quality thresholds of the superset views.
