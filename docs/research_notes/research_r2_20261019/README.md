# Research round R2 (2026-10-19 PDT): deep re-do of four shallow surveys, two engines, graded blind

Owner (23:0x): "I think the research finishing in 2 minutes proves it was insufficient. Are you able to enable Deep Research on an
agent here? If not, maybe we should use Luna xhigh after all." Selector: engine "Both, then compare" (desc: "Deep Research (Sonnet)
and Luna xhigh each answer the same frozen brief. About double the cost, but gives the Luna-vs-Sonnet comparison you asked for at
8:1x PM; I grade them blind."); topics: Distillation (KD), Better benchmark, Engram + tokenizer transfer, Teacher-transfer plan.
Owner (23:1x): "If Luna has any way to define deep research, do that too. For the most important topics I could manually run a copy
of a prompt on Gemini and ChatGPT sol deep research modes." Owner (23:1x): "You could also try setting goal text in both cases?"

- Briefs `brief_{kd,eval,engram,teacher}.md` = topic section + shared `_preamble.md`; byte-identical for every engine; sha256 in
  `SHA256SUMS`, frozen by the commit that adds this README, before any run.
- Engines: Claude Sonnet high, headless, Deep Research skill available, started with `/goal`; Codex gpt-6-luna xhigh with multi-agent
  and a `research` profile (live web search), `/goal` typed into its TUI. Each run has its own opaque working directory under
  `/Volumes/NVM/AI Coding Projects/research/t64_research_r2/`; the run-to-engine mapping is kept privately until grades are committed.
- Web copies for the owner's manual Gemini / ChatGPT Deep Research runs: `web_brief_*.md` (same questions; repo paths removed).
- Grading: per question, blind, by t64-codesign (off-panel); grades + model_fit summary after all answers land.
