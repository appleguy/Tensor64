# T-44 source-of-truth repair evidence

Verification date: 2026-11-05. Task: [T-44 (SPEC, requirements and mission repair)](https://mac.local/T/issues/T-44).

## Source decisions

- [SCO-864 (Tensor64 major thread), decision-card](https://mac.local/SCO/issues/SCO-864#document-decision-card), revision `e341f935`: November target, G1(a)/G1(b), G2/G3 contracts, tokenizer scope and rejection of frozen Ultra16K.
- [SCO-864, Path to Nov 30](https://mac.local/SCO/issues/SCO-864#document-plan-nov30), revision `09ad69ad`: booth input, topic shares, current quality priorities and diffusion deferral.
- `/Volumes/NVM/Vision/chatgpt-paperclip/OWNER-CURRICULUM-INPUT.md`, §§1, 2.1 and 2.3: topic names, early persona education and tokenizer lineage. The November 4 persona reopening is explicitly carried in T-44 and the parent plan.
- `/Volumes/NVM/Vision/linked/tensor64-project_mission_hierarchy_synthesis.md`, Source-of-truth gaps: stale authority pointers and `active` versus runnable. Its older persona default is superseded.

## Checks and result

- `git diff --check -- <the five edited tracked SPEC/status paths>` passed.
- Exact-text comparison against Git HEAD passed for the complete former root SPEC body, complete former current-status file, and all three former mission bodies. Their numbers, measurements and original evidence wording are retained in dated Superseded sections. The root's former frontmatter intent is retained there too.
- `rg -n -i 'persona.?free|general.assistant.first|persona=0|postpone Ultra' SPEC.md USER_REQUIREMENTS.md docs/CURRENT_PROGRAM_STATUS.md missions -g SPEC.md -g USER_REQUIREMENTS.md` found only root-requirements references explicitly identifying the superseded policy and its retained historical quote. No live persona-free student claim remains in the repaired contract surfaces.
- The live requirements include each of 35/25/20/15/5, and all three mission SPECs explicitly define `active` as in scope, not runnable. Diffusion is deferred until after November 30.
- Current date markup is expanded. Manual review checked the gate, tokenizer, booth and source links against the saved parent documents.

These are documentation checks. No GPU, SC64, N64, WRX80, external network or measured-result changes were performed. Other agents' dirty paths, including AGENTS, the older `docs/USER_REQUIREMENTS.md` and the evaluation slice SPEC, remain untouched by this repair.

## Handoff

The commit contains root SPEC, the new root USER_REQUIREMENTS, historical CURRENT_PROGRAM_STATUS, the three mission SPECs and this evidence file, all inside `Burst-Writes`. Canonical main is the delivery; no push was attempted under this seat's network restriction.

`docs/SOT_REPAIR_NOTES.md` contains the requested AGENTS precedence proposals, with an issue attachment as the durable handoff. The issue explicitly names that output but omits it from its commit allowlist, so the file remains untracked and is deliberately excluded from this source commit. It proposes no immediate AGENTS edit. The older dirty requirements file and external Vision review are explicitly historical where they conflict with the root contract.
