Incomplete: pass 19; verified fixed-95 seed-only bootstrap and loop/EOS-only score semantics; 92 normalized URLs, 1 failed open; not saturated.
Decision: text-target SFT remains the implementable comparison; sqmix is mixed composition, not teacher identity; no teacher/vocab default or quality winner.
Known: Qwen 1,659/1,676 valid; Nemo 1,597/1,676; common 1,593; 1,494 selected+3,000 replay, 14 omitted. Loop CI -1.263pp [-5.684,+2.526] is unresolved and not semantic quality.
Blockers: exact evalq95 refs/scorer; executed teacher model/template/stop/retry lineage; per-seed exposure; valid retained paired checkpoints. M1 submitted/reply read; no M2/saturation. Read SYNTHESIS.md Pass 19 first. Pass 19 commit: 9825dffd; prior scoped commits: d5a245a3, c3b10020; GOAL mirror sync c967e92a.
Next-difficulty: 4.5; progress needs missing artifacts or a relevant new primary-source lead.
