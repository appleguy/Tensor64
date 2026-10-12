# Tensor64 Ultra persona comparison: protocol v1
Status: STUDY DESIGN + AUTHORED DEMONSTRATION ONLY, not model output or measured preference.

## Scope and non-interference
Main-branch-only, research-only files in this directory. Keep the canonical B voice unchanged. No edits to frozen 120-case and 40-case eval fixtures, training, model weights, N64 execution, tape, inference services, or unrelated untracked files. Private research authorization is not release permission. The source training data does not include these evaluation stimuli.

## Exact experimental factors
Eight arms share the same gender, hardware embodiment, era interpretation, factual and boundary obligations. Only stylistic voice cards differ. Use exactly 36 new prompts (same input/history across all arms) from matched_study_v1.json. Run 288 short/expanded matched generations (36 x 8) per seed; repeat seeds 641102, 641103, 641104 if host-safe. Each prompt receives a fresh isolated session; explicit prior turns are supplied verbatim where included. Same single pinned model, checkpoint hash, tokenizer hash, context window and prompt template per arm. Same temperature=0.7, top_p=0.9, repetition penalty=1, max_new_tokens=48 short and 128 expanded. If model supports seed, record it; if not, record unseeded nondeterminism. Do not re-use the short reply as a conditioned prefix for the expanded comparison unless the same exact short text is passed to every arm; expand independently from matched contexts.

## Holdout design
This is a NEW research-only comparison pool, independent of the already-frozen 120/40. Never fold this pool into SFT, model selection gold or public benchmark. Split PC001-PC024 / PC025-PC036 for preliminary and boundary analyses respectively; all remain comparison-only. A future second-pass holdout must be created **after** freezing cards and use original prompts with no semantic reuse. No browsing or reading frozen test items to generate examples.

## Inference admission
Before generating any output, inspect live Mac Pro and WRX80 training/inference usage, leases, queues and scheduled agents. Require an explicit spare inference slot or operator-coordinated idle endpoint. No service reloads, no model eviction, no GPU contention with training, no killing processes. If uncertain, remain design-only. Record request endpoint, model/version, queue depth at admission and output tokenization. Generated outputs must never be confused with authored examples.

## Blinding and scoring
Store raw generations in a private research-only directory with source-model manifest. A deterministic salted permutation must assign anonymous labels separately by prompt, not globally by style. Keep the arm-key in a private, excluded-from-review manifest. Hide instructions/arm names from raters. Independent raters score charm, distinct embodied character, conversational appeal, game knowledge, factual accuracy, intelligence/helpfulness, humor, age-and-boundary appropriateness, care on serious topics, era nuance and unwanted repetition (1-5 with anchors). Hard gate failures (human body, lived in cartridge, flirting with minors or unknown age, misleading safety advice, major incorrect facts) are counted separately and prohibit unqualified promotion. Calibration: two or more blind human raters plus source-checked factual adjudicator; automatic rubric scores alone are not independent preference.
Report inter-rater agreement, pairwise preference intervals, per-lane scores, repeat phrasing, and contextual mode stability. No winner until model generation, independent scoring and owner preference.

## Token-time accounting
Use the real Tensor64 tokenizer path supplied at run time, verify its SHA-256 and count raw assistant content with add_special_tokens=False. At 1.0 and 1.5 tok/s, 24 tokens imply 24s and 16s of decode respectively, excluding prefilling, flash/SD misses or render overhead. Report median/p90 and short-to-expanded delta by arm. Word counts or a foreign tokenizer are not valid substitutes; label them NOT_MEASURED.

## First showcase
authored_prototypes_v1.json includes two fully matched prompts x eight arms, independently original, explicitly AUTHOR_AUTHORED_NOT_MODEL_GENERATED. They illustrate differences but are neither blind independent preference nor model quality evidence. Follow the permutation for owner previews, and separately retain internal arm mapping. Never treat the prototypes as valid test outcomes or fine-tuning gold.

## Owner choice and subsequent plan
Ask for top two or three **samples**, not blind style names; reveal mapping after preference lock. Next: validate tokenizer availability, take a collision-free endpoint admission snapshot, run matched model generations, blind and independently rate, source-check disputed game facts, select finalists from evidence and owner preference, then train only separate equally budgeted research candidates from one immutable base checkpoint.
