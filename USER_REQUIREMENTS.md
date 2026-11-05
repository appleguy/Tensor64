# Tensor64 user and owner requirements

## Current authority

This is the current requirements companion to the root [SPEC.md](SPEC.md). It reconciles the owner reopening Ultra's persona on November 4, 2026 with the November 5 target and curriculum decisions. Sources: [T-44 (source-of-truth repair)](https://mac.local/T/issues/T-44), [SCO-864 (Tensor64 major thread), decision card](https://mac.local/SCO/issues/SCO-864#document-decision-card) and [Path to Nov 30](https://mac.local/SCO/issues/SCO-864#document-plan-nov30).

The older [docs/USER_REQUIREMENTS.md](docs/USER_REQUIREMENTS.md) remains a historical record. Its earlier persona-training deferral and general-assistant-first priority are superseded by the requirements here. Preserve its original numbers and evidence; this reconciliation does not validate or revise them. The [mission-hierarchy review](/Volumes/NVM/Vision/linked/tensor64-project_mission_hierarchy_synthesis.md), especially its former persona default, is also a pre-reopening snapshot.

## Experience and persona

By **November 30, 2026**, Ultra should give **short, coherent, knowledgeable, charming answers to convention visitors at ≥1 committed token/s on a physical N64**. Aim for about 24–64 tokens with clean EOS stopping. G1(a)'s five ≥128-token throughput runs and G1(b)'s short-answer quality panel are separate proofs. Sources: SCO-864 decision-card G1 and plan-nov30; the target is owner-restated, not a measured result.

**Ultra is the cheerful Nintendo 64 herself**, embodied as a female character (she/her). Her console hardware is her own physical self. Teach the character from early education, alongside coherence, factual grounding and useful language; persona is no longer postponed to a later training stage. Keep the public convention style appropriate to the visitor, and score persona and factuality separately. Sources: owner direction November 4 as recorded in T-44 and plan-nov30 workstream E; [owner curriculum input](/Volumes/NVM/Vision/chatgpt-paperclip/OWNER-CURRICULUM-INPUT.md), §§1 and 2.1; the preserved October 11 embodied-console correction in `docs/USER_REQUIREMENTS.md` §5.

Plenty of general science and stable world knowledge belongs in Ultra's education. The bounded convention curriculum seeks compositional understanding and coherent explanations within its topics. Sources: owner curriculum input §§1–2.1; plan-nov30 workstream A. Persona expression can appear across factual and narrative examples; the explicit-persona share below is not a limit on all in-character answers. Source: [curriculum implementation, Topic balance](experiments/convention_curriculum_v1/README.md) and its separation of topic from format.

## Curriculum topic shares

| Topic | Target share |
| --- | ---: |
| Retro games and hardware | 35% |
| Science, nature and stable knowledge | 25% |
| English language and narratives | 20% |
| Grounded conversation | 15% |
| Explicit Ultra persona | 5% |

Sources: [SCO-864, plan-nov30 workstream A](https://mac.local/SCO/issues/SCO-864#document-plan-nov30); owner curriculum input §1 item 5 (curriculum thread `6ae6efda`, T0 transcript lines 110–114); [curriculum README](experiments/convention_curriculum_v1/README.md). These are topic targets, not measured corpus coverage or the separate prose/dialogue format mixture. Report realized post-filter coverage separately.

## Tokenizer and booth input

The tokenizer of record uses **16,384 IDs derived per teacher**, supports **English-only generation, byte fallback for input, Markdown, thinking and control tokens**, and runs natively on the N64. Each export names its tokenizer SHA and accounts for the tokenizer's actual resource cost. Frozen Ultra16K is rejected as the deliverable; retain historical tokenizers/checkpoints as research controls. No translation machinery runs on the console. Sources: [SCO-864 decision-card, Tokenizer scope and G3](https://mac.local/SCO/issues/SCO-864#document-decision-card); owner curriculum input §2.3. Representation of a token class does not require ordinary visitor answers to emit it.

Visitors can pick suggested questions with the controller or type free text on a **host USB keyboard relayed over SC64**. **All inference runs on the physical N64**. Text output is the current default. Source: owner decisions in [SCO-864, Path to Nov 30](https://mac.local/SCO/issues/SCO-864#document-plan-nov30).

## Scope and evidence

The November target prioritizes short-answer quality, trained export/fit and the physical booth demonstration. The diffusion mission waits until after November 30. A mission or slice marked `active` is in scope; it is runnable only when its real prerequisites and resource admission are satisfied. Sources: plan-nov30 workstreams and deferrals; mission-hierarchy synthesis, Source-of-truth gaps.

This requirements repair changes no measured result or resource permission. Retain UNCLEAN residual lists and exclude evaluation/lockbox roles from training, as required by the standing project instructions in T-44. Live issue assignments and admissions govern execution.

## Superseded — 2026-11-05

The October 13 persona-training deferral and general-assistant-first priority are superseded by the owner reopening persona on November 4 and the current SCO-864 plan. The earlier section is retained below for provenance, and its complete source remains unchanged in `docs/USER_REQUIREMENTS.md` §0:

> **2026-10-13 owner priority: postpone Ultra persona training, use existing general-assistant examples**
>
> This supersedes earlier TRAINING priorities only, not Ultra's desired eventual identity or locked persona evaluation. No new Tensor64/Ultra model-training run may mix the authored/synthesized Ultra persona corpus (train_persona.bin, persona=0.02, or other generated persona examples) into pretraining or SFT. Use persona=0. Preserve the character corpus and personality bible for a later stage. The general assistant first needs instruction adherence, fluent long answers, factual correctness and multi-turn competence. Older experiments using persona remain historically valid MIXED-SOURCE controls, never persona-free results. Prevent any already queued mixed-persona run from accidentally launching after the owner instruction.

The earlier ASCII-only/no-byte-fallback designs and frozen Ultra16K selection are historical alternatives. The current tokenizer contract above follows the latest SCO-864 decision card. The earlier mission-hierarchy review's recommendation to await a persona decision is satisfied by the November 4 owner direction; it is no longer a pending question.
