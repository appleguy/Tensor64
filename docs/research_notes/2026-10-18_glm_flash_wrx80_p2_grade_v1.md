# Grade: GLM Flash (WRX80) P2 - instruction-following teacher arm (2026-10-18)

Useful; adopted as the first teacher-arm spec with one correction.
- Diagnosis: flat prompt-strict from 5M -> 41M open SFT means open data carries ~no constraint-following signal; instruction-strict
  even fell (.214 -> .17) as answers got longer (median 58 -> 69-76). Agrees with ours.
- Arm spec (adopted): ~80:20 constraint:general mix (teacher constraint answers + S1 c96 general), hard 96-token cap, drop checker
  failures, median <= 70 tokens; SFT from L231, evaluate after epoch 1 and 2; DPO as a follow-up arm only.
- Gate (adopted): IFEval-lite prompt-strict >= 15%, instruction-strict >= .24, EOS >= 98%, median <= 80 tokens.
- Revised prediction (recorded): 15-25% prompt-strict (point 20%) for this ~4-8M-token arm. Backbone-capacity trigger:
  prompt-strict <= 15% while instruction-strict >= .24.
- Correction: it budgeted ~160 output tokens/answer (8.3M tokens, ~25 GPU-h). With the 96-token cap and a <=45-word prompt,
  answers are ~60-70 tokens -> 20K prompts ~= 1.3M tokens, ~14 h on the 3090 at measured rates.
Action: staged `ifc1-artemis-v1` (20K of the 60K luna-if-gen prompts, 8K/8K/4K by constraint count) for Artemis IQ4_XS.
