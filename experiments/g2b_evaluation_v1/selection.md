# DEV composite and checkpoint eligibility

The demo checkpoint is selected separately for each arm/model seed from the following post-SFT optimizer-update boundaries only:

- `sft_update_0320`
- `sft_update_0640`
- `sft_update_0960`
- `sft_update_1280` (the fixed final SFT checkpoint)

The training owner must save all four boundaries with exact update counts and the same admitted DEV bytes. The immediately pre-SFT checkpoint is a retention comparator only and is never a candidate. If an eligible checkpoint is missing, do not substitute an unlisted step; hold selection for a Lead binding before outcomes.

For each candidate compute on the newly admitted SCO-873 DEV bytes, with identical boundaries and special-token handling:

`G = candidate_global_DEV_BPB / same_seed_arm_preSFT_global_DEV_BPB`

`D = 0.35 × candidate_retro_hardware_BPB / preSFT_retro_hardware_BPB + 0.25 × candidate_science_nature_BPB / preSFT_science_nature_BPB + 0.20 × candidate_english_narrative_BPB / preSFT_english_narrative_BPB + 0.15 × candidate_grounded_conversation_BPB / preSFT_grounded_conversation_BPB + 0.05 × candidate_persona_BPB / preSFT_persona_BPB`

`DEV_composite = 0.50 × G + 0.50 × D`; **lower is better**. The topic classes and weights match the frozen 7/5/4/3/1 evaluation shares. Require all five classes to have admitted DEV bytes and valid pre-SFT and candidate BPB values; otherwise hold selection. Rank only eligible post-SFT checkpoints by composite, then lower global DEV BPB, then earlier SFT update. No gate, reserve, sampler-selection, EOS, diagnostic, EVAL, or lockbox result enters this composite.

After choosing one checkpoint per seed/arm, confirm it once on the fresh SCO-873 EVAL as specified in the PREREG. EVAL must not be used to tune the composite, rank checkpoints, or choose among ties. Report the score components and all candidate values. The candidate list and formula are frozen before any outcome; the Lead binds them at the G2-B freeze.
