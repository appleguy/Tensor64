Incomplete: stage 4 training not started; first mix built (retro 128.0M + acquisition 1133.3M + P2 852.3M), waiting for GPU2 (Sabi on :19151 still holds 21.8 GiB)
Commit: 3fad1238

- Mix: /srv/wrx-windows/T/Tensor64/b-913l8-retro/mix (mix_manifest.json copied here). Slots: fineweb=retro, tinystories=cosmopedia_v2+fineweb_edu_dedup+dclm_edu, instruct=P2. Shares 17/53/30; epochs at 3B plan 3.99/1.40/1.06.
- Acquisition admission (admit.go on M5 Max, same 5 eval sets): decontam dropped cosmo 101,100, fineweb-edu 241,019, dclm 209,154; P2 exact/prefix dups dropped 254 (fw-edu), 61,933 (dclm). Receipts in acq_admission/.
- Trainer: train_t64cs_retro.py = train_t64cs.py + --init-from (patch_trainer.py); launcher run_retro.sh (LR 4e-4 hold, 50000 nominal updates, QAT from 0, ckpt/1908 updates = 250M tok).
- Downloads (step 4): /Volumes/Vault/Tensor64/acquisition_20261115 (4 more shards each of cosmopedia-v2, fineweb-edu-dedup, dclm-edu) running.
- Not done: training, reviews, W680 not used (Windows host).
