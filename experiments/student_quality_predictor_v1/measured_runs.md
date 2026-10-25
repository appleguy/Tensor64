# MEASURED-HOST-GPU G2 fixed-set runs: exact recorded labels

| Run | Tokens | Vocab | Core P ANALYTIC | NLL | Partition | Repo source |
|---|---|---|---|---|---|---|
| G2W1_X0_s1996 | 650117120 | 8192 | 10878976 | 3.2981 | FIT | docs/research_notes/2026-10-20_g2_val_fixed_rescore_receipt_v1.md §Fixed G2 val |
| G2W1_X0_s1997 | 650117120 | 8192 | 10878976 | 3.2925 | FIT | docs/research_notes/2026-10-20_g2_val_fixed_rescore_receipt_v1.md §Fixed G2 val |
| G2W1_C3p_3x2x2 | 650117120 | 8192 | 17563648 | 3.2086 | HOLDOUT | docs/research_notes/2026-10-20_g2_val_fixed_rescore_receipt_v1.md §Fixed G2 val |
| G2W1_COMBOnoC4 | 650117120 | 8192 | 17563648 | 3.1752 | FIT | docs/research_notes/2026-10-20_g2_val_fixed_rescore_receipt_v1.md §Fixed G2 val |
| G2W1_COMBO_C4 | 650117120 | 8192 | 20512768 | 3.1596 | FIT | docs/research_notes/2026-10-20_g2_val_fixed_rescore_receipt_v1.md §Fixed G2 val |
| G2W2_X0_s1996 | 2799697920 | 8192 | 10878976 | 3.1783 | FIT | docs/research_notes/ULTRA_DECISION_LEDGER.md §G2 2.8B WAVE VERDICT |
| G2W2_X0_s1997 | 2799697920 | 8192 | 10878976 | 3.1739 | HOLDOUT | docs/research_notes/ULTRA_DECISION_LEDGER.md §G2 2.8B WAVE VERDICT |
| G2W2_COMBOnoC4_s1996 | 2799697920 | 8192 | 17563648 | 3.0155 | HOLDOUT | docs/research_notes/ULTRA_DECISION_LEDGER.md §G2 2.8B WAVE VERDICT |
| G2W2_COMBO_C4_s1996 | 2799697920 | 8192 | 20512768 | 2.9914 | FIT | docs/research_notes/ULTRA_DECISION_LEDGER.md §G2 2.8B WAVE VERDICT |
| G2W2_COMBO_C4_s1997 | 2799697920 | 8192 | 20512768 | 2.994 | FIT | docs/research_notes/ULTRA_DECISION_LEDGER.md §G2 2.8B WAVE COMBO SEED SPREAD |
| L18d_A2_s1996 | 650117120 | 8192 | 20512768 | 3.1511 | FIT | docs/research_notes/2026-10-20_training_perf_program_v1.md §L18d |
| L18d_A7_s1997 | 650117120 | 8192 | 20512768 | 3.1489 | FIT | docs/research_notes/ULTRA_DECISION_LEDGER.md §L18d SEED 1997 VERDICT |
| CDB1_G4_s1996 | 650117120 | 8192 | 25952256 | 3.1254 | HOLDOUT | docs/research_notes/ULTRA_DECISION_LEDGER.md §CDB1 VERDICT |
| CDB2_G3L3_s1996 | 650117120 | 8192 | 20512768 | 3.1532 | HOLDOUT | docs/research_notes/ULTRA_DECISION_LEDGER.md §CDB2 VERDICT |
| CDB3_G5_s1996 | 650117120 | 8192 | 31391744 | 3.099 | FIT | docs/research_notes/ULTRA_DECISION_LEDGER.md §CDB3 VERDICT |
| CDB3_G5_s1997 | 650117120 | 8192 | 31391744 | 3.1051 | FIT | docs/research_notes/2026-10-21_capacity_evidence_report_chatgpt_v1.md §I; ledger CDB3 seed1997 |

## MEASURED-HOST-GPU excluded from fit for protocol changes

| Run | Tokens | NLL | Reason | Source |
|---|---|---|---|---|
| A2_3B_dense | 2999975936 | 2.8857 | upcycle and distinct schedule | docs/research_notes/2026-10-22_a2_3b_fixedset_verdict_v1.md §fixed-set |
| A2_3B_MoE | 2999975936 | 2.8607 | one seed, upcycled sparse arm | docs/research_notes/2026-10-22_a2_3b_fixedset_verdict_v1.md §fixed-set |
| CDB3_10B | 10000007168 | 2.8097 | different data mix and cooling | docs/research_notes/2026-10-23_cdb3_10b_fixedset_review_v1.md §Registered fixed set |
| MoE_200M_legacy | 200015872 | 3.4756 | different W5E score instrument | docs/research_notes/2026-10-20_moe_l7b_paired_200m_receipt_v1.md §Results |
| MoE_200M_static | 200015872 | 3.4727 | different W5E score instrument | docs/research_notes/2026-10-20_moe_l7b_paired_200m_receipt_v1.md §Results |
