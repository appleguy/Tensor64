| Architecture Candidate | Concept | Total Params | Active Params | ROM Footprint | RDRAM Used | Stream/tok | Tok/s | Roofline Regime |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **T64-Q1 (Measured Baseline)** | baseline_dense_10l | 32.4M | 32.4M | 15.7 MB | 3.77 MB | 10.92 MB | **1.07** | `PI_BUS_BOUND` |
| **T64-Engram-Hybrid-64M (Concept A1)** | concept_a_engram_64m | 75.3M | 22.0M | 61.5 MB | 5.48 MB | 4.32 MB | **2.70** | `PI_BUS_BOUND` |
| **T64-Engram-Extended-256M (Concept A-Ext)** | concept_a_engram_256m | 267.8M | 22.0M | 245.1 MB (Banked) | 5.48 MB | 4.33 MB | **2.69** | `PI_BUS_BOUND` |
| **T64-MoE-16Exp-Top2 (Concept B1)** | concept_b_moe_16exp_top2 | 110.1M | 22.0M | 53.3 MB | 4.59 MB | 6.09 MB | **1.92** | `PI_BUS_BOUND` |
| **T64-MoE-32Exp-Top2 (Concept B-Ext)** | concept_b_moe_32exp_top2 | 210.8M | 22.0M | 102.1 MB (Banked) | 4.59 MB | 6.09 MB | **1.92** | `PI_BUS_BOUND` |
| **T64-Loop-Adapter-HQ (Concept C)** | concept_c_loop_adapter | 17.0M | 17.0M | 8.3 MB | 5.40 MB | 1.90 MB | **3.84** | `RSP_COMPUTE_BOUND` |
| **T64-Dense-Stream-10L (Concept D)** | concept_d_dense_10l | 34.3M | 34.3M | 16.7 MB | 2.57 MB | 13.14 MB | **0.89** | `PI_BUS_BOUND` |
