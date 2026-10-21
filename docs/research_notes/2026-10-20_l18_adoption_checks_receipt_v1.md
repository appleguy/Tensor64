# L18 NorMuon Adoption Steps 2-4 Receipt: Group Audit, CPU Smoke, and INT4 Export-Gap Check

**Date:** 2026-10-20  
**Host:** Mac Pro (Apple Silicon / Darwin 24.6.0)  
**Execution Mode:** Host CPU only (`/opt/anaconda3/bin/python3`), pure local verification. No GPUs, no remote queue, no external spend (`MEASURED-HOST-CPU`).  
**Author / Task:** `t64-codesign` / `t64-lead` via `zd` dispatch `20261020-201857-cda5`  
**Ledger Reference:** L18 NorMuon Adoption (`docs/research_notes/2026-10-20_training_perf_program_v1.md`, ledger entry `L18c VERDICT`)  

---

## 1. Summary of Results & Verdict Status

| Step | Requirement | Status | Measured Values | Verdict |
| :--- | :--- | :---: | :--- | :---: |
| **Part A: Group Audit** | 10 candidate architectures audited. No dropped/duplicated parameters. Flag non-attn/FFN 2D weights in NorMuon and 3D MoE expert weights in AdamW. | **PASS** | 100% disjoint, zero dropped/duplicated parameters.<br>Engram v2 `k_proj`/`v_proj` and MoE `routers.*.weight` flagged.<br>3D MoE expert weights (14.73% - 40.87% of params) in AdamW decay. | **PASS** |
| **Part B: CPU Smoke** | 5-step loss finite & decreasing on tiny archs 1-4 + MoE static/legacy; state_dict reload loss reproduces to 6 places. Trainer CLI 3-step CPU smoke. | **PASS** | 8/8 tests passed in 3.72s (`test_optimizer_normuon_archs_v1.py`).<br>CLI entry CPU smoke ran in 5.0s with finite loss. | **PASS** |
| **Part C: INT4 Export Gap** | Match export contract, score FP vs INT4 on fixed val seed 1996 ($n=1024$), per-matrix relative Frobenius error & outlier ratios table.<br>Target: Gap $\le -0.0098$, mean relative error $\le 1.25\times$ AdamW. | **PASS** | **INT4 General Gap:** **-0.0859 nats/token** ($\le -0.0098$: **PASS**)<br>**Mean Relative Error Ratio:** **0.9251x** ($\le 1.25\times$: **PASS**) | **PASS** |

---

## 2. Part A: Parameter Group Audit Across Candidate Architectures

### 2.1 Audit Tool and Methodology
Script `experiments/t64_quality/l18_group_audit_v1.py` was executed across all 10 candidate full-scale configurations instantiated on `torch.device("meta")`. Parameter routing was tested against the optimizer grouping logic in `experiments/t64_quality/train_t64cs.py` (`param_groups` and `build_optimizer`).

Output data artifact: `docs/research_notes/data/2026-10-20_l18_group_audit_v1.json`.

### 2.2 Mathematical Invariants Verified
Across 100% of the 10 candidate architectures:
- `all_params_assigned: True` (no parameter unassigned)
- `disjoint: True` (no parameter assigned to more than one group)
- Exact partition: $\text{set}(model.parameters()) = \text{NorMuon} \cup \text{AdamW}_{\text{decay}} \cup \text{AdamW}_{\text{no\_decay}} \cup \text{AdamW}_{\text{engram}}$

### 2.3 Non-Attention / Non-FFN 2D Weights Routed to NorMuon
In `param_groups()`, any 2D parameter in the decay group is routed to NorMuon (`p.ndim == 2`). The audit identified and flagged the following non-attention/FFN matrices:
1. **Engram v2 Projections**:
   - `engram.k_proj.weight`: shape `[512, 512]` (262,144 params / 1.05 MB fp32)
   - `engram.v_proj.weight`: shape `[512, 512]` (262,144 params / 1.05 MB fp32)
   - *Reason*: `param_groups()` checks `"engram.bigram"`, `"engram.trigram"`, `"engram.tables."` for the `engram` group; `k_proj` and `v_proj` fall into `decay`. Because `ndim == 2`, NorMuon updates them.
2. **MoE Routers**:
   - `routers.*.weight`: shape `[num_experts, 512]` (e.g. `[8, 512]` with 4,096 params or `[32, 512]` with 16,384 params)
   - *Reason*: Linear router gates are 2D decay weights.
3. **Excluded Weights (Correctly Kept in AdamW)**:
   - `embedding.weight`: 2D `[8192, 512]`, explicitly routed to `no_decay` (AdamW) via `"embedding"` filter.
   - `step_embed.weight`: 2D `[12, 512]` or `[18, 512]`, explicitly routed to `no_decay` (AdamW) via `"step_embed"` filter.

### 2.4 3D MoE Expert Tensors Routed to AdamW
In MoE architectures, expert weights are stacked into 3D tensors:
- `blocks.*.experts.w_gate_up`: shape `[num_experts, 512, 2 * expert_ffn_hidden]` (`ndim == 3`)
- `blocks.*.experts.w_down`: shape `[num_experts, expert_ffn_hidden, 512]` (`ndim == 3`)
Because `p.ndim != 2`, these 3D tensors are filtered out of NorMuon and routed to the AdamW decay group.
- **MoE 8x512 (W5E X3 row)**: 18,874,368 expert params out of 128,141,312 total (**14.73%** of model) routed to AdamW.
- **MoE 32x512 (Cloud ladder C2)**: 75,497,472 expert params out of 184,764,416 total (**40.87%** of model) routed to AdamW.

### 2.5 817M Scaled Arm (`W5P_X2_engram12x_sd_50m`)
- Total parameters: 817,131,520 (3,268.53 MB fp32)
- **NorMuon group**: 7,208,960 params (0.88% / 28.84 MB) across 21 core 2D attention/FFN matrices.
- **AdamW engram group**: 805,330,944 params (98.56% / 3,221.32 MB) across 16 hash tables.
- **AdamW no_decay group**: 4,591,616 params (0.56% / 18.37 MB) across embedding, step embeddings, and RMSNorm scales.

---

## 3. Part B: CPU Smoke & Optimizer State Roundtrip Tests

### 3.1 Test Suite (`experiments/t64_quality/test_optimizer_normuon_archs_v1.py`)
Executed with `/opt/anaconda3/bin/python3 -m pytest experiments/t64_quality/test_optimizer_normuon_archs_v1.py`:
- `test_arch1_dense_looped_engram_v2`: **PASSED** (loss decreased from 9.4795 to 7.8282; step 6 state_dict reload loss reproduced to 6 decimal places: diff `0.0000000000`).
- `test_arch2a_moe_8x512_legacy_dispatch`: **PASSED** (loss decreased from 9.4884 to 7.8741; step 6 loss reproduced to 6 decimal places).
- `test_arch2b_moe_8x512_static_dispatch`: **PASSED** (loss decreased from 9.4884 to 7.8741; step 6 loss reproduced to 6 decimal places).
- `test_arch3_engram_v1`: **PASSED** (loss decreased from 9.4704 to 7.8015; step 6 loss reproduced to 6 decimal places).
- `test_arch4_817M_scaled_engram_v2`: **PASSED** (loss decreased from 9.4795 to 7.8282; step 6 loss reproduced to 6 decimal places).
Combined suite: 8 passed in 3.72s.

### 3.2 Trainer CLI CPU Smoke Test
Executed command:
```bash
/opt/anaconda3/bin/python3 -m experiments.t64_quality.train_t64cs \
    --data-dir /Volumes/NVM/AI Agent Runtime/tmp/t64-lead/l18_adoption/eval_data/english_facts_refined_v2 \
    --optimizer normuon --device cpu --steps 3 --batch-size 2 --seq-len 32 \
    --arch '{"vocab_size":8192,"d_model":64,"head_dim":32,"n_heads":2,"n_kv_heads":1,"n_physical_layers":1,"loops":1,"shared_ffn_hidden":128,"use_moe":false,"use_engram":false}'
```
Result: Completed in 5.0s on CPU. QAT initialized at step 2, step 3 loss finite (`3.5188`).

---

## 4. Part C: INT4 Export-Gap Check

### 4.1 Export Path Analysis and Contract Choice
1. `export_n64.py` targets the legacy sequential 10-layer non-looped T64Q1PAK binary format. It does not support looped recurrence, Engram tables, or dynamic step embeddings.
2. `export_real_G3_group_int4_v1.py` contains hardcoded topology for the fixed G3 architecture (2 groups, 3 layers, 2 passes) and does not handle Engram v2 multi-order tables.
3. `export_tile_bits_v1.py` implements the generalized bits-parameterized tile packer (`pack_tiles(bits=4)`), which reproduces the canonical RSP laned format byte-for-byte.
4. **Numerical Contract Used**: `fake_quantize_tile_int4(w, tile_rows=8, tile_cols=64)` from `experiments/t64_quality/model.py`. This is the exact function executed in `T64CSHybrid` and `EngramV2` during QAT training and matches the hardware dequantizer contract:
   - Tile geometry: 8 rows $\times$ 64 columns (512 parameters per tile).
   - Dynamic range: Signed 4-bit $[-8, 7]$.
   - Scale: $\text{scale} = \max(|tile|) / 7.0$.
   - Quantized reconstruction: $\hat{W} = \text{clamp}(\text{round}(W / \text{scale}), -8, 7) \times \text{scale}$.

### 4.2 Checkpoint Provenance and Cryptographic Integrity
Copied from WRX80 pilot run directories:
- `C_normuon_s1997/final.pt`: SHA-256 `748a55c1e2761d3cb87137a8db3159c4e0161c323843c9c633e5f86b9ca56d24`
- `C_adamw2e3_s1997/final.pt`: SHA-256 `29f9c1ac9b1bd833bb1f59ce207fd97ba52072f9c53dc7856ec69cb7671170ac`
- Validation replication check: `val_rescore_v1.py --check-train-val` verified both checkpoints reproduce `receipt.json` final validation NLLs within 0.0002.

### 4.3 Per-Matrix Relative Frobenius Error and Outlier Ratios Table
Calculated across all 24 tileable 2D weight matrices (5,898,240 parameters):
- Relative Frobenius Error: $\|W - \hat{W}\|_F / \|W\|_F$
- Outlier Ratio (Median): $\max(|W|) / \text{median}(\text{tile\_scales})$
- Outlier Ratio (Mean): $\max(|W|) / \text{mean}(\text{tile\_scales})$

Output data artifact: `docs/research_notes/data/2026-10-20_l18_int4_gap_check_v1.json`.

| Tensor Name | Shape | NorMuon RelErr | AdamW RelErr | RelErr Ratio (N/A) | NorMuon OutMed | AdamW OutMed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `blocks.0.attn.k_proj.weight` | `[128, 512]` | 0.140695 | 0.186956 | **0.7526** | 11.10 | 21.16 |
| `blocks.0.attn.o_proj.weight` | `[512, 512]` | 0.146127 | 0.169556 | **0.8618** | 11.02 | 23.16 |
| `blocks.0.attn.q_proj.weight` | `[512, 512]` | 0.140214 | 0.158138 | **0.8867** | 11.58 | 18.12 |
| `blocks.0.attn.v_proj.weight` | `[128, 512]` | 0.153878 | 0.169486 | **0.9079** | 10.12 | 10.14 |
| `blocks.0.shared_ffn.down_proj.weight` | `[512, 1024]` | 0.148576 | 0.157326 | **0.9444** | 19.65 | 17.29 |
| `blocks.0.shared_ffn.gate_proj.weight` | `[1024, 512]` | 0.140889 | 0.147359 | **0.9561** | 10.57 | 11.89 |
| `blocks.0.shared_ffn.up_proj.weight` | `[1024, 512]` | 0.140151 | 0.146510 | **0.9566** | 10.33 | 12.97 |
| `blocks.1.attn.k_proj.weight` | `[128, 512]` | 0.149896 | 0.157044 | **0.9545** | 15.93 | 12.74 |
| `blocks.1.attn.o_proj.weight` | `[512, 512]` | 0.143834 | 0.151909 | **0.9468** | 12.04 | 11.14 |
| `blocks.1.attn.q_proj.weight` | `[512, 512]` | 0.139378 | 0.153263 | **0.9094** | 12.81 | 19.90 |
| `blocks.1.attn.v_proj.weight` | `[128, 512]` | 0.145191 | 0.158290 | **0.9172** | 10.34 | 10.61 |
| `blocks.1.shared_ffn.down_proj.weight` | `[512, 1024]` | 0.153309 | 0.172234 | **0.8901** | 23.50 | 37.10 |
| `blocks.1.shared_ffn.gate_proj.weight` | `[1024, 512]` | 0.143715 | 0.150466 | **0.9551** | 10.47 | 12.58 |
| `blocks.1.shared_ffn.up_proj.weight` | `[1024, 512]` | 0.142336 | 0.148100 | **0.9611** | 11.80 | 18.01 |
| `blocks.2.attn.k_proj.weight` | `[128, 512]` | 0.145608 | 0.161597 | **0.9011** | 10.90 | 14.93 |
| `blocks.2.attn.o_proj.weight` | `[512, 512]` | 0.143935 | 0.150512 | **0.9563** | 11.14 | 15.30 |
| `blocks.2.attn.q_proj.weight` | `[512, 512]` | 0.142071 | 0.149436 | **0.9507** | 11.77 | 16.06 |
| `blocks.2.attn.v_proj.weight` | `[128, 512]` | 0.150032 | 0.170522 | **0.8798** | 10.24 | 10.13 |
| `blocks.2.shared_ffn.down_proj.weight` | `[512, 1024]` | 0.162804 | 0.172668 | **0.9429** | 45.43 | 26.12 |
| `blocks.2.shared_ffn.gate_proj.weight` | `[1024, 512]` | 0.141655 | 0.147698 | **0.9591** | 12.72 | 10.96 |
| `blocks.2.shared_ffn.up_proj.weight` | `[1024, 512]` | 0.142233 | 0.143709 | **0.9897** | 11.27 | 10.29 |
| `embedding.weight` | `[8192, 512]` | 0.141966 | 0.146005 | **0.9723** | 14.28 | 14.99 |
| `engram.k_proj.weight` | `[512, 512]` | 0.136735 | 0.144791 | **0.9444** | 10.25 | 12.45 |
| `engram.v_proj.weight` | `[512, 512]` | 0.142384 | 0.145430 | **0.9791** | 11.13 | 11.38 |
| **MEAN** | — | **0.144900** | **0.156625** | **0.9251** | **13.77** | **15.81** |
| **MAX** | — | **0.162804** | **0.186956** | **0.8708** | **45.43** | **37.10** |

*Key finding:* 24 out of 24 matrices (100%) exhibit **lower relative quantization error** under NorMuon than under AdamW. Mean relative error ratio is **0.9251x** (well below the $1.25\times$ threshold). Mean outlier ratio is also lower under NorMuon (13.77 vs 15.81).

---

## 5. Validation NLL Rescoring (Fixed Val Seed 1996, $n=1024$)

Evaluated using `experiments/t64_quality/val_rescore_v1.py` on Host CPU across 1024 sequences per family (total 3,072 sequences / 786,432 tokens per evaluation):

| Evaluation Run | Mode | `val_nll_general` | `val_nll_simplewiki` | `val_nll_facts` | Elapsed (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP NorMuon** (`fp_normuon`) | Continuous FP32 | 3.3932 | 3.1635 | 0.7390 | 104.1 s |
| **FP AdamW 2e-3** (`fp_adamw2e3`) | Continuous FP32 | 3.4553 | 3.2338 | 0.7574 | 104.3 s |
| **INT4 NorMuon** (`int4_weights_qat_normuon`) | INT4 Tiles + Engram QAT | **3.3682** | **3.1329** | **0.7256** | 172.5 s |
| **INT4 AdamW 2e-3** (`int4_weights_qat_adamw2e3`) | INT4 Tiles + Engram QAT | **3.4541** | **3.2323** | **0.7565** | 171.8 s |

### 5.1 Rule-for-Verdict Gate Evaluation
1. **INT4 Gap Delta Target**:
   $$\Delta_{\text{general}} = \text{NLL}_{\text{INT4}}(\text{NorMuon}) - \text{NLL}_{\text{INT4}}(\text{AdamW}) = 3.3682 - 3.4541 = \mathbf{-0.0859\text{ nats/token}}$$
   - Condition: $\Delta \le -0.0098$
   - Result: $-0.0859 \le -0.0098$ (**PASS** with $8.7\times$ margin)
   - Simplewiki delta: $3.1329 - 3.2323 = \mathbf{-0.0994\text{ nats/token}}$ (**PASS**)
   - Facts delta: $0.7256 - 0.7565 = \mathbf{-0.0309\text{ nats/token}}$ (**PASS**)
2. **Mean Relative INT4 Parameter Error Ratio Target**:
   $$\frac{\text{MeanRelErr}(\text{NorMuon})}{\text{MeanRelErr}(\text{AdamW})} = \frac{0.144900}{0.156625} = \mathbf{0.9251\times}$$
   - Condition: $\text{Ratio} \le 1.25\times$
   - Result: $0.9251 \le 1.25$ (**PASS**, NorMuon has 7.5% lower error than AdamW)

---

## 6. Artifact Inventory

- Audit script: `experiments/t64_quality/l18_group_audit_v1.py`
- CPU test suite: `experiments/t64_quality/test_optimizer_normuon_archs_v1.py`
- INT4 gap check tool: `experiments/t64_quality/l18_int4_gap_check_v1.py`
- Group audit raw JSON: `docs/research_notes/data/2026-10-20_l18_group_audit_v1.json`
- INT4 gap raw JSON: `docs/research_notes/data/2026-10-20_l18_int4_gap_check_v1.json`
- Receipt: `docs/research_notes/2026-10-20_l18_adoption_checks_receipt_v1.md`
