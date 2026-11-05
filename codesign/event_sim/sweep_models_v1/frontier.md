# T64 architecture sweep: analytical throughput/quality frontier

All candidate throughput and quality values below are **ANALYTIC (extrapolated)**. BPB means bits per original UTF-8 byte under the plan-30d rev 5 tokenizer convention; vocabulary comparisons do not use bits/token. RDRAM is the modeled resident footprint. This is a simulator-screening frontier, not an absolute speed or quality claim.

## Quality predictor and measured-only fit

Fit: `BPB = β₀ + β₁ × [log₁₀(P_total) + log₁₀(P_active) + log₁₀(training_positions)]`. The three BPB outcomes are measured trained-run anchors only: CE16K, KD16K and 8K A2 MoE. Parameter counts are reconstructed analytically from their saved architecture geometry; candidate predictions use the same geometry formula. OLS has two coefficients and three observations. CE/KD share the same feature vector, so their difference appears as opposite residuals; the 8K point supplies the second unique feature vector. There is no independent validation point.

Fit coefficients (ANALYTIC): β₀ = 7.690919700; β₁ = -0.270363940.

| Anchor | Measured BPB (MEASURED) | Fit BPB (ANALYTIC) | Residual fit − measured (ANALYTIC) | Positions | Source |
|---|---:|---:|---:|---:|---|
| CE16K | 1.551202 | 1.550825500 | -0.000376500 | 200015872 (MEASURED) | `SCO339_PAIRED_CE_KD_GATE_20261101.md; CE_BPB aggregate; measured trained checkpoint` |
| KD16K | 1.550449 | 1.550825500 | +0.000376500 | 200015872 (MEASURED) | `SCO339_PAIRED_CE_KD_GATE_20261101.md; KD_BPB aggregate; measured trained checkpoint` |
| A2-8K | 1.270108 | 1.270108000 | +0.000000000 | 3000000000 (MEASURED) | `SCO339_PAIRED_CE_KD_GATE_20261101.md; 8K A2 checkpoint BPB; 3.0B positions per T-21 measured-run anchor` |

The predictor is deliberately small and under-supported: two unique feature vectors, three measured outcomes, and a tokenizer mismatch between 8K/16K historical checkpoints. All extrapolated candidate BPB should be treated as a screening hypothesis only. Rank-smoke r128/r192 and G2-B design evidence were excluded because they are not measured trained-run quality results.

## Frontier points

The skyline is limited to rows whose `t64calc ledger` arithmetic is within the strict RDRAM policy tier (7597480 B, POLICY). `quality density` is defined as `(1 / predicted BPB) / resident RDRAM bytes`; higher is better under this explicit normalization. The plotted axes are tok/s up and BPB down; RDRAM bytes are shown as the third resource dimension.

| Row | Architecture | Vocab | Rank | Engram | Context | Tok/s (ANALYTIC) | BPB / UTF-8 byte (ANALYTIC) | Quality density (ANALYTIC, 1/(BPB·RDRAM B)) | RDRAM B (t64calc sum) | Latency tie group |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| G3-C | dense_shared_loop | 16384 | 128 | off | 256 | 0.970858 | 1.713401664 | 1.33840943e-07 | 4360656 | TIE-001 |
| CH-009 | dense | 16384 | 128 | off | 256 | 0.911720 | 1.707009323 | 1.31380385e-07 | 4458960 | TIE-004 |
| CH-010 | dense | 16384 | 128 | on | 256 | 0.911720 | 1.707009323 | 1.31139456e-07 | 4467152 | TIE-004 |
| CH-013 | dense | 24576 | 96 | off | 256 | 0.904831 | 1.667911609 | 1.28895144e-07 | 4651472 | TIE-005 |
| CH-014 | dense | 24576 | 96 | on | 256 | 0.904831 | 1.667911609 | 1.28668538e-07 | 4659664 | TIE-005 |
| CH-015 | dense | 24576 | 128 | off | 256 | 0.883033 | 1.646183413 | 1.2022168e-07 | 5052880 | TIE-007 |
| CH-016 | dense | 24576 | 128 | on | 256 | 0.883033 | 1.646183413 | 1.20027086e-07 | 5061072 | TIE-007 |
| CH-017 | dense | 24576 | 192 | off | 256 | 0.842445 | 1.609063862 | 1.06018896e-07 | 5861968 | TIE-009 |
| CH-018 | dense | 24576 | 192 | on | 256 | 0.842445 | 1.609063862 | 1.05870943e-07 | 5870160 | TIE-009 |
| CH-053 | recurrent_shared_loop | 24576 | 192 | off | 256 | 0.720746 | 1.597037943 | 1.01700731e-07 | 6156880 | TIE-021 |
| CH-054 | recurrent_shared_loop | 24576 | 192 | on | 256 | 0.720746 | 1.597037943 | 1.01565594e-07 | 6165072 | TIE-021 |
| CH-035 | dense | 24576 | 192 | off | 256 | 0.687634 | 1.593186771 | 1.00344418e-07 | 6255184 | TIE-024 |
| CH-036 | dense | 24576 | 192 | on | 256 | 0.687634 | 1.593186771 | 1.00213176e-07 | 6263376 | TIE-024 |
| CH-087 | moe | 24576 | 128 | off | 256 | 0.576378 | 1.586827777 | 1.06098276e-07 | 5939664 | TIE-030 |
| CH-088 | moe | 24576 | 128 | on | 256 | 0.576378 | 1.586827777 | 1.05952147e-07 | 5947856 | TIE-030 |
| CH-089 | moe | 24576 | 192 | off | 256 | 0.558804 | 1.557429527 | 9.51410909e-08 | 6748752 | TIE-032 |
| CH-090 | moe | 24576 | 192 | on | 256 | 0.558804 | 1.557429527 | 9.50257435e-08 | 6756944 | TIE-032 |
| CH-123 | moe | 24576 | 128 | off | 256 | 0.534811 | 1.547745052 | 1.05257015e-07 | 6138320 | TIE-043 |
| CH-124 | moe | 24576 | 128 | on | 256 | 0.534811 | 1.547745052 | 1.0511673e-07 | 6146512 | TIE-043 |
| CH-177 | moe | 24576 | 128 | off | 256 | 0.534113 | 1.547598619 | 1.05196779e-07 | 6142416 | TIE-045 |
| CH-178 | moe | 24576 | 128 | on | 256 | 0.534113 | 1.547598619 | 1.05056667e-07 | 6150608 | TIE-045 |
| CH-125 | moe | 24576 | 192 | off | 256 | 0.519648 | 1.521139088 | 9.46255178e-08 | 6947408 | TIE-047 |
| CH-126 | moe | 24576 | 192 | on | 256 | 0.519648 | 1.521139088 | 9.45140721e-08 | 6955600 | TIE-047 |
| CH-179 | moe | 24576 | 192 | off | 256 | 0.518989 | 1.521012995 | 9.4577602e-08 | 6951504 | TIE-048 |
| CH-180 | moe | 24576 | 192 | on | 256 | 0.518989 | 1.521012995 | 9.44662782e-08 | 6959696 | TIE-048 |
| CH-159 | moe | 24576 | 128 | off | 256 | 0.498990 | 1.518703085 | 1.03923855e-07 | 6335952 | TIE-062 |
| CH-160 | moe | 24576 | 128 | on | 256 | 0.498990 | 1.518703085 | 1.03789661e-07 | 6344144 | TIE-062 |
| CH-161 | moe | 24576 | 192 | off | 256 | 0.485765 | 1.493999709 | 9.36795558e-08 | 7145040 | TIE-065 |
| CH-162 | moe | 24576 | 192 | on | 256 | 0.485765 | 1.493999709 | 9.35722724e-08 | 7153232 | TIE-065 |

Latency tie groups prevent over-ranking candidates within the conservative pairwise threshold of 0.650858666 ms/token, obtained as twice the accuracy card's held-out paired-delta maximum absolute error. The card explicitly says this does not calibrate absolute end-to-end token latency; these groups are only a ranking guard. Engram timing is uncalibrated and Engram on/off therefore gets no timing uplift in this model. The speed proxy serializes t64calc RSP service and fast-PI service, omits CPU/tokenizer/SD costs and grants no overlap, so it is not a physical throughput forecast.

Sweep coverage: 180 generated sweep rows plus 3 fixed SCO-885 arms. `fit_checks.jsonl` contains per-row t64calc MAC, RSP, PI and RDRAM ledger receipts. `fit_residuals.csv` records the measured-only quality fit residuals.
