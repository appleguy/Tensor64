# Sweep artifact notes

Deterministic generator: `generate.go`; generated rows: **180 sweep challengers plus three fixed SCO-885 rows**. The generator invokes the local native `t64calc` executable for every row's projection MAC count, RSP service arithmetic, PI service arithmetic and strict/physical/stretch RDRAM ledger.

Reproduce on the canonical Tensor64 checkout by building the generator for the host CPU, then pass the local t64calc binary and this directory as arguments. For this run the build target was the detected Apple M2 Ultra (arm64, GOARM64=v8.6); the calculator binary and Go cache stayed under `/Volumes/NVM/AI_Agent_Runtime/tmp/`. `fit_checks.jsonl` is the durable per-row command/receipt stream.

Evidence boundaries: BPB outcomes are measured trained-run anchors from the CE/KD paired selection report and the 8K A2 score; parameter counts are analytical reconstructions from saved model geometry. No rank-smoke or G2-B design evidence was used as trained quality. Candidate BPB is always ANALYTIC (extrapolated) in bits per original UTF-8 byte, with plan-30d rev 5 as the tokenizer basis. The historical 8K anchor used a different tokenizer and remains explicitly mismatched. Candidate latency is an ANALYTIC serialized RSP+PI service proxy; no training, GPU, console, cartridge or WRX80 action was performed.

Every architecture RDRAM fit check is executed through `t64calc ledger`. The calculator has no BPB regression command; the deterministic Go generator fits the stated two-coefficient OLS to the measured-only anchor data and records each residual in `fit_residuals.csv`.

RDRAM ledger allocations are all ANALYTIC and compared by t64calc with its PHYS capacity and POLICY strict/stretch tiers. A ledger pass is arithmetic screening, not proof of a physical build fit. The `frontier.md` note records the accuracy-card tie handling and the absolute-latency limitation.
