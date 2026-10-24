L18d (NorMuon vs AdamW at 1 B tokens) argv files, derived 2026-10-23 from the L18c launcher files
(tmp/t64-lead/r38/c/launcher/C_{normuon,adamw2e3}_s1997.command.json, WRX paths already) by changing ONLY
--steps 1526->7630, --ckpt-every 1526->7630 and --save-dir -> F:\Tensor64\runs\L18d_<opt>_s1997 (ledger entry
"PRE-REGISTRATION, L18d" 22:4x). Policy exclusion sha256 and all recipe flags are unchanged. The launcher/cmd/log/
val paths of the original files are dropped; wrx-lead builds them. Rule and metric: the ledger entry.
