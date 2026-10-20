# Cloud capacity ladder, stage 2: review of codesign's specs and runbook (T64 Lead, 2026-10-20 16:5x PDT)

Reviews `2026-10-20_cloud_capacity_ladder_specs_v1.md` (t64-codesign, peer, not owner approval) against the owner's selector
"Probe, then ladder (Recommended)" (~16:2x 10-20; option text in ledger and cursor). No spend happened for this note.

## Verdict: PASS, with the conditions below

The arm set, argv, lift rule, validity gates, noise floor and scoring match the owner's option text (6 compiled runs, 650M tokens,
4090 pods: control L255 x2 seeds, MoE 32x512, Engram 12x table, FFN 1344, ping-pong 2x2). Spot-checked: X0 argv in
`capacity_ladder_v1.json` = the W5P X0 arch, `--compile model`, lr 1e-3, warmup 248, WSD 10 %, QAT INT4 from 85 %, 4,959 steps x 131,072
= 649,986,048 tokens, val every 1,240 steps on 8,192 windows. Conditions:

1. **Stack smoke before every long run** (the probe package had two bugs; the arms C1 / C2 / C3 have never run on torch 2.9.1):
   `ladder_runner --arms <pod arms> --smoke 30` on each pod, 30 steps per arm with QAT switching at step 26, val shrunk to 256 windows.
   Pass = rc 0, finite loss, peak < 23 GB, steady rate within 2x of the plan. C2 falls back to `--moe-dispatch legacy` (same math) if static
   dispatch will not compile on 2.9.1; record it. A smoke failure is fixed on the Mac and the pod re-staged only if the fix is one line.
2. **All 2.0B train tokens in `train_fineweb.bin`** (codesign's request, accepted: a 650M file would repeat ~37 % of the draws and favour
   the memorising arms). ~4 GB per pod; the WRX80 slice is pulled to the Mac once (`ssh wrx80` works), concatenated, SHA-256 listed,
   then pushed to each pod by scp.
3. **Disk**: container disk 60 GB per pod (data 4 GB + C1 `latest.pt` ~9.8 GB + `final.pt` 3.3 GB + venv/caches). The runner deletes
   `latest.pt` and the inductor cache after each arm.
4. **Kill rules are coded** (`experiments/cloud_probe/ladder_runner.py`, tested on a fake trainer): non-finite loss/grad norm; peak
   allocated >= 23 GB; marginal tok/s below the floor (150k dense, 60k MoE) twice after step 200; per-arm wall timeout (60 / 65 / 110 min).
5. **No count-init** (codesign's choice, accepted: new code in a paid run). C1 uses the existing Engram v2 init like the W5 X2 arm.
6. **Export is `final.pt` + `progress.jsonl` + `run_meta.json` + `stdout.log` per arm only**, public-data-trained; copy back to
   `/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/cloud_ladder/results/<arm>/`, zhash, then delete the pods.

## What stage 1 changed (ledger 16:4x)

The 4090 runs the control at 327.9k tok/s steady (not codesign's 272k estimate); compile 10 s; QAT recompile 7 s once. Class = 4090
(the 5090 was only 1.28-1.31x). Times per arm at the 4090 rate (dense arms measured for X0, others scaled; C2 is the one unknown):

| Arm | tok/s plan | 650M tokens | wall timeout | floor |
|---|---:|---:|---:|---:|
| X0_ctrl_s1996 / s1997 | 328k (measured) | 33 min | 60 | 150k |
| C1_engram12x | ~310k | ~35 min | 65 | 150k |
| C3_pingpong2x2 | ~300k | ~36 min | 65 | 150k |
| C4_ffn1344 | ~310k | ~35 min | 65 | 150k |
| C2_moe32x512 | ~160k (WRX80 132-152k x ~1.2, unmeasured) | ~68 min | 110 | 60k |

## Pod plan (4 x RTX 4090 Secure, $0.89/h each = $3.56/h while all run; EU-RO-1 HIGH stock at 16:2x, re-read before create)

| Pod | Arms (sequential) | Compute | + setup/smoke/upload ~15-20 min |
|---|---|---:|---:|
| P1 | C2_moe32x512 | ~68 min (cap 110) | ~85 min |
| P2 | X0_ctrl_s1996 then C1_engram12x | ~68 min | ~85 min |
| P3 | X0_ctrl_s1997 then C3_pingpong2x2 | ~69 min | ~85 min |
| P4 | C4_ffn1344 | ~35 min | ~55 min |

Expected: 310 pod-minutes = ~5.2 pod-hours = **~$4.6**; ceiling with every timeout hit: P1 130 + P2 145 + P3 145 + P4 85 = 505 min =
8.4 h = **~$7.5**. Both are inside the option text's "$7-12" and far from the $25 stop line / $30 cap. Wall-clock ~1.5-2.5 h.
Billing read: `list-pod-billing` showed 0 records after stage 1, so spend is tracked as price x time and the prepaid $30 with
auto-recharge OFF is the real hard stop; re-read `list-pod-billing` after the run and report both numbers.

## Sequence (every step logged to `/Volumes/NVM/AI Agent Runtime/state/runpod/launch_log.jsonl`)

0. Wait until ALL of: the G2 pod slice exported (data lead, ~8 PM PDT; `export_manifest.json` with per-shard SHA-256, locked-eval pass
   finished), this verdict, and a verbatim re-read of the option text right before the first create. Quote $0.89/h x 4 in the same message.
1. Pull shards to the Mac (`/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/cloud_ladder/data/`), verify per-shard SHA-256, `cat` to
   `train_fineweb.bin`, `val.bin` -> `val_fineweb.bin`, write `expected_data.sha256`, copy the frozen tokenizer files.
2. `git archive` closure from the launch SHA (`experiments/cloud_probe/ops/` scripts; closure list in tmp/t64-lead/r31/closure_files.txt,
   CPU-checked for all six arms), create the 4 pods (`create-pod`, image `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404`, 22/tcp, one-off
   key `probe_ed25519`, container disk 60 GB, `gpu.minCudaVersion` 12.8, Secure), read back each with `get-pod`.
3. `ladder_stage.sh HOST PORT TAG REPO_TAR DATA_DIR` for all four in parallel (watch the Mac uplink), then
   `ladder_runner --arms <pod arms> --smoke 30` on each pod; fix or fall back per condition 1.
4. Launch `nohup ladder_runner --arms <pod arms>` per pod; one background waiter `ladder_wait.sh PODS_TSV <deadline>`; the first 200
   steps of each arm are checked for rate and memory by me once, not polled.
5. Copy back, zhash, **delete all four pods**, `list-pods = []`, `list-network-volumes = []`, ledger entry, tell the owner in one line.
6. HARD STOPS: delete everything at launch + 3 h even if an arm is still running; delete at once if price x time reaches $25 or the
   smoke cannot be fixed within ~20 min of pod time.

## Hand-off to scoring

t64-codesign scores the four-point val curve and the lift rule from `progress.jsonl` (primary: `val_nll_fineweb` at step 4,959), runs the
validity gates, then scores MC600 / G1 views locally on the exported `final.pt` files and maps the survivors to N64 ms/token.
