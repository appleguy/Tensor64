# Paired tokenizer control — WRX execution

No GPU was used to prepare this. Both are owner-authorized diagnostic arms, not a tokenizer freeze. Main 12K is `cb3f7457546e9428971eacca16bed3a334be7a782944fb154469877dd4dcb48b`; p1 16K is `21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c`. The story-inclusive refit NOTE is `tokenizer_control_v1/refit-v3/NOTE.md` (Vault source); the 50% style cap is limited to identified factory generators, not P1 authors or TinyStories. Architecture is the seed-1996 d512 MoE + Engram-v2 rank-128 file `experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json` SHA `e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92`; the per-seed 12K architecture changes only vocabulary size. `use_engram=false` is the legacy switch, not an Engram-v2 disable.

## Exposure, audit and CPU evidence

Each `seed1996-v2` or `seed1997-v2` manifest binds both replay arms, byte count and ordered source list. Both arms use identical *full original UTF-8 documents in the G2-B sampled-window document order*, including repeat draws; document hashes are checked against the frozen full P2 token store. **This expands each original production window draw to the entire selected document: it is not the original production window stream or weighting.** It is a paired tokenizer experiment, not a G2-B production replay. Extra masked windows align document boundaries and updates; neither arm has an all-masked microbatch. Replay files are UNCLEAN diagnostic, not a new rights/admission verdict. P1 EVAL and story selection disjointness limitations in `BAKEOFF_v2.md` still apply.

| seed | paired bytes | P1 labels | 12K labels | steps each | order SHA-256 |
|---|---:|---:|---:|---:|---|
|1996|634,014,362|151,867,674|157,849,995|1254|`5481abbc119f1f2ceb6cd6933f3c7a8f6929fba7fd3a3c345f68d72e14347012`|
|1997|626,143,669|150,068,812|155,977,189|1239|`a5d012707ecd36142b7b2d02726594a19bc80fa8a3c17dbde0c4ed0bdc9efa9c`|

Each CE fork uses 89,600 aligned windows / 175 updates; roughly 5.02M P1 nonpadding input positions and 3.52M assistant/EOS labels, repeating the 2,133 filter-v1 kept records (~42 uses each). This is deliberately high exposure, not evidence of generalization or a new admission. `ce-kept-v2/manifest.json` pins all source reviews; critic-passed shard-1 additions are not included. New kept data requires rebuilding both arms. CE+Nemotron hard SeqKD is **deferred**, exact request and admission specification in `SEQKD_GENERATION.md`. The four main runs do not depend on it.

CPU `train_t64cs.py`, actual d512/Engram-v2/rank128/12K file, 4 steps at sequence 64: losses 9.3475, 8.6266, 8.3173, 8.2032; no nonfinite. Role-masked user/control labels, supervised explicit EOS and literal-control safety checked. This is a short CPU behavior canary, not a 256-context throughput estimate. Logs: `tokenizer_control_v1/cpu-canary-v1/train-v3.log`. Packed smoke reconstructed all 503 documents' original SHAs in *both* vocabularies.

## PowerShell: probe and main

Run from the deployed merged Tensor64 checkout, with the same WRX Python/environment as the G2-B prereg. Verify the interactive-session `N:` staging share and available space first. Copy and SHA-verify packs, tokenizers, architecture and lockbox from `N:\AI_Agent_Runtime\tmp\t64-tok-gpu-control\stage\working` to local `E:\Tensor64\tok-control-v1`, and retain at least 20 GiB free on E:. The interactive task account can access N:; a noninteractive SSH session may not. The p1 tokenizer and 16K architecture are staged from the pinned checkout. Write all checkpoints locally and copy results back through an interactive task. The commands below never read or write the canonical checkout on the Mac; they are WRX instructions. Each main is a **fresh** run in a new output directory. The tokenizer folder, not the JSON file, is passed to the trainer. The replay manifest hashes all files, tokenizer, architecture and geometry. `val.npz` is intentionally empty: score the frozen answer panel explicitly, not training replay.

```powershell
$ErrorActionPreference = 'Stop'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0' # verify GPU0 is idle and leased before launch
$Repo = 'E:\z-src\tensor64-g2b-canary'
$Py = 'T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$Root = 'E:\Tensor64\tok-control-v1'
$Trainer = Join-Path $Repo 'experiments\t64_quality\train_t64cs.py'
$Arch16 = Join-Path $Root 'repo-inputs\arch16.json'
$Tok16 = Join-Path $Root 'repo-inputs\p1_v1'
$Tok12 = Join-Path $Root 'refit-v3\bpe-12288'
Set-Location $Repo
$PerfArgs = @('--compile','model','--defer-telemetry','--fused-ce','chunked','--pinned-prefetch',
  '--moe-fast','compact','--engram-vector-hash','--device-telemetry','--defer-stats',
  '--moe-telemetry-log-only','--s2-no-sync','--moe-dispatch','static')
function MainArgs([int]$seed, [string]$arm, [string]$save, [bool]$screen) {
  $pair = Join-Path $Root "seed$seed-v2"
  $replay = Join-Path $pair $arm
  $m = Get-Content (Join-Path $replay 'summary.json') -Raw | ConvertFrom-Json
  $steps = if ($screen) { (Get-Content (Join-Path $pair 'screen.json') -Raw | ConvertFrom-Json).steps } else { $m.steps }
  $tok = if ($arm -eq 'p1-16k') { $Tok16 } else { $Tok12 }
  $arch = if ($arm -eq 'p1-16k') { $Arch16 } else { Join-Path $pair 'architecture-12k.json' }
  return @($Trainer,'--data-dir',$replay,'--save-dir',$save,'--tokenizer',$tok,
    '--arch-file',$arch,'--window-replay',$replay,'--g2b-window-replay-sha',$m.replay_manifest_sha256,
    '--seed',"$seed",'--steps',"$steps",'--batch-size','16','--seq-len','256','--grad-accum','32',
    '--mix','general=1','--no-persona-eval','--device','cuda','--lr','0.002',
    '--lr-schedule','wsd','--wsd-cooldown-frac','0.15','--min-lr-frac','0.1',
    '--warmup','100','--qat-start-frac','0.85','--qat-bits','4','--qat-scale','q15',
    '--log-every','1','--val-every','999999','--ckpt-every','999999','--finite-guard','abort','--step-timing') + $PerfArgs
}
# Two-minute sustained probe, on the actual 12K model/replay, separate directory.
# Time after optimizer step 21 (post-compile and step-20 profile); stop cleanly at the next optimizer boundary.
$probe = Join-Path $Root 'wrx-probe-compiled-12k-1996'
$pause = Join-Path $Root 'wrx-probe-compiled-12k-1996.pause'
if ((Test-Path $probe) -or (Test-Path $pause)) { throw 'choose a new probe and pause path' }
$probeArgs = (MainArgs 1996 'refit-12k' $probe $false) + @('--pause-file',$pause,'--qat-start-frac','0', '--torch-profile-dir',(Join-Path $probe 'profile'),'--torch-profile-step','20')
$proc = Start-Process -FilePath $Py -ArgumentList $probeArgs -NoNewWindow -PassThru
while ($true) {
  $proc.Refresh(); if ($proc.HasExited) { throw 'probe exited before warm-up' }
  $progress = Join-Path $probe 'progress.jsonl'
  if ((Test-Path $progress) -and ((Get-Content $progress -Tail 1 | ConvertFrom-Json).step -ge 21)) { break }
  Start-Sleep 2
}
Start-Sleep 120
New-Item -ItemType File -Path $pause | Out-Null
$proc.WaitForExit(); if ($proc.ExitCode -ne 0) { throw 'probe failed' }
# Measure exact valid labels in the timed replay interval, not padded slots.
$probeReplay = Join-Path $Root 'seed1996-v2\refit-12k'
Get-Content (Join-Path $probe 'progress.jsonl') | Where-Object { ($_ | ConvertFrom-Json).step -ge 21 } | Set-Content (Join-Path $probe 'progress-warm.jsonl')
$rate = & $Py -m experiments.teacher_transfer_v1.tokenizer_choice_v1.probe_rate --progress (Join-Path $probe 'progress-warm.jsonl') --replay $probeReplay | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $null -eq $rate) { throw 'probe rate measurement failed' }
$rate | ConvertTo-Json | Set-Content (Join-Path $probe 'measured-rate.json')
$Screen = [bool]$rate.screen  # true iff actual label rate <55,000/s
foreach ($seed in 1996,1997) {
  foreach ($arm in 'p1-16k','refit-12k') {
    $save = Join-Path $Root "wrx-main-$seed-$arm"
    $args = (MainArgs $seed $arm $save $Screen) + @('--torch-profile-dir',(Join-Path $save 'profile'),'--torch-profile-step','20')
    & $Py @args
    if ($LASTEXITCODE -ne 0) { throw "main failed: $seed $arm" }
  }
}
```

The shrink prefixes end at identical complete-document, 512-window update boundaries: 1996 step **917**, 463,395,148 paired bytes, 111,033,516 P1 labels; 1997 step **909**, 459,200,785 paired bytes, 110,103,281 P1 labels. Both same-seed arms use the same prefix. The screen is not the 150M experiment; extend if incoherent or imprecise. The QAT-enabled two-minute probe is conservative for the non-QAT portion; log this choice and compare actual throughput by phase.

## CE forks, answer BPB, correctness

The trainer's `--g2b-replay-from` creates a fresh optimizer and resets replay/step to zero from a **SHA-pinned complete main latest.pt**; it checks same tokenizer, seed, architecture and a distinct bound replay. The parent must have been generated by the updated trainer in this commit. Resuming a fork keeps the parent hash and replay binding. Run after *all four* mains; never use the QAT probe as a parent.

```powershell
foreach ($seed in 1996,1997) {
  foreach ($arm in 'p1-16k','refit-12k') {
    $pair = Join-Path $Root "ce-seed$seed-v1"
    $replay = Join-Path $pair $arm
    $m = Get-Content (Join-Path $replay 'summary.json') -Raw | ConvertFrom-Json
    $tok = if ($arm -eq 'p1-16k') { $Tok16 } else { $Tok12 }
    $arch = if ($arm -eq 'p1-16k') { $Arch16 } else { Join-Path $pair 'architecture-12k.json' }
    $parent = Join-Path $Root "wrx-main-$seed-$arm\latest.pt"
    $parentSha = (Get-FileHash -Algorithm SHA256 $parent).Hash.ToLowerInvariant()
    $save = Join-Path $Root "wrx-ce-$seed-$arm"
    & $Py $Trainer --data-dir $replay --save-dir $save --tokenizer $tok --arch-file $arch `
      --window-replay $replay --g2b-window-replay-sha $m.replay_manifest_sha256 `
      --g2b-replay-from $parent --g2b-replay-from-sha $parentSha --seed $seed --steps $m.steps `
      --batch-size 16 --seq-len 256 --grad-accum 32 --mix general=1 --no-persona-eval --device cuda `
      --lr 0.0001 --lr-schedule wsd --wsd-cooldown-frac 0.10 --min-lr-frac 0.1 --warmup 128 `
      --qat-start-frac 0 --qat-bits 4 --qat-scale q15 --log-every 1 --val-every 999999 `
      --ckpt-every 999999 --finite-guard abort --step-timing --torch-profile-dir (Join-Path $save 'profile') --torch-profile-step 20 @PerfArgs
    if ($LASTEXITCODE -ne 0) { throw "CE fork failed: $seed $arm" }
  }
}
# Main model answer BPB, no EOS/control in numerator; repeat for the CE outputs if desired.
$panel = Join-Path $Root 'tokenizer_choice_v2\lockbox.jsonl'
foreach ($seed in 1996,1997) {
  foreach ($arm in 'p1-16k','refit-12k') {
    $tok = if ($arm -eq 'p1-16k') { $Tok16 } else { $Tok12 }
    $dir = Join-Path $Root "wrx-main-$seed-$arm"
    & $Py -m experiments.teacher_transfer_v1.tokenizer_choice_v1.score_answer_bpb --panel $panel `
      --checkpoint (Join-Path $dir 'final.pt') --tokenizer (Join-Path $tok 'tokenizer.json') --device cuda > (Join-Path $dir 'answer-bpb.json')
    if ($LASTEXITCODE -ne 0) { throw 'BPB evaluation failed' }
  }
}
& $Py -m experiments.teacher_transfer_v1.tokenizer_choice_v1.compare_answer_bpb `
  --p1-1996 (Join-Path $Root 'wrx-main-1996-p1-16k\answer-bpb.json') `
  --p1-1997 (Join-Path $Root 'wrx-main-1997-p1-16k\answer-bpb.json') `
  --t12-1996 (Join-Path $Root 'wrx-main-1996-refit-12k\answer-bpb.json') `
  --t12-1997 (Join-Path $Root 'wrx-main-1997-refit-12k\answer-bpb.json')
```

Future fresh correctness panel: `correctness_panel/panel.jsonl` under the staged control root, separately arranged by the factory, ≥600 unique `id` fields. Fact items are open-book: the `prompt` is the user-turn text containing a sentence-aligned source context and its question. Render it as native `[BOS, USER, prompt, EOT, ASSISTANT]` using `experiments/g2b_sft_design/templates.py`; do not treat these facts as closed-book recall. Freeze prompt/reference SHA first. Obtain independent blind ratings, adjudicate disagreements and retain the blind mapping; unblind only after ratings freeze. The scorer expects exactly one `{prompt_id, model_seed, arm, correct}` record for every prompt × seed × arm; `arm` is `12k` or `16k`, `correct` is Boolean. After unblinding:

```powershell
& $Py -m experiments.teacher_transfer_v1.tokenizer_choice_v1.score_correctness `
  --panel (Join-Path $Root 'correctness_panel\panel.jsonl') `
  --ratings (Join-Path $Root 'correctness_panel\ratings-unblinded.jsonl')
```

Selection lockbox SHA is `3fd4d49e6c55d3750052a54bb96646e2cabcb421bbab687d4036044a8264b957`. Its rows are mostly document continuations and it is not the fresh correctness panel. Paired bootstrap resamples prompts jointly across both seeds; it is conditional on those two seeds and does not quantify training-seed uncertainty. The comparison checks complete ordered row indices, byte counts, panel hash, distinct checkpoint hashes and matching tokenizer hash within each arm, but these are reported values rather than independent authentication of execution or row-to-output binding. It reports prompt-clipping counts and mismatches per seed; equal clipping flags do not prove that the tokenizers exposed the same prompt bytes. Also report EOS, length compliance, calibrated N64 ms per answer and full RDRAM high-water. Log source bytes, labels, padded slots, steps and wall time; `profile/summary_step20.json` includes a torch-profiler FLOP estimate, explicitly incomplete for unsupported/fused kernels. Do not report that estimate as complete FLOPs; obtain hardware FLOP counts if needed.

A win requires same direction in both seeds plus ≥0.01 BPB with paired interval excluding zero, or ≥3 percentage points correctness, or ≥2% calibrated latency with no quality regression. A practical tie ships 12K; incoherent/wide-interval results require extending, not forcing a winner. Full 4 mains plus 4 CE forks process about 745M padded slots: ~2.76 GPU-hours at 75K slots/s or ~3.76 at 55K, excluding startup, profiling, saves and scoring. Throughput is measured, not promised; SeqKD generation/forks add cost and are not included.
