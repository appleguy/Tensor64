# WRX80 G2-B runbooks — prepared, not run

**GPU0 4090 OOM correction:** the new production schedule uses 16 sequences/micro-batch x 32 accumulation x 256 tokens = 131,072 input slots/update; `Base-Args` now reads this geometry from the SHA-bound bundle rather than hardcoding 32x16. Both `main.ps1` and `branch.ps1` set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before CUDA starts. The GPU0 pending canary and exact re-stage commands are in `/Volumes/NVM/Tensor64-Private/working/g2b-production-freeze-v1/WRX80_CANARY.md`. The existing v6 candidate final bundle below still pins 32x16, and **must not be launched on the 4090 for this fix**. Independently re-finalize a new 16x32 candidate from the new frozen-architecture pending bundle and substitute its new verified path/SHA in the production commands. GPU1 examples below are historical launch templates, not GPU0 canary instructions.

These scripts do not confer admission, lease, trajectory-gate, seed or spending authorization. Run only after the owner freezes the bundle/seeds, the pinned PREREG trajectory rule is accepted, the CUDA resume canary passes, and the GPU1 lease holder approves. Do not stage EVAL/lockbox. Use PowerShell **7**, the bound Tensor64 checkout at `R:\Tensor64`, CUDA PyTorch, and a persistent local `E:` volume. The scheduled task account must be able to access the checkout and local paths after reboot; mapped network drives are not available to startup tasks unless separately mounted. Install dependencies and ensure `python` and `nvidia-smi` are on that account's PATH. No commands here have been executed on WRX80.

`main.ps1` calls `stage_wrx80`, pins the staged bundle and source SHA, checks the specified physical GPU's **memory.used** (default ≤32 MiB, including WSL allocations invisible in Windows process lists), sets CUDA visibility, and starts one seed from the bundle seed list. It serializes its scripts via a per-GPU lock in the chosen run root. The trainer writes latest and previous generations every 500 steps or 20 minutes; on a native crash it retries at most three times from a checkpoint, never from step zero. A Python error/finite error, explicit pause (`REQUEST_PAUSE`), missing checkpoint, or unknown/changed binding stops for investigation. A crash before the first checkpoint requires human intervention, not a silent restart. A normal stable hold produces `seed-<seed>-main\HOLD.json` referencing the verified latest hold; actual hold comes from the staged bundle, not a hardcoded 19,465 (the conservative fallback holds at **18,615**). `branch.ps1` finalizes the supplied independently admitted Windows-local branch draft against that exact hold, resumes decay, and starts fresh-optimizer SFT or records the bound skip. Different seeds have independent directories and branch plans. Do not run competing software or use a different run root on the same leased GPU; the lock only coordinates scripts sharing a run root.

Example, the SHA below is for the conditional chat-scaled v6 candidate; choose an **owner-selected seed present in the chosen bundle**, and use the real source map(s). This example is not authorization:

```powershell
Set-Location R:\Tensor64
# After the owner decision, choose exactly one: 'frozen' or 'ffnA'. Never reuse a staged directory across choices.
$choice = 'frozen'  # change this one line to 'ffnA' only if owner approves
$source,$sha = if ($choice -eq 'frozen') { 'P:\working\g2b-production-freeze-v1\candidate-general-only-chat-scaled-v7-16x32\bundle.json', '5ef6bf54498d547198f1fb0574723e28e30b7b70bb7cbe3da3dbcb07a99ad096' } elseif ($choice -eq 'ffnA') { 'P:\working\g2b-production-freeze-ffnA-v1\fallback-chat-scaled\bundle.json', 'c780c4c5dc8a5fee999482ba3e364530d7c652d0f7b467080f67fe42278e95e3' } else { throw 'Unknown architecture selection' }
$stage = "E:\Tensor64\g2b-prod-$choice"
$runs = "E:\Tensor64\g2b-runs-$choice"
$seed = 1996  # example only; must be in owner-frozen list
$map = @('/Volumes/Vault/Agentic/Tensor64=P:\', '/Volumes/NVM/AI_Coding_Projects/Tensor64=R:\Tensor64')
& .\experiments\g2b_sft_design\wrx80\main.ps1 -SourceBundle $source -SourceSha $sha -StageDir $stage -RunRoot $runs -Seed $seed -Gpu 1 -SourceMap $map -Authorized
```

After actual hold, stage the independently screened and rights-approved decay/SFT branch manifest sources, receipts and append-only chat token stores onto WRX80; create an admitted draft branch bundle using **the staged stable bundle SHA** in `stage-result.json` (stage_wrx80 changes path bytes and thus its SHA). Empty SFT supply uses a hash-pinned TRAIN/SFT manifest with `empty_sft: true`, `sources: []`, declared `train_source_families`, separately matching rights and leakage receipts, and the decay store reused as SFT store. Do not fabricate PASS receipts. Supply the draft and its independently verified SHA:

```powershell
$draft = 'E:\Tensor64\g2b-admission\draft-branch.json'
$draftSha = '<INDEPENDENTLY_VERIFIED_DRAFT_SHA>'
& .\experiments\g2b_sft_design\wrx80\branch.ps1 -StageDir $stage -RunRoot $runs -DraftBranch $draft -DraftSha $draftSha -Seed $seed -Gpu 1 -Authorized
```

For automatic restart **after reboot**, register the appropriate script as a Windows startup scheduled task under the same authorized account. First replace every placeholder and use local paths or services that mount inputs before the task starts. The task needs `pwsh.exe` and the checkout available on boot; a startup task does not magically mount network drives. Example for the frozen v6 main (register only after approvals; use a dedicated least-privilege account with the correct GPU and file permissions). If the owner selects FFN-A, replace the bundle path, SHA, stage directory and run root below with the chosen values above; this static scheduled-task example does not inherit `$choice`:

```powershell
$cred = Get-Credential  # approved task account; do not put the password in a script
$arg = '-NoProfile -NonInteractive -File "R:\Tensor64\experiments\g2b_sft_design\wrx80\main.ps1" -SourceBundle "P:\working\g2b-production-freeze-v1\candidate-general-only-chat-scaled-v7-16x32\bundle.json" -SourceSha 5ef6bf54498d547198f1fb0574723e28e30b7b70bb7cbe3da3dbcb07a99ad096 -StageDir "E:\Tensor64\g2b-prod-v7-16x32" -RunRoot "E:\Tensor64\g2b-runs-v7-16x32" -Seed <OWNER_SEED> -Gpu 1 -Authorized'
$act = New-ScheduledTaskAction -Execute (Get-Command pwsh.exe).Source -Argument $arg
$trigger = New-ScheduledTaskTrigger -AtStartup
Register-ScheduledTask -TaskName 'T64-G2B-main-seed' -Action $act -Trigger $trigger -User $cred.UserName -Password $cred.GetNetworkCredential().Password
```

Run the command once interactively to stage while source mounts are available; subsequent startup runs use and verify the cached staged SHA without reopening the source. Disable/unregister the main task at HOLD, then register a **separate** startup task with the branch command and its local draft/SHA; do not register both for the same seed. For example, after disabling the main task and preparing the local draft, register the branch task with the same `$cred` and `$trigger`:

```powershell
Disable-ScheduledTask -TaskName 'T64-G2B-main-seed'
$branchArg = '-NoProfile -NonInteractive -File "R:\Tensor64\experiments\g2b_sft_design\wrx80\branch.ps1" -StageDir "E:\Tensor64\g2b-prod-v7-16x32" -RunRoot "E:\Tensor64\g2b-runs-v7-16x32" -DraftBranch "E:\Tensor64\g2b-admission\draft-branch.json" -DraftSha <INDEPENDENTLY_VERIFIED_DRAFT_SHA> -Seed <OWNER_SEED> -Gpu 1 -Authorized'
$branchAct = New-ScheduledTaskAction -Execute (Get-Command pwsh.exe).Source -Argument $branchArg
Register-ScheduledTask -TaskName 'T64-G2B-branch-seed' -Action $branchAct -Trigger $trigger -User $cred.UserName -Password $cred.GetNetworkCredential().Password
```

The task account, pinned code and software environment must remain unchanged. A task failure is not authority to override a stop. Verify task history and markers after reboot. Create `REQUEST_PAUSE` in the phase's save directory to stop at a checkpoint; remove it only with authorization. No watchdog automatically clears safety stops.

At J4's illustrative 25,600 input slots/s, one update takes 5.12 s excluding overhead: stable = `branch_step × 5.12 / 3600` hours (nominal 19,465 ≈27.68 h; conditional v6 18,615 ≈26.48 h); decay = `(main_updates - branch_step) × 5.12 / 3600` (nominal 3,435 ≈4.89 h; v5 3,285 ≈4.67 h); SFT = `planned_updates × 5.12 / 3600`, or zero for skip. Add staging, checkpoint, validation, hash and startup overhead; measure actual throughput. Times are estimates, not a lease or observed performance.
