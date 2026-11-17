@echo off
rem Long resumable D640 run on the r13 winner (pin default); re-run this file to resume after a preemption (PAUSE file in the save dir).
rem Isolated D640 perf-slice launcher; never targets the D512 run or RTX 3070.
rem Usage: set T64_RUN_NAME=arm-name && run_d640_perf_w680.bat [trainer overrides]
rem W680 defaults to P-core pinning; pass --no-pin-p-cores to opt out.
rem GetLogicalProcessorInformationEx: class 1 = logical CPUs 0-15 (P), class 0 = 16-23 (E).
setlocal
set R=D:\w680\d640-perf2-20261116
if exist "%R%\STOP" (
  echo [safety] D640 perf suite stopped; refusing to start another trainer
  exit /b 97
)
powershell.exe -NoProfile -Command "$v=(Get-Counter '\GPU Adapter Memory(luid_0x00000000_0x0001219b_phys_0)\Shared Usage').CounterSamples[0].CookedValue; if ($v -gt 268435456) { exit 98 }"
if errorlevel 1 (
  echo [safety] W680 3090 shared usage is above the idle headroom gate
  exit /b 98
)
set NAME=%T64_RUN_NAME%
if not defined NAME set NAME=long_pinned
set BATCH=%T64_BATCH_SIZE%
if not defined BATCH set BATCH=16
set ACCUM=%T64_GRAD_ACCUM%
if not defined ACCUM set ACCUM=32
set MOE=%T64_MOE_FAST%
if not defined MOE set MOE=compact
if %BATCH% GTR 16 if not "%T64_ALLOW_BATCH_SCALE%"=="1" (
  echo [safety] refusing batch-size scale-up without an explicit headroom admission
  exit /b 97
)
set SAVE=%R%\runs\%NAME%
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set CUDA_VISIBLE_DEVICES=GPU-a2f24189-1da3-8b2b-db58-abba5a12904c
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHONPATH=%R%\code
if not exist "%SAVE%" mkdir "%SAVE%"
C:\w680\t64\Scripts\python.exe -u "%R%\code\experiments\t64_quality\train_t64cs_d640_perf2.py" ^
  --data-dir "%R%\data" --save-dir "%SAVE%" ^
  --tokenizer "%R%\frozen\tokenizer.json" --arch-file "%R%\frozen\architecture.json" ^
  --init-from "%R%\init\d640-step38160.pt" ^
  --seed 1996 --steps 8000 --batch-size %BATCH% --seq-len 256 --grad-accum %ACCUM% ^
  --mix fineweb=0.047,tinystories=0.653,instruct=0.30 --no-persona-eval --device cuda ^
  --lr 0.0004 --lr-schedule wsd --wsd-cooldown-frac 0.15 --min-lr-frac 0.1 --warmup 100 ^
  --weight-decay 0.1 --engram-lr-mult 5.0 --aux-coef 0.01 ^
  --qat-start-frac 0 --qat-bits 4 --qat-scale q15 ^
  --log-every 50 --val-every 1000 --val-seqs 32 --ckpt-every 1908 --keep-ckpts 6 ^
  --ckpt-every-minutes 20 --latest-generations 2 --finite-guard abort --step-timing ^
  --compile model --defer-telemetry --fused-ce chunked --pinned-prefetch --moe-fast %MOE% ^
  --engram-vector-hash --device-telemetry --defer-stats --moe-telemetry-log-only --s2-no-sync --moe-dispatch static ^
  --torch-profile-dir "%SAVE%\profile" --torch-profile-step 20 --pause-file "%SAVE%\PAUSE" ^
  --perf-coalesce 2 --perf-recompile-limit 32 %*
set T64_TRAINER_RC=%ERRORLEVEL%
echo T64_TRAINER_RC:%T64_TRAINER_RC%
exit /b %T64_TRAINER_RC%
