@echo off
rem D512 retro run resumed on the W680 RTX 3090 (index 0, 240 W cap). Same trainer args as ../run_retro.sh; resumable: rerun this file.
rem usage: run_retro_w680.bat [extra trainer args]   (EAGER=1 in the environment drops --compile for the eager fallback)
set R=C:\w680\d512
set SAVE=%R%\save
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set CUDA_VISIBLE_DEVICES=GPU-a2f24189-1da3-8b2b-db58-abba5a12904c
set PYTHONDONTWRITEBYTECODE=1
set PYTHONUTF8=1
set PYTHONPATH=%R%\code
if not exist "%SAVE%\latest.pt" (echo no latest.pt in %SAVE%: refusing to start from scratch & exit /b 3)
if not exist "%SAVE%\profile" mkdir "%SAVE%\profile"
set COMPILE=--compile model
if "%EAGER%"=="1" set COMPILE=
cd /d %R%\code
C:\w680\t64\Scripts\python.exe experiments\t64_quality\train_t64cs_retro.py ^
  --data-dir %R%\mix --save-dir %SAVE% ^
  --tokenizer %R%\frozen\tokenizer.json --arch-file %R%\frozen\architecture.json ^
  --seed 1996 --steps 50000 --batch-size 16 --seq-len 256 --grad-accum 32 ^
  --mix fineweb=0.17,tinystories=0.53,instruct=0.30 --no-persona-eval --device cuda ^
  --lr 0.0004 --lr-schedule wsd --wsd-cooldown-frac 0.15 --min-lr-frac 0.1 --warmup 100 ^
  --weight-decay 0.1 --engram-lr-mult 5.0 --aux-coef 0.01 ^
  --qat-start-frac 0 --qat-bits 4 --qat-scale q15 ^
  --log-every 100 --val-every 1000 --val-seqs 128 --ckpt-every 1908 --keep-ckpts 6 ^
  --ckpt-every-minutes 20 --latest-generations 2 --finite-guard abort --step-timing ^
  %COMPILE% --defer-telemetry --fused-ce chunked --pinned-prefetch --moe-fast compact ^
  --engram-vector-hash --device-telemetry --defer-stats --moe-telemetry-log-only --s2-no-sync --moe-dispatch static ^
  --torch-profile-dir %SAVE%\profile --torch-profile-step 20 %*
