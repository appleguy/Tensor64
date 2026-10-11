@echo off
set PYTHONIOENCODING=utf-8
set HF_HOME=T:\z-scratch\t64q1\hf_home
set RUNS=T:\z-scratch\t64q1\runs
:wait
findstr /C:"Training complete" %RUNS%\t64cs_hybrid_50k_20261011.log >nul 2>&1
if errorlevel 1 (
  timeout /t 300 /nobreak >nul
  goto wait
)
cd /d T:\z-scratch\t64q1\repo
T:\z-scratch\t64q1-venv\Scripts\python.exe -u experiments\t64_quality\train_t64cs.py --data-dir T:\z-scratch\t64q1\data --save-dir %RUNS%\t64cs_ablate_noengram_50k_20261011 --arch "{\"use_engram\": false}" --steps 50000 --batch-size 32 --seq-len 256 --ckpt-every 5000 --val-every 1000 --persona-samples 2 >> %RUNS%\t64cs_ablate_noengram_50k_20261011.log 2>&1
T:\z-scratch\t64q1-venv\Scripts\python.exe -u experiments\t64_quality\train_t64cs.py --data-dir T:\z-scratch\t64q1\data --save-dir %RUNS%\t64cs_ablate_recurrent_only_50k_20261011 --arch "{\"use_engram\": false, \"use_moe\": false, \"shared_ffn_hidden\": 1408}" --steps 50000 --batch-size 32 --seq-len 256 --ckpt-every 5000 --val-every 1000 --persona-samples 2 >> %RUNS%\t64cs_ablate_recurrent_only_50k_20261011.log 2>&1
