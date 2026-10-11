@echo off
set PYTHONIOENCODING=utf-8
set HF_HOME=T:\z-scratch\t64q1\hf_home
cd /d T:\z-scratch\t64q1\repo
T:\z-scratch\t64q1-venv\Scripts\python.exe -u experiments\t64_quality\train_t64cs.py --data-dir T:\z-scratch\t64q1\data --save-dir T:\z-scratch\t64q1\runs\t64cs_hybrid_50k_20261011 --steps 50000 --batch-size 32 --seq-len 256 --ckpt-every 5000 --val-every 1000 --persona-samples 2 >> T:\z-scratch\t64q1\runs\t64cs_hybrid_50k_20261011.log 2>&1
