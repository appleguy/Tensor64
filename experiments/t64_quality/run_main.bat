@echo off
set HF_HOME=T:\z-scratch\t64q1\hf_home
set PYTHONIOENCODING=utf-8
T:\z-scratch\t64q1-venv\Scripts\python.exe -u T:\z-scratch\t64q1\repo\experiments\t64_quality\train.py --data-dir T:\z-scratch\t64q1\data --checkpoints-dir T:\z-scratch\t64q1\checkpoints --max-steps 195000 --batch-size 64 --log-interval 100 --eval-interval 5000 --warmup-steps 1500 --qat-ratio 0.25 > T:\z-scratch\t64q1\main.log 2>&1
