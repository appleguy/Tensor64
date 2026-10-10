@echo off
set HF_HOME=T:\z-scratch\t64q1\hf_home
set PYTHONIOENCODING=utf-8
T:\z-scratch\t64q1-venv\Scripts\python.exe -u T:\z-scratch\t64q1\repo\experiments\t64_quality\train.py --data-dir T:\z-scratch\t64q1\data --checkpoints-dir T:\z-scratch\t64q1\checkpoints --max-steps 4000 --batch-size 64 --log-interval 50 --eval-interval 1000 --warmup-steps 200 --qat-ratio 0.25 --fresh > T:\z-scratch\t64q1\pilot.log 2>&1
