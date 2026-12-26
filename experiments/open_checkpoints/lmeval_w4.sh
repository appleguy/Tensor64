#!/bin/bash
#SBATCH -J public-slm-lmeval-w4 -p score -w flux --gres=gpu:3070:1 -c 4 --mem=16G -t 1:00:00
#SBATCH -o /mnt/d/t64/lmeval-20261226/job-%j.log
#SBATCH --comment="t64-mlflow:Tensor64 scores (unlinked)"
# trial-te4.5: stock ARC with calibrated W4 body / W8 tied weight proxy (lmeval_w4.py), paired with FP32 job 668.
set -uo pipefail
E=/mnt/d/t64/lmeval-20261226; W=/mnt/d/t64/public-slm-20261226; cd $E
export PYTHONPATH=$W HF_DATASETS_CACHE=/mnt/d/t64/hf/datasets HF_XET_CACHE=/mnt/d/t64/hf/xet OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
CALIB=/srv/wNVM/t64/raw-fresh2-20261214/fineweb_edu_dedup_train-00004-of-00234.jsonl   # trial-te4.1's calibration text
ev() {   # out model revision
  local d=models--${2/\//--}
  export HF_HUB_CACHE=/mnt/d/t64/hf/hub; [ -d $HOME/.cache/huggingface/hub/$d ] && HF_HUB_CACHE=$HOME/.cache/huggingface/hub
  venv/bin/python $W/lmeval_w4.py run --model hf_w4 \
    --model_args pretrained=$2,revision=$3,dtype=float32,trust_remote_code=True,w4_body=w8,w4_calib=$CALIB,w4_info=$E/out/$1/w4.json \
    --tasks arc_easy,arc_challenge --batch_size 16 --device cuda:0 --seed 0 --log_samples --output_path $E/out/$1 \
    && echo "DONE $1" || { echo "FAILED $1"; bad=1; }
}
bad=0
ev pyralm-100m-w4w8gptq EmotionMachine/PyraLM-100M 3e718b7d2d6ea32dbd0d7d8abbca540c0864ecf7
ev pyralm-50m-w4w8gptq EmotionMachine/PyraLM-50M c782811db316b94366e667b39425e92dcd7fbc5c
exit $bad
