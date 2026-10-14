"""Run the locked 48x128 eval with the checkpoint's recorded qat_bits fake-quant.

Wrapper only: eval_english_facts_checkpoint_v2.py is unchanged. Usage: same argv as it.
"""
import runpy
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.t64_quality.qat_bits_v1 import apply_qat_bits  # noqa: E402

argv = sys.argv[1:]
ck = torch.load(argv[argv.index("--checkpoint") + 1], map_location="cpu", weights_only=True)
apply_qat_bits(int(ck.get("qat_bits", 4)))
del ck
sys.argv = [str(REPO / "experiments/t64_quality/eval_english_facts_checkpoint_v2.py"), *argv]
runpy.run_path(sys.argv[0], run_name="__main__")
