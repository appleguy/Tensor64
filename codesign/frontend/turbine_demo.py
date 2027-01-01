"""What IREE's own PyTorch import does with the same layer and its custom operations."""
import collections
import re
import sys

import torch
from iree.turbine import aot

import frontend as f

_, model = f.build("inputs/moe.json")
args = (torch.randn(1, 1, 512), torch.arange(1)[None])
try:
    out = aot.export(f.OneLayer(model, 0).eval(), args=args, strict_export=False)
except Exception as e:
    sys.exit(f"turbine export FAILED: {type(e).__name__} {str(e)[:400]}")
text = out.mlir_module.operation.get_asm(large_elements_limit=8)
print("turbine import to MLIR ok:", len(text.splitlines()), "lines; torch.operator calls:",
      dict(collections.Counter(re.findall(r'torch\.operator "([^"]+)"', text))))
try:
    out.compile(target_backends=["llvm-cpu"], save_to=None)
    print("compile ok")
except Exception as e:
    print("compile FAILED:", next((l.strip()[:200] for l in str(e).splitlines() if "error:" in l), str(e)[:200]))
