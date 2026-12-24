"""Print train_dual.trajectory identity for the current env/args (CPU-only, no CUDA)."""
import json
import sys
import types
from pathlib import Path

tree, schedule_path, qat, qat_start = sys.argv[1:5]
sys.path.insert(0, tree)
try:
    from trainer_core.l1 import recipe_flags as RF  # noqa: E402
except ImportError:  # old tree (work-n1m) has no recipe_flags module
    class RF:
        @staticmethod
        def identity_fields():
            return {}
from trainer_core.l1.train_dual import trajectory  # noqa: E402

args = types.SimpleNamespace(
    backend="torch", sync_checkpoint=False, writer="native", bucket=25,
    checkpoint_every=32, qat=qat, qat_start=int(qat_start),
    manifest_sha256="0" * 64, ranks=1, seed=73,
    schedule=Path(schedule_path) if schedule_path != "-" else None, fork=None,
)
print(json.dumps({"identity": trajectory(args), "identity_fields": RF.identity_fields()}))
