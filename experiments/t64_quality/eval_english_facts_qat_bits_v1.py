"""Run the locked 48x128 eval with the checkpoint's recorded qat_bits fake-quant.

Wrapper only: eval_english_facts_checkpoint_v2.py is unchanged. Usage: same argv as it, plus optional
  --loops D            run with recurrence depth D (depth_override_v1; D > trained clamps to last step embedding)
  --depth-nll-v2-root R --depth-nll-audit-root A [--depth-nll-seqs N]
                       also write depth_nll.json (val NLL at depth D, locked-eval-excluded general/reasoning val)
Without these flags behaviour is unchanged.
"""
import runpy
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.t64_quality.qat_bits_v1 import apply_qat_bits  # noqa: E402

argv = sys.argv[1:]


def _pop(name, default=None):
    if name in argv:
        i = argv.index(name)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return default


depth = _pop("--loops")
nll_root, nll_audit, nll_seqs = _pop("--depth-nll-v2-root"), _pop("--depth-nll-audit-root"), int(_pop("--depth-nll-seqs", 64))
captured = {}
if depth is not None:
    depth = int(depth)
    import experiments.t64_quality.t64cs_hybrid as _h
    from experiments.t64_quality.depth_override_v1 import set_depth
    _orig_build = _h.build_model

    def _build(cfg_dict=None):
        m = _orig_build(cfg_dict)
        _orig_load = m.load_state_dict

        def _load(*a, **k):
            r = _orig_load(*a, **k)
            captured["info"] = set_depth(m, depth)
            captured["model"] = m
            return r
        m.load_state_dict = _load
        return m
    _h.build_model = _build
ck = torch.load(argv[argv.index("--checkpoint") + 1], map_location="cpu", weights_only=True)
apply_qat_bits(int(ck.get("qat_bits", 4)))
del ck
sys.argv = [str(REPO / "experiments/t64_quality/eval_english_facts_checkpoint_v2.py"), *argv]
runpy.run_path(sys.argv[0], run_name="__main__")

if depth is not None:
    import json
    outdir = Path(argv[argv.index("--outdir") + 1])
    rp = outdir / "receipt.json"
    rec = json.loads(rp.read_text(encoding="utf-8"))
    rec["loops_override"] = captured["info"]
    nll = None
    if nll_root:
        from experiments.t64_quality.train_t64cs import load_locked_eval_exclusions, validate
        from experiments.t64_quality.v2_training_adapter import V2TrainerSamplerAdapter
        ex, _ = load_locked_eval_exclusions(Path(nll_audit), "refined")
        smp = V2TrainerSamplerAdapter(Path(nll_root), 256, {"general": 0.92, "reasoning": 0.08}, 0, 8192, 1996, exclusions=ex)
        dev = next(captured["model"].parameters()).device
        nll = validate(captured["model"], smp, dev, nll_seqs, 16)
        rec["loops_override"]["val_nll"] = nll
    (outdir / "depth_override.json").write_text(json.dumps(rec["loops_override"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # receipt.json left byte-identical to the base evaluator (its sha is recorded by the queue)
