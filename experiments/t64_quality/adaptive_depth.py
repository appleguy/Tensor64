"""Read-only adaptive-depth inference prototype; not a validated N64 policy.

Run shallow first and deepen only on low confidence. Confidence is a
heuristic requiring calibration on held-out instructions and factual QA.
"""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class DepthDecision:
    loops: int
    shallow_top_probability: float
    deepened: bool

def forward_adaptive(model, input_ids, *, threshold=0.60, min_loops=1, left_ctx=None):
    if model.training:
        raise ValueError('adaptive inference requires eval mode')
    if not 0.0 <= threshold <= 1.0:
        raise ValueError('threshold must be a probability')
    if not 1 <= min_loops <= model.cfg.loops:
        raise ValueError('invalid min_loops')
    prior = model.active_loops
    try:
        with torch.inference_mode():
            model.active_loops = min_loops
            shallow, _ = model(input_ids, left_ctx=left_ctx)
            confidence = torch.softmax(shallow[:, -1].float(), dim=-1).amax(dim=-1).min().item()
            deepen = confidence < threshold and min_loops < model.cfg.loops
            if deepen:
                model.active_loops = model.cfg.loops
                logits, _ = model(input_ids, left_ctx=left_ctx)
            else:
                logits = shallow
            return logits, DepthDecision(model.active_loops, confidence, deepen)
    finally:
        model.active_loops = prior
