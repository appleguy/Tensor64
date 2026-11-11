"""Experimental G3 training hooks using checked batched-FP64 projections.

The full CUDA model and continuation throughput have not been validated.
"""
from contextlib import contextmanager

from codesign.numerics_v1.cuda_qat import linear_batched_fp64_ste
from codesign.numerics_v1.g3_rope import exported_rope_context
from codesign.numerics_v1.shared_qat_integration import shared_c_qat


@contextmanager
def g3_cuda_qat(model, export):
    """Install G3 arithmetic and exported rotary tables for CUDA float32."""
    with exported_rope_context(model, export), shared_c_qat(
            model, g3_attention=True, g3_ops=True, g3_head=True,
            g3_engram_epilogue=model.engram is not None, g3_router=True,
            _linear=linear_batched_fp64_ste, _device='cuda'):
        yield model
