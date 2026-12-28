"""PC-only test of the two FP16 history rows priced for Haidass Canon.

Use the publisher's full-prefix forward. Only inputs to the two historical
shifts undergo a half round trip. The current raw projection, tap weights,
masks and computation stay in their original precision.
"""
import sys
from types import FunctionType, MethodType

import torch
import torch.nn.functional as F


class PriorRows:
    """Attention-local facade. Nothing changes in the global PyTorch module."""
    def __init__(self, width):
        self.width = width
        self.calls = [0, 0]

    def __getattr__(self, name):
        return getattr(F, name)

    def pad(self, history, padding):
        if (padding not in ((0, 0, 1, 0), (0, 0, 2, 0))
                or history.ndim != 3 or history.shape[-1] != self.width
                or history.dtype != torch.float32):
            raise ValueError("Unexpected pre-Canon history")
        self.calls[padding[2]-1] += 1
        # A full prefill contains the new position too. The original slice
        # drops it and applies the unmodified document mask at each tap.
        return F.pad(history.half().float(), padding)


def attach(attention):
    original = attention.forward.__func__
    if original.__globals__["F"] is not F:
        raise ValueError("Expected unmodified attention padding")
    proxy = PriorRows(attention.canon.shape[0])
    local = FunctionType(original.__code__, {**original.__globals__, "F":proxy},
                         original.__name__, original.__defaults__, original.__closure__)
    local.__kwdefaults__ = original.__kwdefaults__
    attention.forward = MethodType(local, attention)
    return proxy


def bypass_ngram(body):
    """The publisher uses insert=-1 when this module is absent."""
    if (body.ngram is None or tuple(body.ngram.table.shape) != (234376, 64)
            or tuple(body.ngram.proj.shape) != (512, 64)
            or body.config.ngram_insert_after != 2):
        raise ValueError("Unexpected lexical insertion")
    body.ngram = None


def main():
    sys.path.insert(0, "/mnt/d/t64/public-slm-20261226/ordinary-haidass-w4w8-128")
    import evalw4
    import kv128
    layers = []
    no_lexical = "--without-ngram" in sys.argv
    if no_lexical:
        sys.argv.remove("--without-ngram")

    def install(model, tied, calib=None):
        info = evalw4.quantize(model, tied, calib)
        if no_lexical:
            bypass_ngram(model.model)
            info.update(ngram_bypass=True, ngram_w8_elements=0,
                        w4_elements=info["w4_elements"] - 512 * 64,
                        w4_matrices=info["w4_matrices"] - 1)
        for layer in model.model.layers:
            attn = layer.self_attn
            if tuple(attn.canon.shape) != (1536, 3) or attn.canon.dtype != torch.float32:
                raise ValueError("Unexpected Canon projection or tap dtype")
            layers.append(attach(attn))
        if len(layers) != 31:
            raise ValueError("Expected all 31 attention blocks")
        info.update(other="FP32 current QKV, Canon taps and compute; FP16 history reads",
                    history_bytes=31*2*1536*2, kv="signed int8 SDPA read proxy")
        return info

    runner = evalw4.bounded.eval_module
    runner.w4_weights = install
    kv128.install()
    runner.main()
    calls = {tuple(t.calls) for t in layers}
    if len(calls) != 1 or not layers[0].calls[0] or len(set(layers[0].calls)) != 1:
        raise ValueError(f"Uneven Canon coverage: {calls}")
    print("Canon history reads per layer by offset", layers[0].calls, flush=True)


if __name__ == "__main__":
    main()

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
