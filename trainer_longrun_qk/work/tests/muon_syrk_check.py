"""Check fast Muon against its FP32 SYRK arm and round-trip optimizer state.

From trainer_longrun_qk/work: PYTHONPATH=trainer_core python tests/muon_syrk_check.py --device cuda
"""

import argparse
import io
import os
from unittest.mock import patch

import torch


def check_orthogonalization(train, device, generator):
    shapes = [(2, 3, 256, 512), (2, 3, 512, 256), (1, 3, 128, 512), (1, 3, 512, 128), (3, 96, 512)]
    for shape in shapes:
        matrix = torch.randn(shape, device=device, generator=generator)
        matrices = matrix.reshape(-1, *shape[-2:])
        matrices[0].zero_()
        matrices[1].copy_(matrices[1].mean(dim=-1, keepdim=True).expand_as(matrices[1]))
        matrices[-1].mul_(1e-8)
        with patch.object(train, "MUON_FUSED_FP32", False):
            expected = train.newton_schulz5(matrix).reshape_as(matrices)
        with patch.object(train, "MUON_FUSED_FP32", True):
            actual = train.newton_schulz5(matrix).reshape_as(matrices)
        error = (actual - expected).abs()
        print(f"{shape}: NS max absolute difference, rank-one {error[1].max().item():.3g}, "
              f"random {error[2:].max().item():.3g}", flush=True)
        assert torch.count_nonzero(actual[0]) == 0
        if device == "cuda" and len(shape) == 4:
            # The quintic amplifies rounding near zero singular values in the rank-one case.
            torch.testing.assert_close(actual[1], expected[1], rtol=3e-4, atol=2e-5)
            torch.testing.assert_close(actual[2:], expected[2:], rtol=3e-4, atol=4e-6)
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def check_optimizer_resume(train, device, generator):
    shapes = [(3, 256, 512), (3, 256, 512), (3, 512, 256), (3, 128, 512), (32, 512)]
    params = [torch.nn.Parameter(torch.randn(s, device=device, generator=generator).mul_(0.02)) for s in shapes]

    def make_optimizer(ps):
        return train.Muon([
            {"params": ps[:-1]},
            {"params": ps[-1:], "weight_decay": 0.0, "nesterov": False},
        ], lr=0.002)

    def update(opt, ps, grads, enabled):
        for param, grad in zip(ps, grads):
            param.grad = grad
        with patch.object(train, "MUON_FUSED_FP32", enabled):
            opt.step()

    ref = make_optimizer(params)

    def make_grads():
        return [torch.randn(s, device=device, generator=generator).mul_(0.001) for s in shapes]

    update(ref, params, make_grads(), enabled=False)
    checkpoint = io.BytesIO()
    torch.save({"params": params, "optimizer": ref.state_dict()}, checkpoint)
    checkpoint.seek(0)
    loaded = torch.load(checkpoint, map_location=device, weights_only=True)
    resumed = [torch.nn.Parameter(p) for p in loaded["params"]]
    candidate = make_optimizer(resumed)
    candidate.load_state_dict(loaded["optimizer"])

    for step in range(3):
        grads = make_grads()
        if step == 1:
            grads[1] = None
        update(ref, params, grads, enabled=False)
        update(candidate, resumed, grads, enabled=True)
        reference_state, candidate_state = ref.state_dict(), candidate.state_dict()
        torch.testing.assert_close(candidate_state, reference_state, rtol=0, atol=0)
        torch.testing.assert_close(resumed, params, rtol=1e-5, atol=2e-8)
    print(f"Resume: max parameter difference {max((a - b).abs().max().item() for a, b in zip(resumed, params)):.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    os.environ.update(T64_MUON_FAST="1", T64_MUON_NS_BF16="0")
    from l1 import train

    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    device = args.device
    generator = torch.Generator(device=device).manual_seed(404)
    if device == "cuda":
        from l1 import muon_syrk

        capability = torch.cuda.get_device_capability()
        assert capability in ((8, 6), (8, 9)), capability
        with patch.object(muon_syrk, "symmetric_product", wraps=muon_syrk.symmetric_product) as spy:
            check_orthogonalization(train, device, generator)
            assert spy.call_count == 4 * 5 * 2, spy.call_count
        print(f"torch {torch.__version__}, Triton {muon_syrk.triton.__version__}, sm{capability[0]}{capability[1]}")
    else:
        check_orthogonalization(train, device, generator)
        print(f"torch {torch.__version__}, CPU fallback")
    check_optimizer_resume(train, device, generator)
    print("PASS")


if __name__ == "__main__":
    main()
