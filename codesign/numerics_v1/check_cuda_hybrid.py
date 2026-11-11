"""GPU0-queue smoke test of whole tiny hybrid integration, not ROM parity."""
import json
import torch
from codesign.numerics_v1.cuda_qat_integration import experimental_cuda_qat
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid, StreamedExpertPool


def main():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.manual_seed(13)
    cfg = T64CSConfig(vocab_size=32, d_model=32, n_heads=4, n_kv_heads=2, head_dim=8,
                      n_physical_layers=1, loops=1, shared_ffn_hidden=32, use_moe=True,
                      num_experts=2, expert_ffn_hidden=32, top_k=1, use_engram=False)
    model = T64CSHybrid(cfg).cuda().eval(); model.enable_qat()
    for m in model.modules():
        if isinstance(m, StreamedExpertPool): m.dispatch_mode = 'static'
    tokens = torch.tensor([[3, 5, 8]], device='cuda')
    with experimental_cuda_qat(model, method='batched_fp64'):
        eager = model(tokens)[0]
        compiled = torch.compile(model, fullgraph=True)
        result = compiled(tokens)[0]
        torch.testing.assert_close(result, eager, atol=1e-5, rtol=1e-5)
        result.sum().backward()
        if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
            raise RuntimeError('nonfinite gradients')
        print(json.dumps(dict(event='pass', device=torch.cuda.get_device_name(0),
                              shape=list(result.shape), max_abs=float((result-eager).abs().max()))), flush=True)


if __name__ == '__main__': main()
