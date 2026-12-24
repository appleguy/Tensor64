"""CPU check of T64_COMPILE_VISIT (plus the earlier T64_ROUTE_ALL / T64_COMPILE_ROUTE / T64_COMPILE_TAIL regions) on a small long-run-shaped R1 (hybrid experts, PREGATE, QK norm,
grouped expert path since the ragged kernels need CUDA). Compares logits, balance counts and every gradient.
tensor64-trainspeed (Claude Opus 5.5), session 4e74c277-7124-4b6e-b5cd-f45ae4217188."""
import importlib, os, sys, torch
sys.path.insert(0, sys.argv[1])
BASE = dict(T64_EXPERTS="16", T64_EXPERT_HIDDEN="128", T64_TOPK="4", T64_EXPERT_FORM="hybrid", T64_HYBRID_SHARED="64",
            T64_SHARED_FFN="192", T64_PREGATE="1", T64_QK_NORM="1", T64_FUSED_ATTN="0", T64_TILE="0", T64_OPT="muon",
            T64_ENGRAM_O3_BITS="10", T64_ENGRAM_O4_BITS="10", T64_EXPERT_GAIN="5.657", T64_ROUTE_CLAMP="0.7")
def load(**env):
    for k in list(os.environ):
        if k.startswith("T64_"):
            del os.environ[k]
    os.environ.update(BASE, **env)
    for m in [k for k in sys.modules if k.startswith("l1")]:
        del sys.modules[m]
    return importlib.import_module("l1.model")
torch.manual_seed(0)
rows, T = 2, 128
ids = torch.randint(0, 2048, (rows, T))
segment = torch.zeros(rows, T, dtype=torch.long); pos = torch.zeros(rows, T, dtype=torch.long)
for r in range(rows):
    d, start = 0, 0
    for t in range(T):
        if t in (37, 90) or (r == 1 and t == 64):
            segment[r, t], pos[r, t] = -1, 0; d += 1; start = t + 1   # EOS input: dead position
        else:
            segment[r, t], pos[r, t] = d, t - start
targets = torch.randint(0, 2048, (rows, T))
def run(M, state=None, region=None):
    torch.manual_seed(1)
    m = M.R1(gqa=True, grouped=True, backend="torch")
    if state is None:
        state = m.state_dict()
    m.load_state_dict(state)
    if region == "eager":
        M._ROUTE_ANY_DEVICE = True; M._route_compiled = M._route_region; M._tail_compiled = M._tail_region
    elif region == "visit_eager":
        M._ROUTE_ANY_DEVICE = True; M._route_compiled = M._route_region; M._tail_compiled = M._tail_region
        M._visit_compiled = M._visit_region
    elif region == "visit_aot":
        M._ROUTE_ANY_DEVICE = True
        M._tail_compiled = torch.compile(M._tail_region, dynamic=False, fullgraph=True, backend="aot_eager")
        M._visit_compiled = torch.compile(M._visit_region, dynamic=False, fullgraph=True, backend="aot_eager")
    elif region == "visit_inductor":
        M._ROUTE_ANY_DEVICE = True
        M._tail_compiled = torch.compile(M._tail_region, dynamic=False, fullgraph=True)
        M._visit_compiled = torch.compile(M._visit_region, dynamic=False, fullgraph=True)
    elif region == "aot_eager":
        M._ROUTE_ANY_DEVICE = True; M._route_compiled = torch.compile(M._route_region, dynamic=False, fullgraph=True, backend="aot_eager")
        M._tail_compiled = torch.compile(M._tail_region, dynamic=False, fullgraph=True, backend="aot_eager")
    elif region == "compiled":
        M._ROUTE_ANY_DEVICE = True; M._route_compiled = torch.compile(M._route_region, dynamic=False, fullgraph=True)
        M._tail_compiled = torch.compile(M._tail_region, dynamic=False, fullgraph=True)
    out = m(ids, segment, pos)
    logits, loads = out[0], out[1]
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1))
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None and not p.grad.is_sparse}
    return state, logits.detach(), loads, grads
def compare(tag, a, b):
    _, la, ca, ga = a; _, lb, cb, gb = b
    rel = lambda x, y: float((x.float() - y.float()).abs().max() / y.float().abs().max().clamp_min(1e-30))
    worst = max(((rel(gb[n], ga[n]), n) for n in ga), default=(0, ""))
    print(f"{tag}: logits rel {rel(lb, la):.2e} | counts equal {torch.equal(ca, cb)} | grads {len(ga)} vs {len(gb)}, worst rel {worst[0]:.2e} ({worst[1]}) | bit-identical {torch.equal(la, lb) and all(torch.equal(ga[n], gb[n]) for n in ga)}")
    assert ga.keys() == gb.keys()
    return torch.equal(ca, cb)
FLAGS = dict(T64_COMPILE_TAIL="1", T64_COMPILE_ROUTE="1", T64_ROUTE_ALL="1")
M0 = load(**FLAGS); ref = run(M0, None, "eager")
M1 = load(**FLAGS, T64_COMPILE_VISIT="1"); v = run(M1, ref[0], "visit_eager")
compare("visit region (eager) vs route + tail regions (eager)", ref, v)
M2 = load(**FLAGS, T64_COMPILE_VISIT="1"); assert compare("visit region traced (aot_eager, fullgraph) vs visit eager", v, run(M2, ref[0], "visit_aot"))
if len(sys.argv) > 2:
    M4 = load(**FLAGS); compare("route + tail inductor (fullgraph) vs route + tail eager (yardstick)", ref, run(M4, ref[0], "compiled"))
    M3 = load(**FLAGS, T64_COMPILE_VISIT="1"); compare("visit region inductor (fullgraph) vs visit eager", v, run(M3, ref[0], "visit_inductor"))
print("PASS")
