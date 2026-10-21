"""Compare L18 review runs: params (torch.equal), optimizer state, progress records; and root-cause the resume LR."""
import json, sys, torch
sys.path.insert(0, "/Volumes/NVM/AI Coding Projects/Tensor64")
R = "/Volumes/NVM/AI Agent Runtime/tmp/t64-l18rev/runs"
DROP = {"tok_s", "time", "elapsed_s"}
def prog(d): return [{k: v for k, v in json.loads(l).items() if k not in DROP} for l in open(f"{R}/{d}/progress.jsonl")]
def eq(a, b):
    if isinstance(a, torch.Tensor): return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict): return isinstance(b, dict) and a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)): return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    return a == b
out = {}
for arch in ("dense", "moe"):
    fo, fn = (torch.load(f"{R}/q1_{arch}_{w}/final.pt", weights_only=False) for w in ("old", "new"))
    lo, ln = (torch.load(f"{R}/q1_{arch}_{w}/latest.pt", weights_only=False) for w in ("old", "new"))
    ms_o, ms_n = fo["model_state_dict"], fn["model_state_dict"]
    out[f"q1_{arch}"] = {"n_tensors": len(ms_o), "all_params_torch_equal": eq(ms_o, ms_n),
                         "optimizer_state_equal": eq(lo["optimizer"], ln["optimizer"]),
                         "sampler_rng_equal": eq(lo["sampler_state"], ln["sampler_state"]) and eq(lo["torch_rng"], ln["torch_rng"]),
                         "progress_records_equal(incl last_stats)": prog(f"q1_{arch}_old") == prog(f"q1_{arch}_new"),
                         "keys_old_vs_new": sorted(fo) == sorted(fn)}
for o in ("adamw", "normuon"):
    f, r = (torch.load(f"{R}/q2_{o}_{k}/final.pt", weights_only=False)["model_state_dict"] for k in ("full", "resumed"))
    pf, pr = prog(f"q2_{o}_full"), prog(f"q2_{o}_resumed")
    diff = [k for k in f if not torch.equal(f[k], r[k])]
    out[f"q2_{o}"] = {"final_params_equal": not diff, "n_params_differ": len(diff), "n_tensors": len(f),
                      "loss_full_steps4to6": [p.get("loss") for p in pf[3:6]], "loss_resumed_steps4to6": [p.get("loss") for p in pr[-3:]],
                      "logged_lr_full": [p.get("lr") for p in pf[3:6]], "logged_lr_resumed": [p.get("lr") for p in pr[-3:]]}
# Root cause: Optimizer.load_state_dict replaces inner param_groups dicts; bundle keeps the old list.
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.train_t64cs import build_optimizer, param_groups
cfg = T64CSConfig(vocab_size=512, max_seq_len=64, d_model=64, n_heads=4, n_kv_heads=2, head_dim=16, n_physical_layers=2, loops=2,
                  shared_ffn_hidden=128, use_engram=False, use_moe=False)
m = T64CSHybrid(cfg); opt = build_optimizer("normuon", param_groups(m, 0.1, 5.0), 1e-3, 0.1, 1.0, False)
sd = opt.state_dict()
opt2 = build_optimizer("normuon", param_groups(m, 0.1, 5.0), 1e-3, 0.1, 1.0, False)
before = opt2.param_groups[0] is opt2.matrix.param_groups[0]
for g in opt2.param_groups: g["lr"] = 7e-4  # simulates the saved lr in checkpoint
sd2 = opt2.state_dict(); opt3 = build_optimizer("normuon", param_groups(m, 0.1, 5.0), 1e-3, 0.1, 1.0, False)
opt3.load_state_dict(sd2)
for g in opt3.param_groups: g["lr"] = 1e-5 * g["lr_mult"]   # trainer line 925-926 after resume
out["root_cause"] = {"bundle_group_is_inner_group_before_load": before,
                     "bundle_group_is_inner_group_after_load": opt3.param_groups[0] is opt3.matrix.param_groups[0],
                     "schedule_lr_set_via_bundle": 1e-5,
                     "inner_matrix_lr_actually_used": opt3.matrix.param_groups[0]["lr"],
                     "inner_adamw_lrs_actually_used": [g["lr"] for g in opt3.adamw.param_groups]}
print(json.dumps(out, indent=1))
