#!/usr/bin/env python3
"""C2K-117M pretrain on the canonical T64CSHybrid graph (CDB3-exportable).

5 groups x 2 physical layers x 2 loops, d512 GQA 8/2, shared FFN 704,
top-1 of 10 experts F640, prev_token_early routing, Engram v2 (8 tables,
12.58M rows) with tables host-resident and sparse row Adam, tied 2K head.

The model class is the same one scripts/export_cdb3_x5v6_v1.py validates, so a
legacy checkpoint exports without a translation layer.
Run with python -m scripts.train_c2k_canonical from the repo root.
"""
import argparse, contextlib, copy, json, math, os, subprocess, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.engram_v2 import engram_v2_indices, engram_v2_layout, fake_quant_rows
from scripts.c2k_engram_observe import EngramObservation

VOCAB = 2048
CTX = 512
EOS = 0

ARCH = dict(
    d_model=512, n_heads=8, n_kv_heads=2, head_dim=64, max_seq_len=CTX,
    rope_base=10000.0, rms_norm_eps=1e-6,
    n_groups=5, n_physical_layers=2, loops=2,
    shared_ffn_hidden=704, num_experts=10, expert_ffn_hidden=640, top_k=1,
    capacity_factor=1.25, route_mode="per_layer",
    moe_route_source="prev_token_early", moe_prev_passes=3, moe_telemetry=False,
    moe_top1_raw_gate=True, moe_top1_st_gate=False,
    use_moe=True, use_engram=False,
    engram_v2=dict(orders=[2, 3], heads=4, d_head=64, rows=[1179649, 1966123],
                   table_bits=8, seed=0),
    engram_after_step=0, kv_share_loops=False,
    head_rank=None, head_tied_input=False, loop_inject=False,
)


class RMS(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)


class EngramHost(nn.Module):
    """Engram v2 with the tables in host RAM; gathers rows per micro-batch.

    Parameter names match EngramV2 so the CDB3 exporter reads them unchanged.
    """
    def __init__(self, d_model, vocab, spec, eps=1e-6):
        super().__init__()
        orders, self.head_counts, rows = engram_v2_layout(spec, vocab)
        self.orders, self.heads = list(orders), spec.get("heads", 4)
        self.d_head = d_head = int(spec.get("d_head", 64))
        self.rows = list(rows)
        self.exact_bigram = spec.get("exact_bigram", False)
        self.sentinel = vocab
        self.table_bits = int(spec.get("table_bits", 8))
        if self.table_bits not in (4, 8, 16) or d_head < 1:
            raise ValueError("invalid Engram row precision or width")
        self.stored_scale = bool(spec.get("stored_scale", False))
        self.seed = int(spec.get("seed", 0))
        self.d_mem = sum(self.head_counts) * d_head
        self.tables = nn.ParameterList([
            nn.Parameter(torch.empty(self.rows[o], d_head))
            for o, count in enumerate(self.head_counts) for _ in range(count)])
        for t in self.tables:
            nn.init.normal_(t, std=0.02)
        self.k_proj = nn.Linear(self.d_mem, d_model, bias=False)
        self.v_proj = nn.Linear(self.d_mem, d_model, bias=False)
        self.h_norm = RMS(d_model, eps)
        self.k_norm = RMS(d_model, eps)
        nn.init.normal_(self.k_proj.weight, std=0.02)
        nn.init.zeros_(self.v_proj.weight)
        self.scale = 1.0 / math.sqrt(d_model)
        self.doc_bos = None
        self.table_adam = None
        self.observation = None

    def forward(self, x, input_ids, left_ctx=None, qat=False):
        observe = self.observation if self.training and torch.is_grad_enabled() else None
        indexed = engram_v2_indices(input_ids, self.orders, self.heads, self.rows, self.sentinel,
                                    left_ctx, self.seed, doc_bos=self.doc_bos,
                                    exact_bigram=self.exact_bigram, with_keys=observe is not None)
        idx, keys = indexed if observe is not None else (indexed, None)
        rows = []
        row_id = 0
        for o, indices in enumerate(idx):
            for ix in indices:
                cpu_ix = ix.reshape(-1).cpu()
                if observe is not None:
                    observe.observe_lookup(row_id, cpu_ix, keys[o])
                r = F.embedding(cpu_ix, self.tables[row_id], sparse=True)
                row_id += 1
                r = r.to(x.device, non_blocking=True)
                if qat and self.table_bits < 16:
                    r = fake_quant_rows(r, self.table_bits, stored_scale=self.stored_scale)
                rows.append(r.view(*ix.shape, self.d_head))
        mem = torch.cat(rows, dim=-1)
        k = F.linear(mem, self.k_proj.weight)
        v = F.linear(mem, self.v_proj.weight)
        gate = torch.sigmoid((self.h_norm(x) * self.k_norm(k)).sum(-1, keepdim=True) * self.scale)
        if observe is not None and observe.sample_gate:
            observe.observe_gate(self, x, mem, k, gate)
        return x + gate * v, gate.mean()


class SparseTableAdam:
    """Adam for sparse row gradients on CPU-resident tables (m and v dense)."""
    def __init__(self, tables, betas=(0.9, 0.95), eps=1e-8, *, observation=None):
        self.tables = tables
        self.m = [torch.zeros_like(t, dtype=torch.float32) for t in tables]
        self.v = [torch.zeros_like(t, dtype=torch.float32) for t in tables]
        self.b1, self.b2, self.eps = betas[0], betas[1], eps
        self.step_n = 0
        self.observation = observation

    @torch.no_grad()
    def step(self, lr):
        self.step_n += 1
        bc1 = 1.0 - self.b1 ** self.step_n
        bc2 = 1.0 - self.b2 ** self.step_n
        for i, (t, m, v) in enumerate(zip(self.tables, self.m, self.v)):
            if t.grad is None:
                continue
            g = t.grad.coalesce()
            ix = g.indices()[0]
            val = g.values().float()
            mi = m.index_select(0, ix)
            vi = v.index_select(0, ix)
            mi.mul_(self.b1).add_(val, alpha=1.0 - self.b1)
            vi.mul_(self.b2).addcmul_(val, val, value=1.0 - self.b2)
            m.index_copy_(0, ix, mi)
            v.index_copy_(0, ix, vi)
            denom = vi.sqrt().div_(math.sqrt(bc2)).add_(self.eps)
            t.data.index_add_(0, ix, mi.div(denom).mul_(-lr / bc1))
            if self.observation is not None:
                self.observation.observe_update(i, ix)
            t.grad = None


def restore_positions(saved, mix):
    """Map saved read offsets onto the current mix.

    checkpoints now save {name: offset}; legacy ones saved a list ordered like
    the mix of that time. A mix swap can add sources (the anneal adds science
    and persona), so list offsets are padded with 0 for the new ones.
    """
    if isinstance(saved, dict):
        return [int(saved.get(m["name"], 0)) for m in mix]
    return (list(saved or []) + [0] * len(mix))[:len(mix)]


class MixLoader:
    def __init__(self, mix, ctx, batch, seed=0):
        self.ctx, self.bsz = ctx, batch
        self.rng = np.random.default_rng(seed)
        self.data, self.w = [], []
        for m in mix:
            self.data.append(np.memmap(m["path"], dtype=np.uint16, mode="r"))
            self.w.append(float(m["weight"]))
        self.w = np.asarray(self.w, float)
        self.w /= self.w.sum()
        self.pos = [0] * len(self.data)

    def next_batch(self):
        i = int(self.rng.choice(len(self.data), p=self.w))
        d = self.data[i]
        if self.pos[i] + (self.bsz + 1) * self.ctx + 1 >= len(d):
            self.pos[i] = 0
        p = self.pos[i]
        x = np.stack([d[p + k * self.ctx: p + (k + 1) * self.ctx] for k in range(self.bsz)]).astype(np.int64)
        y = np.stack([d[p + k * self.ctx + 1: p + (k + 1) * self.ctx + 1] for k in range(self.bsz)]).astype(np.int64)
        self.pos[i] += self.bsz * self.ctx
        return torch.from_numpy(x), torch.from_numpy(y)


class BinLoader:
    def __init__(self, path, ctx, batch, seed=0):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.ctx, self.bsz = ctx, batch
        self.pos = 0

    def next_batch(self):
        if self.pos + (self.bsz + 1) * self.ctx + 1 >= len(self.data):
            self.pos = 0
        i = self.pos
        x = np.stack([self.data[i + k * self.ctx: i + (k + 1) * self.ctx] for k in range(self.bsz)]).astype(np.int64)
        y = np.stack([self.data[i + k * self.ctx + 1: i + (k + 1) * self.ctx + 1] for k in range(self.bsz)]).astype(np.int64)
        self.pos += self.bsz * self.ctx
        return torch.from_numpy(x), torch.from_numpy(y)


def resolve_arch(overrides=None):
    arch = copy.deepcopy(ARCH)
    overrides = copy.deepcopy(overrides or {})
    arch["engram_v2"].update(overrides.pop("engram_v2", {}))
    arch.update(overrides)
    if arch.get("loops_per_group") is not None and "loops" not in overrides:
        arch["loops"] = max(arch["loops_per_group"])
    return arch


def make_model(arch=None, *, vocab=VOCAB, proxy=False):
    cfg = T64CSConfig(vocab_size=vocab, **resolve_arch(arch))
    if not 1 <= cfg.top_k <= cfg.num_experts or cfg.expert_ffn_hidden < 1 or cfg.shared_ffn_hidden < 1:
        raise ValueError("invalid expert count, top-k, or FFN width")
    if cfg.top_k > 1 and (cfg.moe_top1_raw_gate or cfg.moe_top1_st_gate):
        raise ValueError("top-1 gate mode is not valid with top-k > 1")
    if proxy:
        # Avoid allocating and initializing a second, multi-GB device-style
        # Engram module. The legacy path retains historical RNG consumption.
        spec = cfg.engram_v2
        cfg.engram_v2 = None
        model = T64CSHybrid(cfg)
        cfg.engram_v2 = spec
    else:
        model = T64CSHybrid(cfg)
    model.engram = EngramHost(cfg.d_model, vocab, cfg.engram_v2, cfg.rms_norm_eps)
    model.engram_doc_bos = EOS
    model.collect_stats = False
    return model


def move_dense_to(model, device):
    tables = model.engram.tables
    model.engram.tables = None
    try:
        model.to(device)
    finally:
        model.engram.tables = tables


def read_proxy(name):
    grid = json.loads(Path(__file__).with_name("c2k_proxy_3070_20261210.json").read_text())
    arm = grid["arms"][name]
    return grid["training"] | arm.get("training", {}), arm.get("arch", {})


def loops_for_training(cfg, schedule, frac, dense_frac):
    return cfg.loops if schedule == "loops" or frac >= dense_frac else 1


def load_tokenizer(path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(path)


def load_panel(path):
    d = json.load(open(path))
    return d["items"] if isinstance(d, dict) else d


@torch.no_grad()
def generate_sample(model, tok, prompt, device, max_new=64, k=40, temp=0.7,
                    rep=1.3, window=64, seed=0, greedy=False):
    ids = torch.tensor([tok.encode(prompt).ids], device=device, dtype=torch.long)
    g = torch.Generator(device=device).manual_seed(seed)
    out = []
    for _ in range(max_new):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(ids)
        lg = logits[0, -1].float()
        if rep != 1.0:
            for t in set(ids[0, -window:].tolist()):
                lg[t] = lg[t] / rep if lg[t] > 0 else lg[t] * rep
        if greedy:
            nxt = int(lg.argmax())
        else:
            v, ix = torch.topk(lg, k)
            pick = torch.multinomial(torch.softmax(v / temp, -1), 1, generator=g)
            nxt = int(ix[pick])
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], 1)
        if nxt == 0:
            break
    if out and out[-1] == 0:
        out = out[:-1]
    return {"ids": out, "text": tok.decode(out, skip_special_tokens=True).strip(),
            "eos": bool(out and out[-1] == 0), "tokens": len(out)}


@torch.no_grad()
def run_panel(raw_model, tok, items, device, out_dir, tokens, gen_len=64):
    raw_model.eval()
    raw_model.active_loops = 2
    res = {}
    for it in items:
        prompt = f"User: {it['q']}\nAssistant: "
        smp = generate_sample(raw_model, tok, prompt, device, max_new=gen_len, seed=0)
        grd = generate_sample(raw_model, tok, prompt, device, max_new=gen_len, greedy=True)
        res[it["id"]] = {"q": it["q"], "topic": it.get("topic", ""),
                         "sample": smp, "greedy": grd}
    tag = f"{tokens//1_000_000}M"
    with open(os.path.join(out_dir, f"samples-{tag}.json"), "w") as f:
        json.dump({"tokens": tokens, "panel": "panel24", "answers": res}, f, indent=1)
    with open(os.path.join(out_dir, f"samples-{tag}.md"), "w") as f:
        f.write(f"# C2K samples at {tag} tokens (temp 0.7, top-k 40)\n\n")
        for i, it in enumerate(items):
            a = res[it["id"]]
            f.write(f"## {it['id']} [{a['topic']}] {a['q']}\n\n{a['sample']['text']}\n\n")
    raw_model.train()
    return res


@torch.no_grad()
def evaluate(model, loader, n_tokens=262144, batch=4, *, proxy=False):
    model.eval()
    out = {}
    device = next(model.parameters()).device
    full = model.cfg.loops
    loop_counts = (full,) if proxy or full == 1 else (1, full)
    model.measure_moe_reuse = proxy
    start = loader.pos  # 2026-12-10 fix: both loop counts must read the SAME window
    for loops in loop_counts:
        loader.pos = start
        model.active_loops = loops
        tot, cnt, done, reuse = 0.0, 0, 0, 0.0
        while done < n_tokens:
            x, y = loader.next_batch()
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, _ = model(x)
            tot += F.cross_entropy(logits.reshape(-1, VOCAB).float(), y.reshape(-1),
                                   reduction="sum").item()
            cnt += y.numel()
            done += y.numel()
            if proxy and model.cfg.use_moe:
                reuse += float(model.last_stats["router_adjacent_reuse"]) * y.numel()
        key = "val_ce_layout" if proxy and loops == full else f"val_ce_{loops}loop"
        out[key] = tot / cnt
        if proxy and model.cfg.use_moe:
            out["val_adjacent_reuse"] = reuse / cnt
    if proxy:
        loader.pos = start  # hold the validation window fixed, including across resume
    model.active_loops = full
    model.measure_moe_reuse = False
    model.train()
    return out


def validate_proxy_gpu(visible, cap_mib):
    if not visible.startswith("GPU-") or "," in visible or not 1 <= cap_mib <= 2464:
        raise ValueError("3070 proxies require the GPU1 UUID and an allocator cap <=2464 MiB")
    # Identify physical slot 1 before touching the CUDA runtime. Never probe
    # the reserved GPU in slot 0, including on a misconfigured invocation.
    try:
        device = subprocess.check_output(
            ["nvidia-smi", "-i", "1", "--query-gpu=uuid,name", "--format=csv,noheader"],
            text=True, timeout=5,
        ).strip().split(",")
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("cannot verify physical NVIDIA GPU1") from exc
    if [s.strip() for s in device] != [visible, "NVIDIA GeForce RTX 3070"]:
        raise ValueError("CUDA_VISIBLE_DEVICES must be the exact UUID of the RTX 3070 in physical slot 1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix-json", required=True)
    ap.add_argument("--val-bin", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tokens", type=int, default=12_000_000_000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=CTX)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--engram-lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--decay-frac", type=float, default=0.15)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=1_000_000_000)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-every-tokens", type=int, default=100_000_000)
    ap.add_argument("--ckpt-every-tokens", type=int, default=500_000_000)
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--panel", default="")
    ap.add_argument("--sample-at", default="1000000000,4000000000,8000000000,12000000000")
    ap.add_argument("--gen-len", type=int, default=64)
    ap.add_argument("--schedule", choices=["loops", "dense-ramp"], default="loops")
    ap.add_argument("--dense-frac", type=float, default=0.40)
    ap.add_argument("--qat-start-frac", type=float, default=0.8)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-mode", default="max-autotune-no-cudagraphs")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--proxy", choices=json.loads(Path(__file__).with_name(
        "c2k_proxy_3070_20261210.json").read_text())["arms"])
    ap.add_argument("--arch-json", type=Path, help="partial ARCH overrides for custom experiments")
    ap.add_argument("--sticky-weight", type=float, default=0.0, help="coefficient in CE + auxiliary losses")
    ap.add_argument("--observe-engram-every", type=int, default=0, help="optimizer steps per telemetry window")
    ap.add_argument("--cuda-cap-mib", type=int, default=0, help="PyTorch allocator cap on the visible device")
    ap.add_argument("--offload-saved", action="store_true", help="offload backward saves to host RAM")
    ap.add_argument("--val-batch", type=int, default=4)
    ap.add_argument("--val-tokens", type=int, default=262144)
    ap.add_argument("--final-val-tokens", type=int, default=524288)
    known, _ = ap.parse_known_args()
    defaults, overrides = read_proxy(known.proxy) if known.proxy else ({}, {})
    ap.set_defaults(**defaults)
    a = ap.parse_args()
    if a.proxy and a.arch_json:
        ap.error("--proxy and --arch-json are mutually exclusive")
    if a.sticky_weight < 0 or a.observe_engram_every < 0 or not math.isfinite(a.sticky_weight):
        ap.error("invalid sticky weight or telemetry interval")
    if a.compile and (a.observe_engram_every or a.offload_saved):
        ap.error("telemetry and saved-tensor offload require eager training")
    if a.proxy:
        try:
            validate_proxy_gpu(os.environ.get("CUDA_VISIBLE_DEVICES", ""), a.cuda_cap_mib)
        except ValueError as exc:
            ap.error(str(exc))
    if a.arch_json:
        overrides = json.loads(a.arch_json.read_text())
    arch = resolve_arch(overrides)
    variant = bool(a.proxy or a.arch_json)
    if a.ctx < 1 or a.ctx > arch["max_seq_len"] or min(a.batch, a.accum, a.val_batch) < 1:
        ap.error("invalid context or batch size")
    if min(a.val_tokens, a.final_val_tokens, a.eval_every, a.log_every) < 1 or a.tokens < a.batch * a.accum * a.ctx:
        ap.error("token budget and evaluation/logging intervals must be positive")

    if a.proxy and torch.cuda.device_count() != 1:
        ap.error("3070 proxy requires exactly one visible device")
    gpu = torch.cuda.get_device_properties(0)
    if a.proxy and gpu.name != "NVIDIA GeForce RTX 3070":
        ap.error(f"3070 proxy will not run on {gpu.name}")
    if a.cuda_cap_mib:
        torch.cuda.set_per_process_memory_fraction(a.cuda_cap_mib * 2**20 / gpu.total_memory, 0)

    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch._dynamo.config.recompile_limit = 32
    torch._dynamo.config.cache_size_limit = 64
    os.makedirs(a.out_dir, exist_ok=True)
    tok = load_tokenizer(a.tokenizer) if a.tokenizer else None
    panel = load_panel(a.panel) if a.panel else []
    sample_at = [int(x) for x in a.sample_at.split(",") if x.strip()] if panel else []
    sample_i = 0
    steps = a.tokens // (a.batch * a.accum * a.ctx)
    mix = json.load(open(a.mix_json))
    loader = MixLoader(mix, a.ctx, a.batch)
    vloader = BinLoader(a.val_bin, a.ctx, a.val_batch, seed=1)
    model = make_model(arch, proxy=variant)
    raw_model = model
    device = torch.device("cuda")
    move_dense_to(model, device)
    model.moe_sticky_aux_weight = a.sticky_weight / 0.01
    model.engram.table_adam = SparseTableAdam(list(model.engram.tables))
    if a.compile:
        model = torch.compile(model, mode=a.compile_mode)
    table_ids = {id(t) for t in model.engram.tables}
    dense_params = [p for p in model.parameters() if id(p) not in table_ids]
    opt = torch.optim.AdamW(dense_params, lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd,
                            foreach=False if a.cuda_cap_mib else None)
    nparam = sum(p.numel() for p in model.parameters())
    start = 0
    latest = os.path.join(a.out_dir, "latest.pt")
    engp = os.path.join(a.out_dir, "engram.pt")
    if a.resume and os.path.exists(latest):
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        if variant and ck.get("arch") != arch:
            raise ValueError("resume architecture does not match checkpoint")
        missing, unexpected = raw_model.load_state_dict(ck["model"], strict=False)
        if variant and (unexpected or set(missing) != {f"engram.tables.{i}" for i in range(len(raw_model.engram.tables))}):
            raise ValueError("incomplete or unexpected dense checkpoint state")
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
        loader.pos = restore_positions(ck.get("data_pos"), mix)
        if os.path.exists(engp):
            eng = torch.load(engp, map_location="cpu", weights_only=False, mmap=variant)
            tables = eng["tables"]
            if variant and (eng.get("step") != start or len(tables) != len(raw_model.engram.tables)):
                raise ValueError("Engram checkpoint is not paired with latest.pt")
            for t, s in zip(raw_model.engram.tables, tables, strict=True):
                t.data.copy_(s)
            if variant:
                adam = raw_model.engram.table_adam
                adam.m, adam.v, adam.step_n = eng["m"], eng["v"], start
                loader.rng.bit_generator.state = ck["data_rng"]
            del eng, tables
        elif variant:
            raise ValueError("missing Engram checkpoint for resume")
        del ck
        print(f"resumed step {start} tokens {start * a.batch * a.accum * a.ctx}", flush=True)
    observation = None
    if a.observe_engram_every:
        observation = EngramObservation(raw_model.engram.tables)
        raw_model.engram.observation = observation
        raw_model.engram.table_adam.observation = observation
    meta = dict(params=nparam, dense_params=sum(p.numel() for p in dense_params),
                engram_rows=sum(t.shape[0] for t in raw_model.engram.tables), tokens=a.tokens,
                steps=steps, batch=a.batch, accum=a.accum, ctx=a.ctx, lr=a.lr,
                engram_lr=a.engram_lr, warmup=a.warmup, decay_frac=a.decay_frac,
                min_lr_frac=a.min_lr_frac,
                schedule=a.schedule, dense_frac=a.dense_frac, compile=a.compile,
                compile_mode=a.compile_mode if a.compile else None,
                torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                arch={k: v for k, v in arch.items() if k != "engram_v2"},
                engram_v2=arch["engram_v2"], vocab_size=VOCAB,
                mix=[{k: m[k] for k in ("name", "path", "weight")} for m in mix])
    if variant:
        meta.update(proxy=a.proxy, cuda_cap_mib=a.cuda_cap_mib, sticky_weight=a.sticky_weight,
                    observe_engram_every=a.observe_engram_every, offload_saved=a.offload_saved,
                    val_batch=a.val_batch, val_tokens=a.val_tokens, final_val_tokens=a.final_val_tokens)
    with open(os.path.join(a.out_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta), flush=True)

    tok_step = a.batch * a.accum * a.ctx
    save_every = max(1, a.save_every_tokens // tok_step)
    ckpt_every = max(1, a.ckpt_every_tokens // tok_step)
    model.train()
    t0 = time.time()
    # Align in-loop evals to the absolute token grid, so a resume does not shift
    # every later eval by the resume offset (the 1B eval once fired at 1.2B).
    last_eval = (start * tok_step // a.eval_every) * a.eval_every
    run_loss = run_n = 0.0
    prog = open(os.path.join(a.out_dir, "progress.jsonl"), "a")

    rate = {"t": t0, "tok": start * tok_step}

    def write_status(step, tok_n, loss, lr, gn, loops, qat, t_start):
        now = time.time()
        dt = now - rate["t"]
        dtok = tok_n - rate["tok"]
        tps = dtok / dt if dt > 0 and dtok > 0 else tok_n / max(1e-9, now - t_start)
        rate.update(t=now, tok=tok_n)
        el = max(1e-9, now - t_start)
        rec = dict(step=step, tokens=tok_n, loss=loss, lr=lr, grad_norm=float(gn),
                   tok_s=round(tps, 1), loops=loops, qat=qat,
                   wall_s=round(el, 1), updated=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        tmp = os.path.join(a.out_dir, "progress.json.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(a.out_dir, "progress.json"))
        eta_h = (a.tokens - tok_n) / max(1.0, tps) / 3600.0
        with open(os.path.join(a.out_dir, "CURSOR.md"), "w") as f:
            f.write("# C2K-117M run cursor\n\n")
            f.write(f"- updated: {rec['updated']}\n")
            f.write(f"- step: {step}\n")
            f.write(f"- tokens: {tok_n} ({tok_n/1e9:.3f}B of {a.tokens/1e9:.0f}B)\n")
            f.write(f"- loss: {loss:.4f}\n")
            f.write(f"- lr: {lr:.3e}\n")
            f.write(f"- tok/s: {tps:.0f}\n")
            f.write(f"- ETA remaining: {eta_h:.1f} h\n")
        return tps

    def save(step, archive=False):
        sd = {k: v for k, v in raw_model.state_dict().items()
              if not k.startswith("engram.tables.")}
        tmp = latest + ".tmp"
        payload = dict(model=sd, opt=opt.state_dict(), step=step,
                       data_pos={m["name"]: p for m, p in zip(mix, loader.pos)})
        if variant:
            payload.update(arch=arch, data_rng=loader.rng.bit_generator.state)
        torch.save(payload, tmp)
        if not variant:
            os.replace(tmp, latest)
        tmp2 = engp + ".tmp"
        if variant:
            adam = raw_model.engram.table_adam
            torch.save(dict(tables=[t.detach() for t in raw_model.engram.tables], m=adam.m, v=adam.v,
                            step=step), tmp2)
        else:
            torch.save(dict(tables=[t.data.half() for t in raw_model.engram.tables]), tmp2)
        os.replace(tmp2, engp)
        if variant:
            os.replace(tmp, latest)
        if archive:
            tag = f"{step * tok_step // 1_000_000}M"
            snapshot = dict(model=sd, step=step, tokens=step * tok_step, data_pos=payload["data_pos"])
            if variant:
                snapshot["arch"] = arch
            torch.save(snapshot, os.path.join(a.out_dir, f"ckpt-{tag}.pt"))
            pairs = dict(tables=[t.data.half() for t in raw_model.engram.tables])
            if variant:
                pairs["step"] = step
            torch.save(pairs, os.path.join(a.out_dir, f"engram-{tag}.pt"))
            print(f"archived {tag}", flush=True)

    def maybe_panel(tok_n):
        nonlocal sample_i
        if sample_i < len(sample_at) and tok_n >= sample_at[sample_i]:
            print(f"panel at {tok_n/1e6:.0f}M", flush=True)
            run_panel(raw_model, tok, panel, device, a.out_dir, sample_at[sample_i], a.gen_len)
            sample_i += 1

    for step in range(start, steps):
        frac = step / max(1, steps)
        if step < a.warmup:
            lr = a.lr * (step + 1) / a.warmup
        else:
            p = (step - a.warmup) / max(1, steps - a.warmup)
            if p < 1 - a.decay_frac:
                lr = a.lr
            else:
                q = (p - (1 - a.decay_frac)) / a.decay_frac
                lr = a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * q)))
        loops = loops_for_training(raw_model.cfg, a.schedule, frac, a.dense_frac)
        model.active_loops = loops
        qat = frac >= a.qat_start_frac
        if qat:
            model.enable_qat(True)
            model.set_qat_scale("q15")
        opt.zero_grad(set_to_none=True)
        report_obs = observation is not None and ((step + 1) % a.observe_engram_every == 0 or step + 1 == steps)
        for micro in range(a.accum):
            x, y = loader.next_batch()
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            if observation is not None:
                observation.sample_gate = report_obs and micro == a.accum - 1
            saved = torch.autograd.graph.save_on_cpu() if a.offload_saved else contextlib.nullcontext()
            with saved, torch.autocast("cuda", dtype=torch.bfloat16):
                logits, aux = model(x)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB).float(), y.reshape(-1))
                loss = loss + 0.01 * aux
            (loss / a.accum).backward()
            run_loss += loss.item()
            run_n += 1
        gn = torch.nn.utils.clip_grad_norm_(dense_params, a.clip)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        raw_model.engram.table_adam.step(a.engram_lr * lr / a.lr)
        tok_n = (step + 1) * tok_step
        if report_obs:
            rec = observation.report(raw_model.engram)
            rec.update(step=step + 1, tokens=tok_n, segment_start_step=start)
            observation.save_update_counts(os.path.join(a.out_dir, "engram-row-updates.npz"), step + 1, start)
            with open(os.path.join(a.out_dir, "engram-observations.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
        window_loss = run_loss / run_n
        if (step + 1) % a.log_every == 0:
            mloss = window_loss
            last_tps = write_status(step + 1, tok_n, mloss, lr, gn, loops, qat, t0)
            rec = dict(step=step + 1, tokens=tok_n, loss=mloss, lr=lr, loops=loops,
                       qat=qat, grad_norm=float(gn), tok_s=round(last_tps, 1))
            if variant:
                rec.update(loops_per_group=[min(loops, k) for k in raw_model.cfg.group_loop_counts],
                           cuda_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                           cuda_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
            if a.sticky_weight:
                rec.update(sticky_loss=float(raw_model.last_stats["router_sticky_loss"]),
                           adjacent_reuse=float(raw_model.last_stats["router_adjacent_reuse"]))
            prog.write(json.dumps(rec) + "\n")
            prog.flush()
            run_loss = run_n = 0.0
        if tok_n - last_eval >= a.eval_every or step + 1 == steps:
            ev = evaluate(model, vloader, n_tokens=a.val_tokens, proxy=variant)
            ev.update(step=step + 1, tokens=tok_n,
                      train_loss=window_loss if variant else run_loss / max(1, run_n),
                      tok_s=round(tok_n / (time.time() - t0), 1))
            with open(os.path.join(a.out_dir, f"eval-step{step+1}.json"), "w") as f:
                json.dump(ev, f, indent=1)
            print(json.dumps(ev), flush=True)
            last_eval = tok_n
        maybe_panel(tok_n)
        if variant and step + 1 == steps:
            continue  # The final archive below also writes resume state.
        if (step + 1) % ckpt_every == 0:
            save(step + 1, archive=True)
        elif (step + 1) % save_every == 0 or step + 1 == steps:
            save(step + 1)
    save(steps, archive=True)
    for i in range(sample_i, len(sample_at)):
        run_panel(raw_model, tok, panel, device, a.out_dir, sample_at[i], a.gen_len)
    ev = evaluate(model, vloader, n_tokens=a.final_val_tokens, proxy=variant)
    ev.update(step=steps, tokens=tok_step * steps, final=True,
              wall_s=round(time.time() - t0, 1),
              tok_s=round(tok_step * steps / (time.time() - t0), 1))
    with open(os.path.join(a.out_dir, "metrics.json"), "w") as f:
        json.dump(ev, f, indent=1)
    print("FINAL", json.dumps(ev), flush=True)


if __name__ == "__main__":
    main()
