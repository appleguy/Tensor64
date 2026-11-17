#!/usr/bin/env python3
"""MEASURED-PC: KV-cache format token agreement at ctx 64 for Monad and Falcon-H1-Tiny-90M.

Token-serial prefill + greedy decode (matches the N64 runtime). KV stored as FP32/FP16/Q15/INT8:
  K is quantized after RoPE (and after Falcon's key multiplier), V straight from v_proj, at cache-store time.
  FP16: cast round-trip. Q15: signed int16, x*2^15 round, clamp [-32768,32767] (no scale; range [-1,1)).
  INT8: symmetric per (position, kv head) vector, scale=peak/127, codes clamp +-127 (shared_qat.kv_quantize).
Baseline = FP32 KV, full context (nothing evicted). Quantized runs keep only the last --ctx positions.
Metrics per format: free-run greedy agreement vs baseline; teacher-forced (baseline tokens) top-1 agreement and
max |logit delta| over the generated steps.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _patch_depthwise_conv1d():
    # Falcon-H1 reference Mamba path calls F.conv1d depthwise; CPU torch (no mkldnn)
    # falls to _slow_conv2d (~4 s/step). Exact shift-multiply-add equivalent, ~70x faster.
    import torch.nn.functional as F
    orig = F.conv1d

    def dw(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if (groups > 1 and groups == x.shape[1] and weight.shape[1] == 1
                and stride == 1 and dilation == 1 and isinstance(padding, int)):
            k = weight.shape[-1]
            if padding:
                x = F.pad(x, (padding, padding))
            n = x.shape[-1] - k + 1
            out = sum(x[..., j:j + n] * weight[:, 0, j:j + 1] for j in range(k))
            return out + bias[:, None] if bias is not None else out
        return orig(x, weight, bias, stride, padding, dilation, groups)
    F.conv1d = dw


_patch_depthwise_conv1d()

MODELS = {
    "monad": ("PleIAs/Monad", "/Volumes/NVM/Tensor64-Private/working/monad57m"),
    "falcon": ("tiiuae/Falcon-H1-Tiny-90M-Instruct",
               "/Volumes/NVM/Tensor64-Private/working/t64q1/checkpoints/real_open_slms_20261015/falcon-h1-90m"),
}
SYSTEM_WORDS = ("You are a helpful, honest and concise assistant. Answer briefly and plainly, never invent facts, "
                "and say when you do not know. Keep every reply short and clear for a small handheld device. ").split()
PROMPTS = [
    "Who are you?", "What is the capital of France?", "Name three primary colors.", "What is 7 plus 5?",
    "Say hello in Spanish.", "What do cats eat?", "Why is the sky blue?", "Give me a short greeting.",
    "What is the opposite of hot?", "Name a fruit that is yellow.", "How many days are in a week?",
    "What is water made of?", "Who wrote Romeo and Juliet?", "What sound does a dog make?",
    "Tell me a one line joke.", "What is the largest planet?", "Spell the word cat.",
    "What season comes after winter?", "Is the moon a star?", "How many legs does a spider have?",
    "What is the color of grass?", "Count from one to five.", "What language is spoken in Japan?",
    "Name an animal that can fly.",
]
STATS = {"clip": 0, "n": 0, "peak": 0.0}


def quant(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """x [..., head_dim] fp32 -> dequantized fp32 as stored in `fmt`."""
    if fmt == "FP32":
        return x
    if fmt == "FP16":
        return x.to(torch.float16).to(torch.float32)
    if fmt == "Q15":
        s = x * 32768.0
        STATS["clip"] += int(((s > 32767.0) | (s < -32768.0)).sum()); STATS["n"] += s.numel()
        STATS["peak"] = max(STATS["peak"], float(x.abs().max()))
        return torch.round(s).clamp(-32768, 32767) / 32768.0
    if fmt == "INT8":
        peak = x.abs().amax(-1, keepdim=True).clamp_min(1e-8)
        scale = peak / 127.0
        return torch.round(x / scale).clamp(-127, 127) * scale
    raise ValueError(fmt)


def install(model, state):
    """Hook K (post-RoPE) and V quantization; state['fmt'] selects the format."""
    import importlib
    mod = importlib.import_module(type(model).__module__)
    orig = mod.apply_rotary_pos_emb

    def rope(q, k, *a, **kw):
        q, k = orig(q, k, *a, **kw)
        return q, quant(k, state["fmt"])
    mod.apply_rotary_pos_emb = rope
    hd = model.config.head_dim if getattr(model.config, "head_dim", None) else None
    n = 0
    for name, m in model.named_modules():
        if name.endswith("v_proj"):
            kvh = m.out_features // hd
            def vh(_m, _i, out, kvh=kvh):
                return quant(out.view(*out.shape[:-1], kvh, hd), state["fmt"]).reshape(out.shape)
            m.register_forward_hook(vh); n += 1
    return n


def trim(cache, ctx):
    """Drop attention K/V older than the last ctx positions (Mamba state untouched)."""
    pairs = []
    if hasattr(cache, "layers"):
        for l in cache.layers:
            if getattr(l, "keys", None) is not None and l.keys.ndim == 4:
                pairs.append(l)
        for l in pairs:
            if l.keys.shape[-2] > ctx:
                l.keys = l.keys[..., -ctx:, :]; l.values = l.values[..., -ctx:, :]
    else:
        for i, k in enumerate(cache.key_cache):
            if torch.is_tensor(k) and k.ndim == 4 and k.shape[-2] > ctx:
                cache.key_cache[i] = k[..., -ctx:, :]; cache.value_cache[i] = cache.value_cache[i][..., -ctx:, :]


def run(model, ids, gen, fmt, state, ctx, forced=None):
    """Token-serial prefill then gen decode steps. Returns (tokens, logits[gen,V])."""
    state["fmt"] = fmt
    cache, toks, logs = None, [], []
    seq = list(ids)
    pos = 0
    with torch.inference_mode():
        for step in range(len(seq) + gen - 1):
            cur = torch.tensor([[seq[step]]])
            kw = dict(input_ids=cur, past_key_values=cache, use_cache=True)
            if cache is None:
                kw["cache_position"] = None
            out = model(**kw)
            cache = out.past_key_values
            if ctx:
                trim(cache, ctx)
            if step >= len(ids) - 1:
                lg = out.logits[0, -1].float()
                logs.append(lg)
                t = forced[len(toks)] if forced is not None else int(lg.argmax())
                toks.append(t); seq.append(t)
    return toks, torch.stack(logs)


def build_ids(tok, sysmsg, user):
    kw = dict(add_generation_prompt=True, tokenize=True, return_dict=False)
    for extra in ({"enable_thinking": False}, {}):
        try:
            r = tok.apply_chat_template([{"role": "system", "content": sysmsg}, {"role": "user", "content": user}], **kw, **extra)
            return list(r["input_ids"]) if isinstance(r, dict) else list(r)
        except Exception as e:  # noqa
            err = e
    raise err


def sys_prefix_len(tok, words):
    a = build_ids(tok, " ".join(words), "x"); b = build_ids(tok, " ".join(words), "y")
    common = 0
    while a[common] == b[common]:
        common += 1
    return a, common


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--ctx", type=int, default=64)
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--sys-tokens", type=int, default=32)
    ap.add_argument("--n-prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    repo, default_ck = MODELS[a.model]
    ck = a.checkpoint or Path(default_ck)
    tok = AutoTokenizer.from_pretrained(ck, local_files_only=True)
    if a.model == "monad":
        tok.chat_template = json.loads((ck / "chat_template.json").read_text())["chat_template"]
    model = AutoModelForCausalLM.from_pretrained(ck, torch_dtype=torch.float32, attn_implementation="eager", local_files_only=True).eval()
    state = {"fmt": "FP32"}
    nh = install(model, state)
    # tune system text so the shared template prefix (template header + system prompt + user header) is sys_tokens long
    words, ids, common = SYSTEM_WORDS, None, 0
    best = None
    for n in range(4, len(SYSTEM_WORDS) + 1):
        ids, common = sys_prefix_len(tok, SYSTEM_WORDS[:n])
        if best is None or abs(common - a.sys_tokens) < abs(best[1] - a.sys_tokens):
            best = (n, common)
    n, common = best
    words = SYSTEM_WORDS[:n]
    print(f"v_proj hooks={nh} system words={n} shared prefix tokens={common}", flush=True)
    sysmsg = " ".join(words)
    formats = ["FP32", "FP16", "Q15", "INT8"]
    rows, t0 = [], time.time()
    for pi, user in enumerate(PROMPTS[: a.n_prompts]):
        ids = build_ids(tok, sysmsg, user)
        ref, ref_l = run(model, ids, a.gen, "FP32", state, 0)
        row = {"prompt": user, "prompt_tokens": len(ids), "ref_tokens": ref, "fmt": {}}
        for f in formats:
            free, _ = run(model, ids, a.gen, f, state, a.ctx)
            tf, tf_l = run(model, ids, a.gen, f, state, a.ctx, forced=ref)
            agree = sum(x == y for x, y in zip(free, ref))
            first = next((i for i, (x, y) in enumerate(zip(free, ref)) if x != y), None)
            tf_top1 = sum(int(tf_l[i].argmax()) == ref[i] for i in range(a.gen))
            row["fmt"][f] = {"free_agree": agree, "first_div": first, "tf_top1": tf_top1,
                             "max_logit_delta": float((tf_l - ref_l).abs().max()),
                             "mean_logit_delta": float((tf_l - ref_l).abs().mean())}
        rows.append(row)
        print(pi, user[:30], len(ids), {f: row["fmt"][f]["free_agree"] for f in formats}, f"{time.time()-t0:.0f}s", flush=True)
    summ = {}
    for f in formats:
        tot = a.gen * len(rows)
        summ[f] = {
            "free_run_token_agreement_pct": round(100 * sum(r["fmt"][f]["free_agree"] for r in rows) / tot, 2),
            "teacher_forced_top1_agreement_pct": round(100 * sum(r["fmt"][f]["tf_top1"] for r in rows) / tot, 2),
            "prompts_fully_identical": sum(r["fmt"][f]["free_agree"] == a.gen for r in rows),
            "max_logit_delta": max(r["fmt"][f]["max_logit_delta"] for r in rows),
            "mean_logit_delta": sum(r["fmt"][f]["mean_logit_delta"] for r in rows) / len(rows),
        }
    res = {"label": "MEASURED-PC (not console)", "model": repo, "ctx": a.ctx, "gen_tokens": a.gen,
           "system_prefix_tokens": common, "system_text": sysmsg, "n_prompts": len(rows), "thinking": "off",
           "baseline": "FP32 KV, full context (token-serial, no eviction)",
           "q15_note": {"clip_fraction": STATS["clip"] / max(1, STATS["n"]), "peak_abs_seen": STATS["peak"]},
           "max_prompt_tokens": max(r["prompt_tokens"] for r in rows),
           "summary": summ, "prompts": rows}
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    sys.exit(main())
