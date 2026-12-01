#!/usr/bin/env python3
"""Summarise one ares Pebble run: per-token EMU timing, PI bytes, prefill estimate, CPU buckets.

Usage: analyze_pebble_emu.py RUNDIR ELF ASSETS_JSON [--host HOSTLOG] [--nm NM]
EMULATOR evidence only (ares CPU model, not the console).
"""
import argparse, json, re, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
try:
    from analyze_cpu_profile import parse_cpu_profile, load_elf_symbols, SymbolResolver  # noqa
except ImportError:  # repo layout: the helper lives in codesign/tick_e2e
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "codesign" / "tick_e2e"))
    from analyze_cpu_profile import parse_cpu_profile, load_elf_symbols, SymbolResolver  # noqa

CLK = 93_750_000
BUCKETS = [
    ("GEMV / weight decode", {"pb_matvec", "pb_row_decode", "pb_code_at", "pb_half_from_be"}),
    ("PI DMA wait + cache maint (pack stream)", {"dma_wait", "dma_read_async", "cart_read", "cart_dma",
        "data_cache_hit_writeback_invalidate", "data_cache_hit_invalidate", "io_read", "io_write"}),
    ("Mamba scan/conv (pb_mamba_step body)", {"pb_mamba_step", "memmove"}),
    ("exp (libm; Mamba dt/dA + attn softmax)", {"expf", "__ieee754_expf", "__expf_finite", "exp", "__ieee754_exp"}),
    ("Attention (pb_attn_step + rope)", {"pb_attn_step", "pb_rope_inv_freq", "powf", "__ieee754_powf", "sinf",
        "cosf", "__kernel_sinf", "__kernel_cosf", "__ieee754_rem_pio2f", "erff", "tanhf"}),
    ("Norms (pb_rmsnorm, sqrtf)", {"pb_rmsnorm", "sqrtf", "__ieee754_sqrtf"}),
    ("Sampling / argmax / text", {"pb_argmax", "pb_sample", "pb_sampler_push", "token_text", "text_append",
        "pick_next", "pb_xorshift32"}),
]

def bucket(fn):
    for name, s in BUCKETS:
        if fn in s: return name
    return "Other (memset, status UI, libc, glue)"

def load_snap(path, res):
    prof = parse_cpu_profile(path)
    agg = {}
    for pc, n, cyc in prof.rows:
        fn = res.resolve(pc)[0]
        agg[fn] = agg.get(fn, 0) + n
    return prof, agg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("elf"); ap.add_argument("assets")
    ap.add_argument("--host"); ap.add_argument("--nm", default="/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain/bin/mips64-elf-nm")
    ap.add_argument("--json")
    a = ap.parse_args()
    run = Path(a.run)
    log = (run / "guest.log").read_text(errors="replace")
    kv = lambda line: dict(x.split("=", 1) for x in line.split(",")[2:] if "=" in x)
    toks = [kv(l) for l in log.splitlines() if l.startswith("T64BENCH,PEBBLE_TOKEN")]
    prompts_done = [l for l in log.splitlines() if l.startswith("T64BENCH,PEBBLE_PROMPT")]
    done = [l for l in log.splitlines() if l.startswith("T64BENCH,PEBBLE_DONE")]
    ms = [float(t["ms"]) for t in toks]; pib = [int(t["pi_bytes"]) for t in toks]
    pims = [float(t["pi_ms"]) for t in toks]
    out = {"tokens": len(toks), "done": bool(done), "prompts_finished": len(prompts_done)}
    if ms:
        q = st.quantiles(ms, n=20) if len(ms) >= 20 else [min(ms)] * 19
        out.update(ms_median=st.median(ms), ms_mean=st.mean(ms), ms_min=min(ms), ms_max=max(ms),
                   ms_p5=q[0], ms_p95=q[-1], ms_stdev=st.pstdev(ms),
                   pi_ms_median=st.median(pims), pi_bytes_median=st.median(pib), pi_bytes_min=min(pib),
                   pi_bytes_max=max(pib), pi_mb_s_median=st.median(float(t["stream_mb_s"]) for t in toks),
                   tok_per_s=1000.0 / st.median(ms))
        by_step = {}
        for t in toks: by_step.setdefault(int(t["step"]), []).append(float(t["ms"]))
        out["ms_by_step_first_last"] = {k: st.mean(v) for k, v in sorted(by_step.items()) if k in (0, 1, max(by_step))}
    # snapshots -> guest-time stamps
    snaps = [json.loads(l) for l in (run / "snaps.jsonl").read_text().splitlines() if l.strip()]
    assets = json.loads(Path(a.assets).read_text())
    nids = [p["n_ids"] for p in assets["prompts"]]
    # prefill estimate: cycles between end of previous prompt (or START) and first token line of the prompt,
    # minus that token's own ms; per prompt token. Snapshot granularity ~44 ms guest + poll latency.
    pre = []
    last_end = None; seen_first = set()
    for s in snaps:
        cyc = s["total_cpu_cycles"]
        for m in s["markers"]:
            if "PEBBLE_START" in m or "PEBBLE_PROMPT" in m:
                last_end = (cyc, None)
            if "PEBBLE_TOKEN" in m:
                d = kv(m); p = int(d["prompt"])
                if p not in seen_first and int(d["step"]) == 0 and last_end is not None:
                    seen_first.add(p)
                    pre_ms = (cyc - last_end[0]) * 1000.0 / CLK - float(d["ms"])
                    pre.append({"prompt": p, "n_ids": nids[p - 1], "prefill_ms": pre_ms,
                                "ms_per_prefill_token": pre_ms / nids[p - 1],
                                "multi_marker_snapshot": len(s["markers"]) > 1})
    out["prefill"] = pre
    if pre:
        out["prefill_ms_per_token_median"] = st.median(x["ms_per_prefill_token"] for x in pre)
    # CPU profile over the generation window: snapshot at START .. last snapshot (before post-DONE idle)
    syms, tend = load_elf_symbols(Path(a.elf), a.nm); res = SymbolResolver(syms, tend)
    i0 = next(i for i, s in enumerate(snaps) if any("PEBBLE_START" in m for m in s["markers"]))
    i1 = max(i for i, s in enumerate(snaps) if any(("PEBBLE_TOKEN" in m or "PEBBLE_DONE" in m) for m in s["markers"]))
    p0, a0 = load_snap(run / "snap" / snaps[i0]["snap"], res)
    p1, a1 = load_snap(run / "snap" / snaps[i1]["snap"], res)
    diff = {k: a1.get(k, 0) - a0.get(k, 0) for k in a1}
    tot = sum(v for v in diff.values() if v > 0)
    win_cyc = p1.total_cpu_cycles - p0.total_cpu_cycles
    steps_in_window = None
    tok_in_window = sum(1 for s in snaps[i0 + 1:i1 + 1] for m in s["markers"] if "PEBBLE_TOKEN" in m)
    pre_in_window = sum(nids[int(kv(m)["prompt"]) - 1] for s in snaps[i0 + 1:i1 + 1] for m in s["markers"]
                        if "PEBBLE_TOKEN" in m and kv(m)["step"] == "0")
    steps_in_window = tok_in_window + pre_in_window
    out["window"] = {"cycles": win_cyc, "ms": win_cyc * 1000.0 / CLK, "samples": tot,
                     "gen_tokens": tok_in_window, "prefill_tokens": pre_in_window, "pb_steps": steps_in_window,
                     "ms_per_pb_step": win_cyc * 1000.0 / CLK / steps_in_window if steps_in_window else None}
    fns = sorted(((k, v) for k, v in diff.items() if v > 0), key=lambda kv_: -kv_[1])
    out["functions"] = [{"fn": k, "share": v / tot, "ms_per_step": v / tot * out["window"]["ms"] / steps_in_window}
                        for k, v in fns[:25]]
    bk = {}
    for k, v in diff.items():
        if v > 0: bk[bucket(k)] = bk.get(bucket(k), 0) + v
    out["buckets"] = [{"bucket": k, "share": v / tot, "ms_per_step": v / tot * out["window"]["ms"] / steps_in_window}
                      for k, v in sorted(bk.items(), key=lambda kv_: -kv_[1])]
    # text check vs host C core (greedy): compare token id sequences per prompt
    if a.host:
        host = [kv(l) for l in Path(a.host).read_text(errors="replace").splitlines() if l.startswith("T64BENCH,PEBBLE_TOKEN")]
        hseq = [(int(t["prompt"]), int(t["step"]), int(t["out"])) for t in host]
        eseq = [(int(t["prompt"]), int(t["step"]), int(t["out"])) for t in toks]
        n = len(eseq)
        out["host_match"] = {"emu_tokens": n, "host_tokens": len(hseq), "prefix_equal": eseq == hseq[:n],
                             "first_mismatch": next((i for i in range(n) if i >= len(hseq) or eseq[i] != hseq[i]), None)}
    out["prompt_texts"] = [l.split(",text=", 1)[1] if ",text=" in l else "" for l in prompts_done]
    js = json.dumps(out, indent=1)
    if a.json: Path(a.json).write_text(js + "\n")
    print(js)

if __name__ == "__main__":
    main()
