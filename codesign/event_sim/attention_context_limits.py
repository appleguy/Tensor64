"""Attention cost/memory vs context length for Monad and Falcon-H1 on N64 (b-5fbif.1).

Reuses checkpoint_tick.predict (SIM-TICK, Falcon-calibrated slopes at ctx 15/34, extrapolated).
KV-format scaling is applied to the attention `reduce` event only (the Tick KV-byte-linear term);
dequant cost for INT8/Q15 is NOT priced. Spilled KV bytes are priced as a PI FLOOR read per token.
Run: python -m codesign.event_sim.attention_context_limits [--json PATH] [--md PATH]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from codesign.event_sim import checkpoint_tick as ct

CONTEXTS = (32, 48, 64, 128, 256)
KV_BYTES = {"FP32": 4, "FP16": 2, "Q15": 2, "INT8": 1}
RDRAM_BYTES = 8 * 1024 * 1024  # ASSUMPTION: 8 MiB (Expansion Pak); 4 MiB base console cannot hold either model's state+buffers
KV_BUDGETS = {  # ASSUMPTION: RDRAM left for KV (+Mamba state) after code/framebuffer/IO buffers
    "streamed": 3 * 1024 * 1024,   # weights streamed via PI, no residency
    "resident6MB": 1 * 1024 * 1024,  # 6,000,000 B weight residency (Tick optimization) leaves ~2.4 MB minus buffers
}
SYSTEM_PROMPT_TOKENS = 32
PC_QUALITY = "TODO-PC"
PC_CMD = ("TODO-PC: no KV-only PC token-agreement run exists (codesign/two_position_host/numerics/EXISTING_KV_QAT_RESULT.md "
          "is a bundled weight+KV logit diff, not agreement). A PC lane runs, per model/ctx/KV format, greedy decode of the "
          "eval prompts with KV fake-quantized (codesign/numerics_v1/shared_qat.py kv_ste per-64-elem head, or "
          "codesign/abi_oracle/body_attn.py int8 KV) vs full-context FP32 KV: "
          "`python -m codesign.numerics_v1.kv_agreement --model {model} --ctx {ctx} --kv {fmt}` (script to be written; reports "
          "token agreement %).")


def _pos_ms(g, ctx, fmt):
    p = ct.predict(g, ctx)
    ev = {e["name"]: e["ms"] for e in p["events"]}
    total = p["timeline"]["makespan_ms"]
    reduce_ms = ev["attention_reduce"]
    scale = KV_BYTES[fmt] / 2  # Tick baseline is 2 B/elem (bf16)
    return total + reduce_ms * (scale - 1)


def build():
    geos = ct.load_geometries()
    out = {"assumptions": {"rdram_bytes": RDRAM_BYTES, "kv_budgets": KV_BUDGETS, "system_prompt_tokens": SYSTEM_PROMPT_TOKENS,
                           "pi_ticks_per_byte": ct.CURRENT_PI_TICKS_PER_BYTE,
                           "timing_label": "SIM-TICK extrapolated (Falcon physical slope ctx 15/34); Monad has no physical capture"},
           "models": {}}
    for name, g in geos.items():
        elems_per_pos = g.num_hidden_layers * 2 * g.num_key_value_heads * g.head_dim
        state_el = g.num_hidden_layers * g.state_elements_per_layer if g.model_type == "falcon_h1" else 0
        rows = []
        for ctx in CONTEXTS:
            for fmt, b in KV_BYTES.items():
                kv = ctx * elems_per_pos * b
                # Falcon Mamba state stored int16 (Tick geometry) except FP32 format -> 4 B
                state = state_el * (4 if fmt == "FP32" else 2)
                resident = kv + state
                row = {"ctx": ctx, "kv_format": fmt, "kv_bytes": kv, "mamba_state_bytes": state, "rdram_bytes": resident}
                for bn, budget in KV_BUDGETS.items():
                    spill = max(0, resident - budget)
                    spill_kv = min(kv, spill)
                    pi_ms = spill_kv * ct.CURRENT_PI_TICKS_PER_BYTE / ct.TICKS_PER_MS
                    base = _pos_ms(g, ctx, fmt)
                    row[bn] = {"fits_rdram": spill == 0, "spill_bytes": spill_kv, "spill_pi_ms_floor": round(pi_ms, 2),
                               "decode_ms_per_token": round(base + pi_ms, 1)}
                row["decode_ms_no_spill_model"] = round(_pos_ms(g, ctx, fmt), 1)
                row["extrapolated"] = True
                row["pc_quality_vs_full_ctx"] = PC_QUALITY
                row["pc_cmd"] = PC_CMD.format(model=name, ctx=ctx, fmt=fmt)
                rows.append(row)
        # prefill (token-serial, no batching: each prompt token streams all weights) vs decode, FP16 KV
        split = []
        for ctx in CONTEXTS:
            pre = sum(_pos_ms(g, c, "FP16") for c in range(1, ctx + 1))
            dec = _pos_ms(g, ctx, "FP16")
            sp = SYSTEM_PROMPT_TOKENS
            sys_kv = sp * elems_per_pos * 2
            cart_dma_ms = sys_kv * ct.CURRENT_PI_TICKS_PER_BYTE / ct.TICKS_PER_MS
            sys_prefill = sum(_pos_ms(g, c, "FP16") for c in range(1, sp + 1))
            split.append({"ctx_prompt_tokens": ctx, "prefill_s": round(pre / 1000, 1), "decode_ms_per_token_at_ctx": round(dec, 1),
                          "sysprompt_tokens": sp, "sysprompt_prefill_s": round(sys_prefill / 1000, 1),
                          "sysprompt_kv_bytes_fp16": sys_kv, "sysprompt_cart_dma_ms_floor": round(cart_dma_ms, 1),
                          "sysprompt_saving_s": round((sys_prefill - cart_dma_ms) / 1000, 1)})
        out["models"][name] = {"kv_elems_per_position": elems_per_pos, "mamba_state_elements": state_el,
                               "rows": rows, "prefill_decode": split}
    return out


def _mb(x):
    return f"{x / 1048576:.2f}"


def markdown(d):
    L = []
    for name, m in d["models"].items():
        L += ["", f"### {name}", "", f"KV elements/position {m['kv_elems_per_position']:,}; Mamba state elements {m['mamba_state_elements']:,}.", "",
              "| ctx | KV fmt | KV MiB | +Mamba state MiB | fits 3 MiB budget (streamed weights) | decode ms/tok (streamed) | fits 1 MiB (6 MB resident) | decode ms/tok (resident6MB) | PC quality |",
              "|---:|---|---:|---:|---|---:|---|---:|---|"]
        for r in m["rows"]:
            s, q = r["streamed"], r["resident6MB"]
            fits = lambda x: "RDRAM" if x["fits_rdram"] else f"spill {_mb(x['spill_bytes'])} MiB to SDRAM"
            L.append(f"| {r['ctx']} | {r['kv_format']} | {_mb(r['kv_bytes'])} | {_mb(r['mamba_state_bytes'])} | {fits(s)} | {s['decode_ms_per_token']}* | {fits(q)} | {q['decode_ms_per_token']}* | TODO-PC |")
        L += ["", f"Prefill vs decode ({name}, FP16 KV, token-serial prefill; system prompt {d['assumptions']['system_prompt_tokens']} tokens):", "",
              "| prompt tokens | prefill s* | decode ms/tok at ctx* | sys-prompt prefill s* | sys-prompt KV FP16 B | cart DMA ms (FLOOR) | saved s* |", "|---:|---:|---:|---:|---:|---:|---:|"]
        for r in m["prefill_decode"]:
            L.append(f"| {r['ctx_prompt_tokens']} | {r['prefill_s']} | {r['decode_ms_per_token_at_ctx']} | {r['sysprompt_prefill_s']} | {r['sysprompt_kv_bytes_fp16']:,} | {r['sysprompt_cart_dma_ms_floor']} | {r['sysprompt_saving_s']} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    ap.add_argument("--md", type=Path)
    a = ap.parse_args()
    d = build()
    if a.json:
        a.json.write_text(json.dumps(d, indent=1) + "\n")
    if a.md:
        a.md.write_text(markdown(d) + "\n")
    if not (a.json or a.md):
        print(markdown(d))


if __name__ == "__main__":
    main()
