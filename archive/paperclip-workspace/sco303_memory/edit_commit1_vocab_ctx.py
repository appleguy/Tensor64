#!/usr/bin/env python3
"""SCO-303 commit 1: thread vocab/ctx knobs through the v6 builder + OWN Makefile.

Atomic: every pair is applied to in-memory text; files are written only after all
pairs assert count==1 and the resulting v6 text compiles. Default 8K/128 builds
never see the header patch or any new define/flag (byte-frozen by construction).
"""
import re
from pathlib import Path

ROOT = Path("/Volumes/NVM/AI_Coding_Projects/Tensor64")
V6 = ROOT / "scripts/build_heldout_x5_v6.py"
MK = ROOT / "benchmarks/n64/heldout_x5_v6/Makefile"

text = V6.read_text()


def rep(old: str, new: str, label: str):
    global text
    n = text.count(old)
    assert n == 1, f"{label}: count {n} != 1 for {old[:90]!r}"
    text = text.replace(old, new)
    print(f"ok: {label}")


# 1. generate_inputs signature continuation line (skip the def ffn_data_layout hit)
lines = text.split("\n")
cand = [l for l in lines if "ffn_data_pad: int = 0) -> dict[str, Any]:" in l and not l.startswith("def")]
assert len(cand) == 1, cand
rep(cand[0], cand[0].replace("ffn_data_pad: int = 0)", "ffn_data_pad: int = 0, vocab: int = 8192, ctx: int = 128)"),
    "v6 generate_inputs sig")

# 2. base generate_inputs call threading
rep("    v5 = base.generate_inputs(seed, prompts_path)",
    "    v5 = base.generate_inputs(seed, prompts_path, vocab=vocab, ctx=ctx)",
    "v6 base call")

# 3. patch_ctx_vocab fn inserted before extend_sections
PATCH_FN = (
    'def patch_ctx_vocab(header: str) -> str:\n'
    '    """Fixed-default X5V6_CTX/X5V6_VOCAB knobs: the enum literals become the knob names and the actual\n'
    '    values arrive via -DX5V6_CTX/-DX5V6_VOCAB (host cc or the Makefile). Called only for non-default\n'
    '    ctx/vocab, so default 8K/128 builds never see this patch (byte-frozen)."""\n'
    '    old = "#ifndef E_LOOPS_CFG\\n#define E_LOOPS_CFG 4\\n#endif\\n"\n'
    '    cnt(header, old)\n'
    '    header = header.replace(old, old + "#ifndef X5V6_CTX\\n#define X5V6_CTX 128\\n#endif\\n#ifndef X5V6_VOCAB\\n#define X5V6_VOCAB 8192\\n#endif\\n")\n'
    '    for old, new in (("E_CTX = 128,", "E_CTX = X5V6_CTX,"), ("E_VOCAB = 8192,", "E_VOCAB = X5V6_VOCAB,")):\n'
    '        cnt(header, old)\n'
    '        header = header.replace(old, new)\n'
    '    return header\n'
    '\n'
    '\n'
)
rep("def extend_sections(x5: dict[str, bytes], seed: int, groups: int, loops: int) -> dict[str, bytes]:",
    PATCH_FN + "def extend_sections(x5: dict[str, bytes], seed: int, groups: int, loops: int) -> dict[str, bytes]:",
    "v6 patch_ctx_vocab insert")

# 4. staged_source signature
rep("wcheck: bool = False, ffn_state_gap_after_gate_bytes: int = 0) -> dict[str, str]:",
    "wcheck: bool = False, ffn_state_gap_after_gate_bytes: int = 0, vocab: int = 8192, ctx: int = 128) -> dict[str, str]:",
    "v6 staged_source sig")

# 5. staged_source: apply ctx/vocab patch after the MoE patch
rep("    if moe_e: header, core = x5v6_moe_core_patch.patch(header, core, a2=moe_e == 10, router_defer=router_defer)\n",
    "    if moe_e: header, core = x5v6_moe_core_patch.patch(header, core, a2=moe_e == 10, router_defer=router_defer)\n"
    "    if vocab != 8192 or ctx != 128:\n"
    "        header = patch_ctx_vocab(header)\n",
    "v6 staged_source ctx patch call")

# 6. compile_oracle signature
rep("moe_router_gemv: bool = False) -> Path:",
    "moe_router_gemv: bool = False, vocab: int = 8192, ctx: int = 128) -> Path:",
    "v6 compile_oracle sig")

# 7. compile_oracle one-line subprocess cmd -> cmd list + conditional defines
pat = re.compile(r'    subprocess\.run\(\[cc, "-O2".*?str\(cdir / "host_oracle\.c"\).*?check=True, cwd=ROOT\)', re.S)
assert len(pat.findall(text)) == 1, "compile_oracle cmd match count != 1"
NEW_ORACLE_CMD = (
    '    cmd = [cc, "-O2", "-std=c11", "-fno-fast-math", "-ffp-contract=off", f"-DE_F_CFG={f}", "-DE_LOOPS_CFG=4", f"-DX5V6_G={groups}", f"-DX5V6_R={loops}", f"-DX5V6_MOE_E={moe_e}", f"-DX5V6_MOE_EXPERT={moe_expert}", f"-DX5V6_MOE_ROUTER_GEMV={int(moe_router_gemv)}", f"-DX5V6_A2={int(moe_e == 10)}"]\n'
    '    if vocab != 8192:\n'
    '        cmd.append(f"-DX5V6_VOCAB={vocab}")\n'
    '    if ctx != 128:\n'
    '        cmd.append(f"-DX5V6_CTX={ctx}")\n'
    '    cmd.extend(["-I" + str(cdir), str(cdir / "host_oracle.c"), str(cdir / "e2e_core.c"), "-lm", "-o", str(out)])\n'
    '    subprocess.run(cmd, check=True, cwd=ROOT)'
)
text = pat.sub(lambda _m: NEW_ORACLE_CMD, text, count=1)
print("ok: v6 compile_oracle cmd split")

# 8. compile_replay signature
rep("engram_rows12: bool = False) -> Path:",
    "engram_rows12: bool = False, vocab: int = 8192, ctx: int = 128) -> Path:",
    "v6 compile_replay sig")

# 9. compile_replay conditional defines
rep('    if engram_rows12:\n        cmd.append("-DX5V6_ENGRAM_ROWS12=1")\n',
    '    if engram_rows12:\n        cmd.append("-DX5V6_ENGRAM_ROWS12=1")\n'
    '    if vocab != 8192:\n        cmd.append(f"-DX5V6_VOCAB={vocab}")\n'
    '    if ctx != 128:\n        cmd.append(f"-DX5V6_CTX={ctx}")\n',
    "v6 compile_replay defines")

# 10/11. extra_state_bytes ctx threading (estimate only; never build ID / ROM bytes)
rep("def extra_state_bytes(groups: int, loops: int) -> int:",
    "def extra_state_bytes(groups: int, loops: int, ctx: int = 128) -> int:",
    "v6 extra_state_bytes sig")
rep("(2 * 2 * 128 * 64 + 2 * 2 * 2 * 128 * 4)",
    "(2 * 2 * ctx * 64 + 2 * 2 * 2 * ctx * 4)",
    "v6 extra_state_bytes kv ctx")

# 12. build_one signature (whitespace-free substring)
rep("ffn_data_pad: int = 0, ffn_state_gap_after_gate_bytes: int = 0) -> dict[str, Any]:",
    "ffn_data_pad: int = 0, ffn_state_gap_after_gate_bytes: int = 0, vocab: int = 8192, ctx: int = 128) -> dict[str, Any]:",
    "v6 build_one sig")

# 13. staged_source call
rep("ffn_state_gap_after_gate_bytes))",
    "ffn_state_gap_after_gate_bytes, vocab=vocab, ctx=ctx))",
    "v6 staged_source call")

# 14/15. oracle + replay calls
rep("oracle = compile_oracle(source, work, f, groups, loops, moe_e, moe_expert, moe_router_gemv)",
    "oracle = compile_oracle(source, work, f, groups, loops, moe_e, moe_expert, moe_router_gemv, vocab=vocab, ctx=ctx)",
    "v6 oracle call")
rep("replay_exe = compile_replay(source, work, f, groups, loops, engram_rows12=engram_rows12) if real else None",
    "replay_exe = compile_replay(source, work, f, groups, loops, engram_rows12=engram_rows12, vocab=vocab, ctx=ctx) if real else None",
    "v6 replay call")

# 16. make cmd non-default vars
rep('    if engram_rows12:\n        cmd.insert(-1, "X5V6_ENGRAM_ROWS12=1")\n',
    '    if engram_rows12:\n        cmd.insert(-1, "X5V6_ENGRAM_ROWS12=1")\n'
    '    if ctx != 128:\n        cmd.insert(-1, f"X5V6_CTX={ctx}")\n'
    '    if vocab != 8192:\n        cmd.insert(-1, f"X5V6_VOCAB={vocab}")\n',
    "v6 make cmd vars")

# 17/18. manifest: truthful ctx + prompt_tokens/vocab_size; non-default build_flags
rep('"repetitions_per_case": 1, "context_tokens": 128, "plan": plan,',
    '"repetitions_per_case": 1, "context_tokens": ctx, "prompt_tokens": 128, "vocab_size": vocab, "plan": plan,',
    "v6 manifest ctx fields")
rep('        "hotset_audit": "scripts/audit_icache_hotset.py (icache_hotset_audit.txt)",\n    }\n    if stage_check:',
    '        "hotset_audit": "scripts/audit_icache_hotset.py (icache_hotset_audit.txt)",\n    }\n'
    '    if ctx != 128:\n        manifest["build_flags"].append(f"-DX5V6_CTX={ctx}")\n'
    '    if vocab != 8192:\n        manifest["build_flags"].append(f"-DX5V6_VOCAB={vocab}")\n'
    '    if stage_check:',
    "v6 manifest build_flags")

# 19. CLI args
rep('    ap.add_argument("--moe-shared", type=int, default=672)',
    '    ap.add_argument("--vocab", type=int, choices=(8192, 16384), default=8192,\n'
    '                    help="embedding/logit rows (8192 default; 16384 = champion 16K vocab)")\n'
    '    ap.add_argument("--ctx", type=int, choices=(128, 256), default=128,\n'
    '                    help="KV/rope context tokens (128 default; 256 = champion 256-ctx experiment; prompts stay 128 tokens)")\n'
    '    ap.add_argument("--moe-shared", type=int, default=672)',
    "v6 CLI args")

# 20/21. main() call sites (disambiguated against the validate_* hits)
rep("a.overlap, a.wcheck,\n                                 a.ffn_data_pad)",
    "a.overlap, a.wcheck,\n                                 a.ffn_data_pad, vocab=a.vocab, ctx=a.ctx)",
    "v6 main generate_inputs call")
rep("a.engram_rows12, a.wcheck, a.wcheck_inject, a.ffn_data_pad,\n                               a.ffn_state_gap_after_gate)",
    "a.engram_rows12, a.wcheck, a.wcheck_inject, a.ffn_data_pad,\n                               a.ffn_state_gap_after_gate, vocab=a.vocab, ctx=a.ctx)",
    "v6 main build_one call")

# 22. estimate call
rep("+ RUNTIME_STATE_ESTIMATE + extra_state_bytes(groups, loops))",
    "+ RUNTIME_STATE_ESTIMATE + extra_state_bytes(groups, loops, ctx))",
    "v6 estimate call")

compile(text, "build_heldout_x5_v6.py", "exec")
print("ok: v6 syntax")

V6.write_text(text)
print("wrote", V6)

# ---- Makefile ----
mk = MK.read_text()


def repmk(old: str, new: str, label: str):
    global mk
    n = mk.count(old)
    assert n == 1, f"{label}: count {n} != 1 for {old[:90]!r}"
    mk = mk.replace(old, new)
    print(f"ok: {label}")


repmk("X5V6_SD_BRAM ?= 0\n",
      "X5V6_SD_BRAM ?= 0\nX5V6_CTX ?= 128\nX5V6_VOCAB ?= 8192\n",
      "mk defaults")
repmk("# Extra compiler flags appended last (e.g. -O3 for the compiler-flag A/B); empty = the -O2 default build.\n",
      "# Opt-in non-default context/vocab knobs; absent flags preserve the 8K/128 default build.\n"
      "ifneq ($(X5V6_CTX),128)\nCFLAGS += -DX5V6_CTX=$(X5V6_CTX)\nendif\n"
      "ifneq ($(X5V6_VOCAB),8192)\nCFLAGS += -DX5V6_VOCAB=$(X5V6_VOCAB)\nendif\n"
      "# Extra compiler flags appended last (e.g. -O3 for the compiler-flag A/B); empty = the -O2 default build.\n",
      "mk ifneq blocks")

MK.write_text(mk)
print("wrote", MK)
print("ALL DONE")
