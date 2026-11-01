#!/usr/bin/env python3
"""Strict SRAM verifier for the e2e decoder v1 ROM. Never touches the console.

Binds ROM/ELF/manifest identity and payload CRC, then requires every generated token id and
logit-vector CRC32 to equal the host bit-exact simulator output (sim_e2e_v1.py --out).
"""
from __future__ import annotations
import argparse, hashlib, json, re, struct, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.verify_grouped_stream_physical import attributes, read_crc_checked_payload  # noqa: E402
from experiments.t64_quality.e2e_decoder_v1.sim_source_fingerprint_v1 import validate_fixture_source  # noqa: E402

HZ = 46_875_000
STAGES = ["embed", "norm", "quant", "gemv", "epilogue", "rope", "kvstore", "aquant", "akey", "asoft", "aval", "afin", "act", "head", "argmax", "engram"]


def sha(p: Path) -> str: return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_expected_prompts(exp: dict, meta: dict) -> None:
    """Bind replay inputs, in order, to the prompt bytes embedded in the ROM."""
    n, gen = meta["n_prompts"], meta["gen_tokens"]
    results = exp["results"]
    if type(n) is not int or type(gen) is not int or n <= 0 or gen <= 0 or len(results) != n:
        raise ValueError("expected prompt counts")
    data = b"T64PRM01" + struct.pack(">II", n, gen)
    for result in results:
        ids = result["ids"]
        if not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < 8192 for i in ids):
            raise ValueError("expected prompt token ids")
        if len(result["tokens"]) != gen or len(result["logit_crc32"]) != gen:
            raise ValueError("expected generated token count")
        body = b"".join(struct.pack(">H", i) for i in ids)
        data += struct.pack(">I", len(ids)) + body + b"\0" * ((-len(body)) % 4)
    if hashlib.sha256(data).hexdigest() != meta["prompts_sha256"]:
        raise ValueError("simulator expected prompts differ from ROM")


def verify_timing_rows(rows: list[str], results: list[dict], gen: int):
    """Bind each timing record to exactly one replay prompt and phase."""
    prompts = [attributes(r, "T64BENCH,E2E_PROMPT,") for r in rows if r.startswith("T64BENCH,E2E_PROMPT,")]
    stages = [attributes(r, "T64BENCH,E2E_STAGES,") for r in rows if r.startswith("T64BENCH,E2E_STAGES,")]
    if len(prompts) != len(results) or len(stages) != 2 * len(results):
        raise ValueError("prompt/stage row count")
    by_prompt, by_stage = {}, {}
    for row in prompts:
        p = int(row["p"])
        if p in by_prompt or not 0 <= p < len(results): raise ValueError("prompt row identity")
        if int(row["len"]) != len(results[p]["ids"]) or int(row["gen"]) != gen:
            raise ValueError("prompt row shape")
        by_prompt[p] = row
    for row in stages:
        p, scope = int(row["p"]), row["scope"]
        key = (p, scope)
        if not 0 <= p < len(results) or scope not in ("prefill", "decode") or key in by_stage:
            raise ValueError("stage row identity")
        if int(row["tokens"]) != (len(results[p]["ids"]) - 1 if scope == "prefill" else gen):
            raise ValueError("stage row token count")
        by_stage[key] = row
    return by_prompt, by_stage


def verify_decode_ticks(tokens: list[dict], prompt: dict) -> list[int]:
    """Check guest Count deltas and their prompt aggregate, including wraparound."""
    ticks = []
    for token in tokens:
        start, end, elapsed = (int(token[k]) for k in ("start", "end", "ticks"))
        if not (0 <= start < 1 << 32 and 0 <= end < 1 << 32):
            raise ValueError("token Count range")
        if not 0 < elapsed < 1 << 31 or (end - start) % (1 << 32) != elapsed:
            raise ValueError("token Count delta")
        ticks.append(elapsed)
    if int(prompt["decode_ticks"]) != sum(ticks):
        raise ValueError("prompt decode tick sum")
    return ticks


def verify(sram: Path, rom: Path, manifest: Path, elf: Path | None, expected: Path,
           decode=None, allow_legacy_fixture: bool = False) -> dict:
    exp = json.loads(expected.read_text())
    freshness = validate_fixture_source(exp.get("sim_source_sha256"), allow_legacy_fixture)
    meta = json.loads(manifest.read_text())
    if meta.get("schema") != "tensor64-e2e-decoder-build-v1": raise ValueError("manifest schema")
    if sha(rom) != meta["rom_sha256"]: raise ValueError("ROM SHA mismatch")
    if elf is not None and sha(elf) != meta["elf_sha256"]: raise ValueError("ELF SHA mismatch")
    bid = meta["rom_build_id"]
    if not re.fullmatch(r"t64rom1:e2e[0-9a-f]{20}", bid) or rom.read_bytes().count(bid.encode()) != 1: raise ValueError("build id")
    if exp["blob_sha256"] != meta["weights_sha256"]: raise ValueError("simulator expected output is for different weights")
    verify_expected_prompts(exp, meta)
    text, env = read_crc_checked_payload(sram.read_bytes())
    rows = text.splitlines()
    if rows.count("META,rom_build_id=" + bid) != 1 or rows.count("META,schema=e2e_decoder_v1") != 1: raise ValueError("guest/ROM identity")
    bad = [r for r in rows if r.startswith(("ERROR,", "T64HW,TRUNCATED"))]
    if bad: raise ValueError("guest error/truncation: " + bad[0][:100])
    if rows.count("STATUS,e2e_decoder,passed") != 1 or rows.count("T64BENCH,E2E_DECODER_DONE,1") != 1: raise ValueError("terminal status missing")
    def one(prefix):
        m = [attributes(r, prefix) for r in rows if r.startswith(prefix)]
        if len(m) != 1: raise ValueError(f"expected exactly one {prefix}")
        return m[0]
    start = one("T64BENCH,START,")
    if (int(start["rdram_bytes"]), int(start["expansion_pak"]), int(start["ticks_per_sec"])) != (8388608, 1, HZ): raise ValueError("START")
    setup = one("T64BENCH,E2E_SETUP,")
    if int(setup["weights_crc32"], 16) != int(meta["weights_crc32"], 16) or int(setup["prompts_crc32"], 16) != int(meta["prompts_crc32"], 16):
        raise ValueError("guest weights/prompts CRC differs from manifest")
    if int(setup["n_prompts"]) != meta["n_prompts"] or int(setup["gen_tokens"]) != meta["gen_tokens"]: raise ValueError("setup counts")
    can = one("T64BENCH,E2E_CANARY,")
    if (can["gemv_bad"], can["key_bad"], can["value_bad"], can["guards"]) != ("0", "0", "0", "1"): raise ValueError("canary failed")
    if one("T64BENCH,E2E_GUARDS,")["passed"] != "1": raise ValueError("guards")
    toks = [attributes(r, "T64BENCH,E2E_TOK,") for r in rows if r.startswith("T64BENCH,E2E_TOK,")]
    n, g = meta["n_prompts"], meta["gen_tokens"]
    if len(toks) != n * g: raise ValueError("token row count")
    prompt_rows, stage_rows = verify_timing_rows(rows, exp["results"], g)
    per_prompt, mism = [], 0
    for p in range(n):
        want = exp["results"][p]
        got = [t for t in toks if int(t["p"]) == p]
        ids = [int(t["id"]) for t in got]; crcs = [t["crc"] for t in got]
        if [int(t["i"]) for t in got] != list(range(g)): raise ValueError("token order")
        ok_ids = ids == want["tokens"]; ok_crc = crcs == want["logit_crc32"]
        first = next((i for i in range(g) if ids[i] != want["tokens"][i] or crcs[i] != want["logit_crc32"][i]), None)
        mism += (not ok_ids) + (not ok_crc)
        pr = prompt_rows[p]
        ticks = verify_decode_ticks(got, pr)
        stages = {scope: stage_rows[(p, scope)] for scope in ("prefill", "decode")}
        entry = {"name": want["name"], "tokens_bit_exact": ok_ids, "logit_crc_bit_exact": ok_crc, "first_mismatch": first,
                 "token_ids": ids, "decode_ticks_per_token": ticks,
                 "prefill_ticks": int(pr["prefill_ticks"]), "decode_ticks": int(pr["decode_ticks"]),
                 "mean_ms_per_token": sum(ticks) / len(ticks) * 1000 / HZ,
                 "stage_ms_per_decode_token": {s: int(stages["decode"][s]) / g * 1000 / HZ for s in STAGES},
                 "stage_ms_per_prefill_token": ({s: int(stages["prefill"][s]) / int(stages["prefill"]["tokens"]) * 1000 / HZ for s in STAGES} if int(stages["prefill"]["tokens"]) else None)}
        if decode: entry["text"] = decode(want["ids"] + ids)
        per_prompt.append(entry)
    heap = one("T64BENCH,E2E_HEAP,")
    aux = one("T64BENCH,E2E_AUX_FINAL,")
    all_ticks = [t for e in per_prompt for t in e["decode_ticks_per_token"]]
    mean_ms = sum(all_ticks) / len(all_ticks) * 1000 / HZ
    return {"schema": "t64-e2e-decoder-physical-sram-strict-v1", "status": "accepted_bit_exact" if mism == 0 else "NUMERIC_MISMATCH_vs_simulator",
            "sim_source_freshness": freshness,
            "rom_build_id": bid, "rom_sha256": meta["rom_sha256"], "sram_sha256": hashlib.sha256(sram.read_bytes()).hexdigest(),
            "envelope": env, "mean_ms_per_decoded_token": mean_ms, "tokens_per_s": 1000 / mean_ms,
            "prompts": per_prompt, "heap": heap, "aux_final": aux, "load_ticks": int(setup["load_ticks"]),
            "timing_class": "raw_guest_CP0_Count_nominal_46.875MHz", "console_timing_verified": False}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sram", type=Path, required=True); ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--expected", type=Path, required=True); ap.add_argument("--out", type=Path)
    ap.add_argument("--allow-legacy-fixture", action="store_true",
                    help="allow a simulator fixture without a matching sim_source_sha256 (reported in output)")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(ROOT / "experiments/t64_quality/tokenizer.json"))
    r = verify(a.sram, a.build / "e2e_decoder_v1.z64", a.build / "manifest.json", a.build / "e2e_decoder_v1.elf", a.expected,
               tk.decode, allow_legacy_fixture=a.allow_legacy_fixture)
    s = json.dumps(r, indent=1)
    if a.out: a.out.write_text(s + "\n")
    print(s[:3000]); sys.exit(0 if r["status"] == "accepted_bit_exact" else 1)
