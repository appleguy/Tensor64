#!/usr/bin/env python3
"""SCO-633 english_bps_proxy_v1: SIM x HOST visible-English bytes/s planning proxy.

    proxy bytes/s  =  assistant bytes per token (HOST)  /  seconds per token (SIM)

for every native English tokenizer V in {8K, 12K, 16K, 24K, 32K} crossed with output-head
rank in {128, 192}, plus the Lightning16K and Mellum16K baselines at V16K (also crossed
with both ranks). CPU only, stdlib only, no GPU, no network, no training.

Evidence classes (every number carries one):
  SIM       Tick seconds/token from the SCO-513 study-v2 30-arm CSV (old dense G5/R2/F1344
            shape, NOT the MoE+Engram champion; V24K/V32K and r192 are extrapolated axes).
  HOST      token and byte counts from stored tokenizers on pinned inputs (study-v2 dev
            panel = "panel 1"; SCO-637 curriculum panel = "panel 2").
  ANALYTIC  arithmetic on SIM/HOST numbers (break-even, percentages, ranks).
  SIM×HOST proxy
            the quotient above. It is a planning proxy, not a measurement: it ignores
            encoder cost, memory fit, trained quality, control/EOS tokens and N64 I/O.

Inputs are SHA-256 pinned; the Tick CSV is hashed from the exact bytes that are then
parsed, and any mismatch refuses to run before anything is written. Output directories
are write-once.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

LABEL = "SIM×HOST proxy"
SCHEMA = "tensor64-english-bps-proxy-v1"

HERE = Path(__file__).resolve()
STUDY = HERE.parents[1]
PRIVATE = Path("/Volumes/NVM/Tensor64-Private/working")
TICK_CSV = PRIVATE / "headrank-english-tokenizer-20261103-v2/tick-final/tick_30_arms.csv"
TOK_DIR = PRIVATE / "training_panel/headrank_english_tokenizer_20261103_study_v2"
PANEL2_RESULTS = (PRIVATE / "overnight-sco627/fca447c3-a642-49d6-9ff5-1995664df6f5"
                  / "second_panel_v1_run01/results.json")
SCO827_RESULTS = PRIVATE / "overnight-sco574-qwen/SCO-827/run05/results.json"
AGGREGATE = STUDY / "tokenizer/aggregate_results.json"
DECISION = STUDY / "DECISION.md"

EXPECTED_TICK_SHA = "f416e87113cbc710f536e8434c367e0c6a0d6ef8c9e93a84ccdf812d0589942e"
PIN_AGGREGATE = "17d71acfe094f485da4ff6ac5c27f05c7c8e5304cc7918c09ee99fc0e5b85804"
PIN_PANEL2 = "95ee81884ab5dc9f32633687dbb74e64137ab26c705419a852181f638ef0c3e0"
PIN_SCO827 = "fe3158b8034e19cb8a2341a5889bd3ada9847c47782e3631f3730cf260712c52"

VOCABS = (8192, 12288, 16384, 24576, 32768)
RANKS = (128, 192)
TICK_RANKS = (64, 96, 128, 192, 256, 512)
ANCHOR = (16384, 128)
ANCHOR_MS = 827.127          # DECISION.md section 2, padded Tick ms/token, to 3 decimals
# DECISION.md section 1/5 break-even: extra bytes/token needed over V16K/r128, percent.
DECISION_BREAK_EVEN = {(24576, 128): 1.695, (32768, 128): 3.385}

# Panel-1 byte totals shared by every candidate (DECISION.md section 5).
P1_ASSISTANT_BYTES = 153850
P1_USER_BYTES = 101662
P2_BYTES = {"prompt": 4333, "reference": 7118, "pooled": 11451}

# Panel 2 has no assistant/user labels: "reference" is the illustrative assistant answer
# (assistant analogue), "prompt" the user-side text (user analogue). SECOND_PANEL_v1.md
# section 5 uses the same mapping.
P2_ASSISTANT = "reference"
P2_USER = "prompt"

BIAS_NATIVE = ("PANEL-1 BIAS: native tokenizers were fit on a corpus whose phrases recur in "
               "panel 1; native16K leads Mellum by +13.77% on panel 1 but trails by -4.66% on "
               "panel 2 (SCO-827). Bias size measured for native16K only; not measured for "
               "other native vocab sizes")
BIAS_BASELINE = "no known panel-1 advantage (not fit on the native fit corpus)"
CAVEAT = ("ignores encoder cost, memory fit, trained quality and control/EOS tokens; SIM is the "
          "old dense G5/R2/F1344 shape, not the MoE+Engram champion")


class PinError(RuntimeError):
    """An input differs from its pinned SHA-256; do not use it."""


class ConsistencyError(RuntimeError):
    """An input is internally inconsistent or disagrees with the study record."""


@dataclass(frozen=True)
class Candidate:
    key: str            # short row name used in tables
    label: str
    family: str         # "native" or "baseline"
    vocab: int
    p1_file: str        # panel-1 result.json, relative to TOK_DIR
    p1_sha: str         # pinned SHA-256 of that file
    p1_name: str        # "name" field inside the panel-1 result.json
    p2_name: str        # "name" field inside the panel-2 results.json


CANDIDATES = (
    Candidate("native8K", "Native English 8K", "native", 8192,
              "run01/english_ascii_8192_uncapped.result.json",
              "e7953fc744afb710ae458e3859991907ccfd605eb9b577f2be6fdf10474c6e8c",
              "english_ascii_8192_uncapped", "english_ascii_8192_uncapped"),
    Candidate("native12K", "Native English 12K", "native", 12288,
              "run01/english_ascii_12288_uncapped.result.json",
              "83777281ae148a5a449ea5dfe51abdbbcf977607c4b6822e4e69f8cbac84b527",
              "english_ascii_12288_uncapped", "english_ascii_12288_uncapped"),
    Candidate("native16K", "Native English 16K", "native", 16384,
              "run01/english_ascii_16384_uncapped.result.json",
              "4c9ccb3889e8de66abe66017c3887277251394ffa1e2ab366ef10cb878adbe60",
              "english_ascii_16384_uncapped", "english_ascii_16384_uncapped"),
    Candidate("native24K", "Native English 24K", "native", 24576,
              "run01/english_ascii_24576_uncapped.result.json",
              "e9cea44b873da31d1c670fda9c215fe2feb08bcd9fe639ac3d71d8714cfb9e2c",
              "english_ascii_24576_uncapped", "english_ascii_24576_uncapped"),
    Candidate("native32K", "Native English 32K", "native", 32768,
              "run01/english_ascii_32768_uncapped.result.json",
              "e957b16577cdd1836d3a8efd302acd6f952739c614755bdf2c9fa0fed79f498d",
              "english_ascii_32768_uncapped", "english_ascii_32768_uncapped"),
    Candidate("Lightning16K", "Lightning16K (teacher_subset_16384)", "baseline", 16384,
              "run01/teacher_subset_16384.result.json",
              "0cadc9a9bd5378e953bd135afc6e4f851cbcb01db5ed2d30b6366fcb61f34cea",
              "teacher_subset_16384", "teacher_subset_16384"),
    Candidate("Mellum16K", "Mellum16K (selected ASCII16K)", "baseline", 16384,
              "Mellum2_existing16K.result.json",
              "b32e682d73260160696ad2a6947d661adba1b276cab9e5ab1bec66d62c184a3d",
              "mellum_selected_16384", "Mellum2_OPTIMIZED_ASCII16K"),
)
INCUMBENT_KEY = "native16K"   # the DECISION.md incumbent tokenizer (with rank 128)


# --------------------------------------------------------------------------- pinning

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_pinned(path, expected_sha: str) -> bytes:
    """Read the whole file once, hash those exact bytes, return them only on a match."""
    data = Path(path).read_bytes()
    got = sha256_bytes(data)
    if got != expected_sha:
        raise PinError(f"{path}: sha256 {got} != pinned {expected_sha}; refusing to use it")
    return data


# --------------------------------------------------------------------------- SIM side

@dataclass(frozen=True)
class TickRow:
    vocab: int
    rank: int
    padded_ms: float                 # SIM: v2 padded-shape Tick ms/token (DECISION table)
    legacy_ms: float                 # SIM: original legacy Tick ms/token (sensitivity only)
    rank_measured: bool              # the study measured this head rank (PHYS-anchored)
    vocab_in_measured_range: bool    # vocab <= 16384
    csv_required_gain_pct: float     # the CSV's own break-even column (cross-check)


def _flag(text: str) -> bool:
    if text not in ("True", "False"):
        raise ConsistencyError(f"unexpected boolean text {text!r}")
    return text == "True"


def parse_tick(data: bytes) -> dict:
    """Parse the 30-arm Tick CSV from already-verified bytes."""
    reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
    rows = {}
    for rec in reader:
        row = TickRow(
            vocab=int(rec["vocab"]), rank=int(rec["rank"]),
            padded_ms=float(rec["padded_tick_ms"]), legacy_ms=float(rec["legacy_tick_ms"]),
            rank_measured=_flag(rec["measured_head_rank"]),
            vocab_in_measured_range=_flag(rec["measured_head_vocab_range"]),
            csv_required_gain_pct=float(rec["required_bytes_per_token_gain_pct"]))
        key = (row.vocab, row.rank)
        if key in rows:
            raise ConsistencyError(f"duplicate Tick arm {key}")
        rows[key] = row
    expected = {(v, r) for v in VOCABS for r in TICK_RANKS}
    if set(rows) != expected:
        raise ConsistencyError("Tick CSV does not hold exactly the 5 x 6 = 30 study arms")
    return rows


def load_tick(path=TICK_CSV, expected_sha: str = EXPECTED_TICK_SHA) -> dict:
    """Verify the pinned SHA-256 first, then parse the very bytes that were hashed."""
    return parse_tick(read_pinned(path, expected_sha))


def break_even_pct(tick: dict, vocab: int, rank: int) -> float:
    """ANALYTIC: extra bytes/token (percent) needed over V16K/r128 to match its bytes/s."""
    return 100.0 * (tick[(vocab, rank)].padded_ms / tick[ANCHOR].padded_ms - 1.0)


def check_tick(tick: dict) -> None:
    """Runtime guards: anchor, DECISION.md break-evens, and the CSV's own column."""
    if round(tick[ANCHOR].padded_ms, 3) != ANCHOR_MS:
        raise ConsistencyError(f"r128/V16K anchor {tick[ANCHOR].padded_ms} != {ANCHOR_MS}")
    for key, want in DECISION_BREAK_EVEN.items():
        got = round(break_even_pct(tick, *key), 3)
        if got != want:
            raise ConsistencyError(f"break-even {key}: {got} != DECISION.md {want}")
    for key, row in tick.items():
        if abs(break_even_pct(tick, *key) - row.csv_required_gain_pct) > 1e-9:
            raise ConsistencyError(f"break-even column disagrees for arm {key}")


# --------------------------------------------------------------------------- HOST side

def _part(node: dict, what: str, expect_bytes: int) -> dict:
    nbytes, tokens = int(node["original_bytes"]), int(node["tokens"])
    if nbytes != expect_bytes:
        raise ConsistencyError(f"{what}: {nbytes} bytes != shared panel total {expect_bytes}")
    if tokens <= 0 or node.get("exact_roundtrip_failures", 0) != 0:
        raise ConsistencyError(f"{what}: bad token count or round-trip failures")
    bpt = nbytes / tokens
    if abs(bpt - float(node["bytes_per_token"])) > 1e-9:
        raise ConsistencyError(f"{what}: stored bytes_per_token disagrees with bytes/tokens")
    return {"bytes": nbytes, "tokens": tokens, "bpt": bpt}


def parse_panel1(data: bytes, cand: Candidate) -> dict:
    doc = json.loads(data)
    if doc["name"] != cand.p1_name or int(doc["vocab"]) != cand.vocab:
        raise ConsistencyError(f"{cand.p1_file}: name/vocab do not match {cand.key}")
    return {"assistant": _part(doc["dev_assistant"], f"{cand.key} p1 assistant", P1_ASSISTANT_BYTES),
            "user": _part(doc["dev_user"], f"{cand.key} p1 user", P1_USER_BYTES)}


def parse_panel2(data: bytes) -> dict:
    doc = json.loads(data)
    if doc.get("evidence") != "HOST" or doc.get("identity_violations"):
        raise ConsistencyError("panel-2 results are not clean HOST identity-checked results")
    out = {}
    for cand in doc["candidates"]:
        if cand["exact_roundtrip_failures"] != 0 or cand["included_rows"] != 75:
            raise ConsistencyError(f"panel 2 {cand['name']}: round-trip failure or row drift")
        entry = {}
        for part, want in P2_BYTES.items():
            node = cand[part]
            if int(node["bytes"]) != want:
                raise ConsistencyError(f"panel 2 {cand['name']} {part}: byte total drift")
            bpt = int(node["bytes"]) / int(node["tokens"])
            if abs(bpt - float(node["bytes_per_token"])) > 1e-9:
                raise ConsistencyError(f"panel 2 {cand['name']} {part}: bpt disagrees")
            entry[part] = {"bytes": int(node["bytes"]), "tokens": int(node["tokens"]), "bpt": bpt}
        entry["vocab"] = int(cand["vocab_size"])
        out[cand["name"]] = entry
    return out


def check_against_aggregate(data: bytes, panel1: dict) -> None:
    """Cross-check panel-1 tokens/bytes against tokenizer/aggregate_results.json."""
    by_name = {r["name"]: r for r in json.loads(data)["results"]}
    for cand in CANDIDATES:
        agg = by_name[cand.p1_name]
        for role, key in (("assistant", "dev_assistant"), ("user", "dev_user")):
            got = panel1[cand.key][role]
            if (got["tokens"], got["bytes"]) != (int(agg[key]["tokens"]), int(agg[key]["original_bytes"])):
                raise ConsistencyError(f"{cand.key} p1 {role} disagrees with aggregate_results.json")


# --------------------------------------------------------------------------- the proxy

def proxy_bps(bytes_per_token: float, ms_per_token: float) -> float:
    """SIM×HOST proxy: visible bytes/s = (bytes/token) / (seconds/token)."""
    return bytes_per_token / (ms_per_token / 1000.0)


def competition_ranks(values) -> list:
    """1 = highest. Ties (equal to 9 decimals) share the best rank, like 1,2,2,4."""
    keyed = [round(v, 9) for v in values]
    order = sorted(range(len(keyed)), key=lambda i: (-keyed[i], i))
    ranks, prev, current = [0] * len(keyed), None, 0
    for pos, i in enumerate(order, 1):
        if keyed[i] != prev:
            prev, current = keyed[i], pos
        ranks[i] = current
    return ranks


def _pct(new: float, old: float) -> float:
    return 100.0 * (new / old - 1.0)


def build_rows(tick: dict, panel1: dict, panel2: dict, shas: dict) -> list:
    """shas maps candidate key -> {source_sha256_* columns}."""
    rows = []
    for cand in CANDIDATES:
        p1, p2 = panel1[cand.key], panel2[cand.p2_name]
        if p2["vocab"] != cand.vocab:
            raise ConsistencyError(f"panel 2 vocab mismatch for {cand.key}")
        for rank in RANKS:
            t = tick[(cand.vocab, rank)]
            sec = t.padded_ms / 1000.0
            rows.append({
                "label": LABEL, "candidate": cand.key, "candidate_label": cand.label,
                "family": cand.family, "vocab": cand.vocab, "rank": rank,
                "sim_ms_per_token__SIM": t.padded_ms,
                "sim_seconds_per_token__SIM": sec,
                "legacy_tick_ms__SIM": t.legacy_ms,
                "sim_vocab_extrapolated__SIM": not t.vocab_in_measured_range,
                "sim_rank_extrapolated__SIM": not t.rank_measured,
                "required_gain_vs_incumbent_pct__ANALYTIC": break_even_pct(tick, cand.vocab, rank),
                # panel 1, assistant (generation side: drives the proxy)
                "p1_asst_bytes__HOST": p1["assistant"]["bytes"],
                "p1_asst_tokens__HOST": p1["assistant"]["tokens"],
                "p1_asst_bytes_per_token__HOST": p1["assistant"]["bpt"],
                "p1_asst_bytes_per_s__PROXY": proxy_bps(p1["assistant"]["bpt"], t.padded_ms),
                # panel 1, user (input side: reported separately, never in the proxy)
                "p1_user_bytes__HOST": p1["user"]["bytes"],
                "p1_user_tokens__HOST": p1["user"]["tokens"],
                "p1_user_bytes_per_token__HOST": p1["user"]["bpt"],
                # panel 2, reference = assistant analogue
                "p2_asst_bytes__HOST": p2[P2_ASSISTANT]["bytes"],
                "p2_asst_tokens__HOST": p2[P2_ASSISTANT]["tokens"],
                "p2_asst_bytes_per_token__HOST": p2[P2_ASSISTANT]["bpt"],
                "p2_asst_bytes_per_s__PROXY": proxy_bps(p2[P2_ASSISTANT]["bpt"], t.padded_ms),
                # panel 2, pooled prompt+reference (the SCO-827 / SCO-637 headline)
                "p2_pooled_bytes__HOST": p2["pooled"]["bytes"],
                "p2_pooled_tokens__HOST": p2["pooled"]["tokens"],
                "p2_pooled_bytes_per_token__HOST": p2["pooled"]["bpt"],
                "p2_pooled_bytes_per_s__PROXY": proxy_bps(p2["pooled"]["bpt"], t.padded_ms),
                # panel 2, prompt = user analogue (reported separately)
                "p2_user_bytes__HOST": p2[P2_USER]["bytes"],
                "p2_user_tokens__HOST": p2[P2_USER]["tokens"],
                "p2_user_bytes_per_token__HOST": p2[P2_USER]["bpt"],
                "panel1_bias_flag": BIAS_NATIVE if cand.family == "native" else BIAS_BASELINE,
                "caveat": CAVEAT,
                **shas[cand.key],
            })
    inc = next(r for r in rows if (r["candidate"], r["rank"]) == (INCUMBENT_KEY, 128))
    for r in rows:
        for tag in ("p1_asst", "p2_asst", "p2_pooled"):
            bpt_key = f"{tag}_bytes_per_token__HOST"
            r[f"{tag}_bpt_gain_vs_native16K_pct__ANALYTIC"] = _pct(r[bpt_key], inc[bpt_key])
            r[f"{tag}_proxy_vs_incumbent_pct__PROXY"] = _pct(
                r[f"{tag}_bytes_per_s__PROXY"], inc[f"{tag}_bytes_per_s__PROXY"])
    for tag in ("p1_asst", "p2_asst", "p2_pooled"):
        values = [r[f"{tag}_bytes_per_s__PROXY"] for r in rows]
        for r, rk in zip(rows, competition_ranks(values)):
            r[f"{tag}_proxy_rank_of_{len(rows)}"] = rk
    for tag, key in (("p1_user", "p1_user_bytes_per_token__HOST"),
                     ("p2_user", "p2_user_bytes_per_token__HOST")):
        for r in rows:
            r[f"{tag}_bpt_gain_vs_native16K_pct__ANALYTIC"] = _pct(r[key], inc[key])
    return rows


def legacy_rank_stability(rows: list) -> dict:
    """ANALYTIC sensitivity: does using legacy (unpadded) Tick ms change any ordering?"""
    out = {}
    for tag in ("p1_asst", "p2_asst", "p2_pooled"):
        bpt = f"{tag}_bytes_per_token__HOST"
        legacy = [proxy_bps(r[bpt], r["legacy_tick_ms__SIM"]) for r in rows]
        out[tag] = competition_ranks(legacy) == [r[f"{tag}_proxy_rank_of_{len(rows)}"] for r in rows]
    return out


def user_rankings(rows: list) -> dict:
    """Tokenizer-level (rank independent) ordering by user bytes/token, kept separate."""
    one_rank = [r for r in rows if r["rank"] == 128]
    out = {}
    for tag in ("p1_user", "p2_user"):
        key = f"{tag}_bytes_per_token__HOST"
        ranks = competition_ranks([r[key] for r in one_rank])
        out[tag] = sorted(({"candidate": r["candidate"], "bytes_per_token__HOST": r[key], "rank": rk}
                           for r, rk in zip(one_rank, ranks)), key=lambda e: (e["rank"], e["candidate"]))
    return out


def ordering(rows: list, tag: str) -> list:
    n = len(rows)
    return [f"{r['candidate']}/r{r['rank']}" for r in
            sorted(rows, key=lambda r: (r[f"{tag}_proxy_rank_of_{n}"], r["candidate"], r["rank"]))]


# --------------------------------------------------------------------------- rendering

def render_tables(rows: list) -> str:
    n = len(rows)
    out = []

    def table(title, head, body):
        out.append(f"### {title}\n")
        out.append("| " + " | ".join(head) + " |")
        out.append("|" + "|".join("---:" if i >= 2 else "---" for i in range(len(head))) + "|")
        out.extend("| " + " | ".join(line) + " |" for line in body)
        out.append("")

    for tag, title, bpt_col in (
            ("p1_asst", f"Panel 1 (study-v2 dev split), assistant bytes/token, {LABEL}", "asst B/tok HOST"),
            ("p2_asst", f"Panel 2 (SCO-637 curriculum), reference = assistant analogue, {LABEL}", "asst B/tok HOST")):
        body = []
        for r in sorted(rows, key=lambda r: (r[f"{tag}_proxy_rank_of_{n}"], r["candidate"], r["rank"])):
            body.append([str(r[f"{tag}_proxy_rank_of_{n}"]), r["candidate"], str(r["rank"]),
                         f"{r['sim_ms_per_token__SIM']:.3f}",
                         f"{r[f'{tag}_bytes_per_token__HOST']:.6f}",
                         f"{r[f'{tag}_bytes_per_s__PROXY']:.3f}",
                         f"{r[f'{tag}_proxy_vs_incumbent_pct__PROXY']:+.2f}%",
                         f"{r[f'{tag}_bpt_gain_vs_native16K_pct__ANALYTIC']:+.2f}%",
                         f"{r['required_gain_vs_incumbent_pct__ANALYTIC']:+.3f}%"])
        table(title, ["Rank", "Candidate", "r", "SIM ms/token", bpt_col, "proxy B/s",
                      "proxy vs native16K/r128", "B/tok vs native16K", "Tick cost vs 16K/r128"], body)

    body = []
    for r in sorted(rows, key=lambda r: (r[f"p2_pooled_proxy_rank_of_{n}"], r["candidate"], r["rank"])):
        body.append([str(r[f"p2_pooled_proxy_rank_of_{n}"]), r["candidate"], str(r["rank"]),
                     f"{r['p2_pooled_bytes_per_token__HOST']:.6f}",
                     f"{r['p2_pooled_bytes_per_s__PROXY']:.3f}",
                     f"{r['p2_pooled_proxy_vs_incumbent_pct__PROXY']:+.2f}%"])
    table(f"Panel 2 pooled (prompt + reference), {LABEL}",
          ["Rank", "Candidate", "r", "pooled B/tok HOST", "proxy B/s", "proxy vs native16K/r128"], body)

    users = user_rankings(rows)
    p1u = {e["candidate"]: e for e in users["p1_user"]}
    p2u = {e["candidate"]: e for e in users["p2_user"]}
    body = [[c.key, f"{p1u[c.key]['bytes_per_token__HOST']:.6f}", str(p1u[c.key]["rank"]),
             f"{p2u[c.key]['bytes_per_token__HOST']:.6f}", str(p2u[c.key]["rank"])]
            for c in CANDIDATES]
    table("User-message bytes/token, reported separately (HOST; input side, not in the proxy)",
          ["Candidate", "P1 user B/tok", "P1 rank", "P2 prompt B/tok", "P2 rank"], body)
    return "\n".join(out)


# --------------------------------------------------------------------------- run

def compute(tick_csv=TICK_CSV) -> dict:
    """Verify every pin and every cross-check, then build rows. Writes nothing."""
    tick = load_tick(tick_csv)
    check_tick(tick)
    aggregate = read_pinned(AGGREGATE, PIN_AGGREGATE)
    panel2 = parse_panel2(read_pinned(PANEL2_RESULTS, PIN_PANEL2))
    panel1 = {c.key: parse_panel1(read_pinned(TOK_DIR / c.p1_file, c.p1_sha), c) for c in CANDIDATES}
    check_against_aggregate(aggregate, panel1)
    shas_by_cand = {c.key: {"source_sha256_tick_csv": EXPECTED_TICK_SHA,
                            "source_sha256_tokenizer_panel1_result": c.p1_sha,
                            "source_sha256_tokenizer_aggregate": PIN_AGGREGATE,
                            "source_sha256_tokenizer_panel2_results": PIN_PANEL2}
                    for c in CANDIDATES}
    rows = build_rows(tick, panel1, panel2, shas_by_cand)
    inputs = {"tick_csv": {"path": str(tick_csv), "sha256": EXPECTED_TICK_SHA},
              "tokenizer_aggregate": {"path": str(AGGREGATE), "sha256": PIN_AGGREGATE},
              "tokenizer_panel2_results": {"path": str(PANEL2_RESULTS), "sha256": PIN_PANEL2}}
    for cand in CANDIDATES:
        inputs[f"tokenizer_panel1_{cand.key}"] = {"path": str(TOK_DIR / cand.p1_file), "sha256": cand.p1_sha}
    return {"rows": rows, "inputs": inputs, "tick": tick}


def _write_new(path: Path, data: bytes) -> None:
    with open(path, "xb") as handle:
        handle.write(data)


def run(out: Path, tick_csv=TICK_CSV, include=()) -> dict:
    result = compute(tick_csv)               # every refusal happens before any write
    rows, tick = result["rows"], result["tick"]
    public = rows
    out.mkdir(parents=True, exist_ok=False)  # write-once
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(public[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(public)
    _write_new(out / "english_bps_proxy_v1.csv", buf.getvalue().encode("utf-8"))

    n = len(rows)
    doc = {
        "schema": SCHEMA, "label": LABEL,
        "formula": "proxy bytes/s = assistant bytes per token (HOST) / seconds per token (SIM)",
        "evidence_classes": {
            "SIM": "Tick padded ms/token, old dense G5/R2/F1344 shape; V24K/V32K and r192 extrapolated",
            "HOST": "token/byte counts from stored tokenizers on pinned panels",
            "ANALYTIC": "arithmetic on SIM/HOST numbers: break-even, percentages, ranks",
            "PROXY": f"{LABEL}: HOST bytes/token divided by SIM seconds/token; a planning proxy"},
        "inputs": result["inputs"],
        "anchor": {"candidate_arm": "V16384/r128", "padded_tick_ms__SIM": tick[ANCHOR].padded_ms,
                   "rounded_3dp": round(tick[ANCHOR].padded_ms, 3)},
        "break_even_pct__ANALYTIC": {
            f"V{v // 1024}K/r{r}": break_even_pct(tick, v, r) for v in VOCABS for r in RANKS},
        "decision_md_break_even_pct_3dp": {f"V{v // 1024}K/r{r}": want
                                           for (v, r), want in DECISION_BREAK_EVEN.items()},
        "rankings": {"p1_assistant": ordering(rows, "p1_asst"),
                     "p2_reference_assistant_analogue": ordering(rows, "p2_asst"),
                     "p2_pooled": ordering(rows, "p2_pooled")},
        "user_bytes_per_token_rankings__HOST": user_rankings(rows),
        "legacy_tick_rank_order_unchanged__ANALYTIC": legacy_rank_stability(rows),
        "panel_notes": {
            "panel_1": "study-v2 dev split: 444 assistant msgs/153,850 B, 439 user msgs/101,662 B; "
                       "biased toward native tokenizers (fit-corpus phrase overlap)",
            "panel_2": "SCO-637 curriculum, 75 admitted rows/11,451 B, authored, eval-only; "
                       "reference = assistant analogue, prompt = user analogue; "
                       "numbers exist for all seven tokenizers",
            "panel_1_bias": BIAS_NATIVE},
        "limits": [
            CAVEAT,
            "no trained quality: a rank or vocab ranking here is not a quality ranking",
            "r192 shares its twin's bytes/token, so by construction every r192 row ranks below "
            "its r128 twin; r192's case rests on trained quality, which this table cannot see",
            "V24K, V32K (vocab > 16384) and r192 are extrapolated Tick axes (SIM)",
            "memory fit is not in the table; the CSV's legacy additive margin column is the "
            "superseded optimistic screen (it omits V-buffer growth) and is deliberately not carried",
        ],
        "rows": public,
        "runtime": {"python": platform.python_version(), "script": str(HERE),
                    "script_sha256": sha256_file(HERE), "gpu_used": False, "network": False},
    }
    _write_new(out / "english_bps_proxy_v1.json",
               (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    _write_new(out / "english_bps_proxy_v1_tables.md", (render_tables(rows) + "\n").encode("utf-8"))
    for extra in include:
        _write_new(out / Path(extra).name, Path(extra).read_bytes())

    manifest = {"schema": SCHEMA + "-manifest", "label": LABEL,
                "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
                          for p in sorted(out.iterdir()) if p.is_file()},
                "script": {"path": str(HERE), "sha256": sha256_file(HERE)},
                "inputs": result["inputs"], "rows": n}
    _write_new(out / "SHA256_MANIFEST.json",
               (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return {"rows": rows, "manifest": manifest, "doc": doc}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="NEW output directory (write-once)")
    parser.add_argument("--tick-csv", type=Path, default=TICK_CSV)
    parser.add_argument("--include", type=Path, action="append", default=[],
                        help="extra file (e.g. a test log) to copy into --out and hash")
    args = parser.parse_args(argv)
    try:
        res = run(args.out, args.tick_csv, args.include)
    except PinError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except ConsistencyError as exc:
        print(f"INCONSISTENT: {exc}", file=sys.stderr)
        return 3
    print(render_tables(res["rows"]))
    print(json.dumps({"status": "COMPLETED", "label": LABEL, "out": str(args.out),
                      "rows": len(res["rows"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
