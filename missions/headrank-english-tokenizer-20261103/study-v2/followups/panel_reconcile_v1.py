#!/usr/bin/env python3
"""CPU-only, write-once reconciliation of the two identical-bytes tokenizer panels (SCO-827).

Panel 1 = study-v2 dev split (444 assistant messages, source strata). Panel 2 = SCO-637
Tensor64 UTF-8 curriculum panel (75 ABI-admitted rows, family strata). On panel 1 native16K
leads Lightning and Mellum16K; on panel 2 it trails both. This script explains the inversion
with numbers and tests the in-distribution-bias hypothesis (native tokenizers were fitted on
the study-v2 train split, which shares its corpus family with the panel 1 dev split).

Evidence classes. HOST: token and byte counts, coverage/overlap counts (CPU measurements of
stored tokenizers on pinned inputs). ANALYTIC: percentages, ratios, additive stratum
decompositions, seeded bootstrap intervals and rank correlations (arithmetic on HOST counts).
No GPU, no training or inference of models, no SC64, no network. Reuses the loading and
counting code of study.py (corpus, encode_text, WORD) and second_panel_v1.py (admission,
pins); neither file is edited.
"""
import argparse, collections, hashlib, importlib.util, json, math, os, platform, sys, time
sys.dont_write_bytecode = True
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "2")
from pathlib import Path
import numpy as np
import tokenizers
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

study = _load("sco513_study_v2_tokenizer_study", HERE.parent / "tokenizer" / "study.py")
sp = _load("sco637_second_panel_v1", HERE / "second_panel_v1.py")

SEED = 827
N_BOOT = 2000
CANDS = ("native16K", "Lightning", "Mellum")
SOURCE = "/Volumes/NVM/Tensor64-Private/working/training_panel/headrank_english_tokenizer_20261103_study_v2/source-inputs/plain_ascii_core_CANDIDATE_ONLY.jsonl"
AGGREGATE = str(HERE.parent / "tokenizer" / "aggregate_results.json")
# SCO-637 pooled values (SECOND_PANEL_v1.md section 3) and first-panel values (DECISION.md section 5).
SCO637_POOLED = {"native16K": 3.863360, "Lightning": 4.029205, "Mellum": 4.052017}
# Bootstrap stream ids (SeedSequence([seed, stream])): one independent stream per resampled panel.
STREAMS = {"panel1_assistant": 1, "panel2_pooled": 2, "panel1_user": 3, "panel2_reference": 4, "panel2_prompt": 5,
           "control_holdout": 10, "matched_panel1": 11, "matched_control": 12}
# Register grouping of the panel 2 families, assigned by family name (an analyst judgement, not a measurement).
P2_GROUPS = {"chat_generic": ("general_conversation",),
             "tensor64_technical": ("n64_hardware", "dma_memory", "rsp_kernels", "quant_training", "distillation_tokenizers", "engram_retrieval", "programming_systems"),
             "mixed_other": ("instruction_following", "longform_conversations", "numeric_symbols", "unicode_technical")}
PAIRS = (("native16K", "Mellum"), ("native16K", "Lightning"))
GRAM_N = 4

def sha(data): return hashlib.sha256(data).hexdigest()
def dump(path, obj): Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
def pct(a, b): return (a / b - 1.0) * 100.0 if b else None

# ---------------------------------------------------------------- tokenizers and units
def cand_specs(run01, mellum):
    run01 = Path(run01)
    return [("native16K", run01 / "english_ascii_16384_uncapped.tokenizer.json", sp.NATIVE_SHAS["english_ascii_16384_uncapped"], True),
            ("Lightning", run01 / "teacher_subset_16384.tokenizer.json", sp.LIGHTNING_SHA, False),
            ("Mellum", Path(mellum), sp.MELLUM_SHA, False)]

def load_tokenizers(run01=sp.RUN01, mellum=sp.MELLUM):
    toks, pins = {}, {}
    for name, path, expected, native in cand_specs(run01, mellum):
        data = sp.read_pin(path, expected)
        toks[name] = (Tokenizer.from_str(data.decode("utf-8")), native)
        pins[name] = {"path": str(path), "sha256": expected, "native": native, "vocab": toks[name][0].get_vocab_size()}
    return toks, pins

def encode_len(tok, native, text):
    """Token count under study.py's own encode_text (native candidates are fail-closed validated)."""
    ids = study.encode_text(tok, text, native)
    return len(ids), tok.decode(ids, skip_special_tokens=False) == text

def panel1_units(msgs, toks):
    """One unit per message: study.py counting (encode_text, bytes of the UTF-8 text)."""
    units, rt = [], dict.fromkeys(CANDS, 0)
    for r in msgs:
        u = {"id": r["id"], "stratum": r["source"], "bytes": len(r["text"].encode("utf-8")), "texts": [r["text"]], "tokens": {}}
        for c in CANDS:
            n, ok = encode_len(toks[c][0], toks[c][1], r["text"])
            u["tokens"][c] = n
            rt[c] += 0 if ok else 1
        units.append(u)
    return units, rt

def panel2_units(rows, toks):
    """One unit per admitted row. Prompt and reference are encoded separately (as in SCO-637);
    the pooled unit sums them. Returns (pooled, prompt, reference) unit lists and roundtrip failures."""
    pooled, prompt, reference, rt = [], [], [], dict.fromkeys(CANDS, 0)
    for r in rows:
        parts = {}
        for part in sp.PARTS:
            text = r[part]
            parts[part] = {"bytes": len(text.encode("utf-8")), "tokens": {}}
            for c in CANDS:
                n, ok = encode_len(toks[c][0], toks[c][1], text)
                parts[part]["tokens"][c] = n
                rt[c] += 0 if ok else 1
        p, f = parts["prompt"], parts["illustrative_reference"]
        pooled.append({"id": r["id"], "stratum": r["family"], "bytes": p["bytes"] + f["bytes"],
                       "texts": [r["prompt"], r["illustrative_reference"]],
                       "tokens": {c: p["tokens"][c] + f["tokens"][c] for c in CANDS}})
        prompt.append({"id": r["id"], "stratum": r["family"], "bytes": p["bytes"], "texts": [r["prompt"]], "tokens": dict(p["tokens"])})
        reference.append({"id": r["id"], "stratum": r["family"], "bytes": f["bytes"], "texts": [r["illustrative_reference"]], "tokens": dict(f["tokens"])})
    return pooled, prompt, reference, rt

# ---------------------------------------------------------------- pooled / stratum arithmetic
def summarize(units):
    """HOST counts and ANALYTIC bytes/token and percentage deltas for a list of units."""
    b = sum(u["bytes"] for u in units)
    t = {c: sum(u["tokens"][c] for u in units) for c in CANDS}
    bpt = {c: b / t[c] if t[c] else None for c in CANDS}
    return {"units": len(units), "bytes": b, "tokens": t, "bytes_per_token": bpt, "delta_pct": delta_block(bpt)}

def delta_block(bpt):
    n, l, m = bpt["native16K"], bpt["Lightning"], bpt["Mellum"]
    return {"native16K_over_Mellum_pct": pct(n, m), "native16K_over_Lightning_pct": pct(n, l),
            "Mellum_over_native16K_pct": pct(m, n), "Lightning_over_native16K_pct": pct(l, n)}

def by_stratum(units):
    """Per-stratum bytes/token plus an exact additive decomposition. Every candidate encodes the same
    bytes, so native-over-X pooled = (sum T_X - sum T_native) / sum T_native, and stratum s contributes
    (T_X,s - T_native,s) / sum T_native percentage points (they sum to the pooled delta)."""
    total = summarize(units)
    groups = collections.defaultdict(list)
    for u in units: groups[u["stratum"]].append(u)
    tn = total["tokens"]["native16K"]
    rows = []
    for s in sorted(groups):
        sm = summarize(groups[s])
        rows.append({"stratum": s, "units": sm["units"], "bytes": sm["bytes"], "byte_share": sm["bytes"] / total["bytes"],
                     "tokens": sm["tokens"], "bytes_per_token": sm["bytes_per_token"],
                     "native16K_over_Mellum_pct": sm["delta_pct"]["native16K_over_Mellum_pct"],
                     "native16K_over_Lightning_pct": sm["delta_pct"]["native16K_over_Lightning_pct"],
                     "contribution_pp_vs_Mellum": (sm["tokens"]["Mellum"] - sm["tokens"]["native16K"]) / tn * 100.0,
                     "contribution_pp_vs_Lightning": (sm["tokens"]["Lightning"] - sm["tokens"]["native16K"]) / tn * 100.0})
    chk = {"vs_Mellum": abs(sum(r["contribution_pp_vs_Mellum"] for r in rows) - total["delta_pct"]["native16K_over_Mellum_pct"]),
           "vs_Lightning": abs(sum(r["contribution_pp_vs_Lightning"] for r in rows) - total["delta_pct"]["native16K_over_Lightning_pct"])}
    if max(chk.values()) > 1e-9: raise ValueError("stratum decomposition does not sum to pooled delta: " + json.dumps(chk))
    return {"evidence": "HOST counts; ANALYTIC deltas and contributions", "strata": rows, "decomposition_residual_pp": chk}

# ---------------------------------------------------------------- seeded row bootstrap
def bootstrap(units, n_boot=N_BOOT, seed=SEED, stream=0, pairs=PAIRS):
    """Row bootstrap: resample units with replacement n_boot times (np.random.default_rng on
    SeedSequence([seed, stream])), recompute pooled bytes/token per candidate, and report the percentile 95% CI
    of the native-vs-X delta. Deterministic for a fixed (units, n_boot, seed, stream) on a fixed numpy."""
    n = len(units)
    b = np.array([u["bytes"] for u in units], dtype=np.int64)
    t = {c: np.array([u["tokens"][c] for u in units], dtype=np.int64) for c in CANDS}
    rng = np.random.default_rng(np.random.SeedSequence([seed, stream]))
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = b[idx].sum(axis=1).astype(np.float64)
    bpt = {c: bs / t[c][idx].sum(axis=1) for c in CANDS}
    point = summarize(units)["bytes_per_token"]
    out, samples = {}, {}
    for a, x in pairs:
        ratio = bpt[a] / bpt[x]
        lo, hi = np.percentile(ratio, [2.5, 97.5])
        pr = point[a] / point[x]
        out[a + "_vs_" + x] = {
            "ratio_point": pr, "ratio_ci95": [float(lo), float(hi)],
            "delta_pct_point": (pr - 1.0) * 100.0, "delta_pct_ci95": [float((lo - 1.0) * 100.0), float((hi - 1.0) * 100.0)],
            "delta_pct_boot_mean": float((ratio.mean() - 1.0) * 100.0), "delta_pct_boot_sd": float(ratio.std(ddof=1) * 100.0),
            "share_resamples_native_ahead": float((ratio > 1.0).mean())}
        samples[a + "_vs_" + x] = (ratio - 1.0) * 100.0
    meta = {"evidence": "ANALYTIC (seeded resampling of HOST counts)", "units": n, "n_boot": n_boot, "seed": seed, "stream": stream,
            "rng": "numpy.random.default_rng(SeedSequence([seed, stream])).integers(0, n, (n_boot, n))",
            "ci": "percentile 2.5/97.5 of the native16K/X bytes-per-token ratio", "numpy": np.__version__}
    return dict(meta, pairs=out), samples

def panel_gap(s1, s2, key="native16K_vs_Mellum"):
    """Difference between the two panels' bootstrap deltas (independent streams, paired by resample index)."""
    d = s1[key] - s2[key]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"evidence": "ANALYTIC", "key": key, "gap_pct_points_point_estimate": None, "gap_pct_points_boot_mean": float(d.mean()),
            "gap_ci95": [float(lo), float(hi)], "share_resamples_panel1_above_panel2": float((d > 0).mean())}

# ---------------------------------------------------------------- overlap with the native fit corpus
def gram_array(texts, n=GRAM_N):
    """uint32-packed byte n-grams of the UTF-8 texts; grams never cross a text boundary (NUL joiner,
    NUL is outside the ABI byte set so it never occurs in a text)."""
    enc = [t.encode("utf-8") for t in texts]
    if any(b"\x00" in e for e in enc): raise ValueError("NUL byte inside a text")
    a = np.frombuffer(b"\x00".join(enc), dtype=np.uint8)
    if a.size < n: return np.empty(0, dtype=np.uint32)
    k = a.size - n + 1
    g = np.zeros(k, dtype=np.uint32)
    ok = np.ones(k, dtype=bool)
    for j in range(n):
        s = a[j:j + k]
        g = (g << np.uint32(8)) | s.astype(np.uint32)
        ok &= s != 0
    return g[ok]

class FitIndex:
    """Word types (lowercased study.WORD matches, as in study.word_tail) and unique byte 4-grams of the fit texts."""
    def __init__(self, texts):
        words = collections.Counter()
        for t in texts: words.update(w.lower() for w in study.WORD.findall(t))
        self.words = words  # lowercased word type -> count in the fit corpus
        self.grams = np.unique(gram_array(texts))
        self.texts = len(texts)
        self.bytes = sum(len(t.encode("utf-8")) for t in texts)

    def has_grams(self, g):
        if g.size == 0 or self.grams.size == 0: return np.zeros(g.size, dtype=bool)
        pos = np.searchsorted(self.grams, g)
        pos[pos == self.grams.size] = self.grams.size - 1
        return self.grams[pos] == g

def coverage(texts, fit):
    """HOST counts: share of word types / word occurrences / 4-gram types / 4-gram occurrences found in the fit index."""
    words = [w.lower() for t in texts for w in study.WORD.findall(t)]
    types = set(words)
    g = gram_array(texts)
    gin = fit.has_grams(g)
    gt = np.unique(g)
    gtin = fit.has_grams(gt)
    def share(a, b): return a / b if b else None
    fc = [fit.words.get(w, 0) for w in words]
    return {"word_occurrences": len(words),
            "word_occurrence_unseen_share": share(sum(c == 0 for c in fc), len(fc)),
            "word_occurrence_fit_count_1_to_5_share": share(sum(0 < c <= 5 for c in fc), len(fc)),
            "word_occurrence_fit_count_gt5_share": share(sum(c > 5 for c in fc), len(fc)), "word_occurrence_in_fit": sum(w in fit.words for w in words),
            "word_types": len(types), "word_types_in_fit": sum(w in fit.words for w in types),
            "gram_occurrences": int(g.size), "gram_occurrences_in_fit": int(gin.sum()),
            "gram_types": int(gt.size), "gram_types_in_fit": int(gtin.sum()),
            "word_occurrence_share": share(sum(w in fit.words for w in words), len(words)),
            "word_type_share": share(sum(w in fit.words for w in types), len(types)),
            "gram_occurrence_share": share(int(gin.sum()), int(g.size)),
            "gram_type_share": share(int(gtin.sum()), int(gt.size))}

SHARE_KEYS = ("word_type_share", "word_occurrence_share", "gram_type_share", "gram_occurrence_share")

class PhraseIndex:
    """Word n-gram index (lowercased study.WORD matches) of the fit texts. n-grams never cross a text boundary.
    Phrase-level proximity probe: native16K has no pre-tokenizer, so its multiword merges are phrase memory that
    word types and byte 4-grams cannot see. Word ids are packed into int64 keys; the id v-1 is an 'unseen' sentinel
    that never occurs in a fit key, so any n-gram holding an unseen word is a miss."""
    def __init__(self, texts, orders=(2, 3)):
        seqs = [[w.lower() for w in study.WORD.findall(t)] for t in texts]
        self.vocab = {w: i for i, w in enumerate(sorted({w for q in seqs for w in q}))}
        self.v = len(self.vocab) + 1
        self.orders = tuple(orders)
        self.keys = {n: np.unique(self._keys(seqs, n)) for n in self.orders}

    def _keys(self, seqs, n):
        parts = []
        for q in seqs:
            if len(q) < n: continue
            ids = np.fromiter((self.vocab.get(w, self.v - 1) for w in q), dtype=np.int64, count=len(q))
            m = len(ids) - n + 1
            k = np.zeros(m, dtype=np.int64)
            for j in range(n): k = k * self.v + ids[j:j + m]
            parts.append(k)
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

    def coverage(self, texts):
        seqs = [[w.lower() for w in study.WORD.findall(t)] for t in texts]
        out = {}
        for n in self.orders:
            q, fk = self._keys(seqs, n), self.keys[n]
            if q.size and fk.size:
                pos = np.searchsorted(fk, q); pos[pos == fk.size] = fk.size - 1
                hit = int((fk[pos] == q).sum())
            else:
                hit = 0
            out["word_%dgram_occurrences" % n] = int(q.size)
            out["word_%dgram_occurrences_in_fit" % n] = hit
            out["word_%dgram_occurrence_share" % n] = hit / q.size if q.size else None
        return out

def matched_draws(unit_texts, target_bytes, fit, n_draws, rng):
    """Size-matched coverage: draw whole units in a seeded random order until >= target_bytes, n_draws times.
    Type shares depend on sample size, so this makes the large panel 1 comparable to the 11.5 KB panel 2."""
    sizes = [sum(len(t.encode("utf-8")) for t in ts) for ts in unit_texts]
    acc = {k: [] for k in SHARE_KEYS}
    for _ in range(n_draws):
        take, tot = [], 0
        for i in rng.permutation(len(unit_texts)):
            take.append(i); tot += sizes[i]
            if tot >= target_bytes: break
        cov = coverage([t for i in take for t in unit_texts[i]], fit)
        for k in SHARE_KEYS: acc[k].append(cov[k])
    return {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for k, v in acc.items()} | {"draws": n_draws, "target_bytes": target_bytes}

def unit_coverage(units, fit):
    """Per-unit 4-gram and word occurrence coverage (used for the dose-response bins)."""
    out = []
    for u in units:
        g = gram_array(u["texts"]); gin = fit.has_grams(g)
        words = [w.lower() for t in u["texts"] for w in study.WORD.findall(t)]
        out.append({"gram_cov": float(gin.mean()) if g.size else None,
                    "word_cov": sum(w in fit.words for w in words) / len(words) if words else None})
    return out

WORD_BUCKETS = ("unseen", "fit_count_1_to_5", "fit_count_gt5")  # study.word_tail buckets, counted on the native fit corpus

def word_bucket(count):
    return WORD_BUCKETS[0] if count == 0 else WORD_BUCKETS[1] if count <= 5 else WORD_BUCKETS[2]

def word_tail(panels, toks, fit):
    """HOST: isolated-word encodes (study.word_tail convention, case preserved) bucketed by the word's lowercase count in the
    native fit corpus. mean_pieces is the mean isolated tokens per word occurrence. Also an ANALYTIC direct standardisation:
    panel 2's per-bucket means re-weighted to panel 1's bucket mix, to test whether panel 2's lexical mix alone flips the sign."""
    cache = {c: {} for c in CANDS}
    out = {}
    for name, units in panels.items():
        words = [w for u in units for t in u["texts"] for w in study.WORD.findall(t)]
        acc = {b: {"occurrences": 0, "pieces": dict.fromkeys(CANDS, 0)} for b in WORD_BUCKETS}
        for w in words:
            b = word_bucket(fit.words.get(w.lower(), 0))
            acc[b]["occurrences"] += 1
            for c in CANDS:
                if w not in cache[c]: cache[c][w] = len(study.encode_text(toks[c][0], w, toks[c][1]))
                acc[b]["pieces"][c] += cache[c][w]
        n = len(words)
        out[name] = {"word_occurrences": n, "buckets": {}}
        for b in WORD_BUCKETS:
            o, pc = acc[b]["occurrences"], acc[b]["pieces"]
            out[name]["buckets"][b] = {"occurrences": o, "share": o / n if n else None,
                                       "mean_pieces": {c: pc[c] / o if o else None for c in CANDS},
                                       "native16K_over_Mellum_pct_by_pieces": pct(pc["Mellum"], pc["native16K"]) if o else None,
                                       "native16K_over_Lightning_pct_by_pieces": pct(pc["Lightning"], pc["native16K"]) if o else None}
        tot = {c: sum(acc[b]["pieces"][c] for b in WORD_BUCKETS) for c in CANDS}
        out[name]["mean_pieces_all"] = {c: tot[c] / n for c in CANDS}
        out[name]["native16K_over_Mellum_pct_by_pieces"] = pct(tot["Mellum"], tot["native16K"])
        out[name]["native16K_over_Lightning_pct_by_pieces"] = pct(tot["Lightning"], tot["native16K"])
    if "panel1_assistant" in out and "panel2_pooled" in out:
        sh = {b: out["panel1_assistant"]["buckets"][b]["share"] for b in WORD_BUCKETS}
        std = {c: sum(sh[b] * out["panel2_pooled"]["buckets"][b]["mean_pieces"][c] for b in WORD_BUCKETS
                      if out["panel2_pooled"]["buckets"][b]["occurrences"]) for c in CANDS}
        out["panel2_standardised_to_panel1_bucket_mix"] = {"weights": sh, "mean_pieces": std,
            "native16K_over_Mellum_pct_by_pieces": pct(std["Mellum"], std["native16K"]),
            "native16K_over_Lightning_pct_by_pieces": pct(std["Lightning"], std["native16K"])}
    return {"evidence": "HOST counts; ANALYTIC means, deltas and standardisation", "panels": out}

def is_multiword(span):
    """A token whose source span, after trimming leading/trailing whitespace, still contains whitespace (spans a word boundary)."""
    core = span.strip()
    return any(ch.isspace() for ch in core)

def span_profile(groups, toks):
    """HOST: share of tokens (and of bytes) whose source span crosses a word boundary, per candidate and text group.
    Mechanism probe: native16K has no pre-tokenizer, so it can merge across spaces; the others cannot.
    groups: name -> list of texts. Token counts equal the pooled encode_text counts (asserted by the tests)."""
    out = {}
    for gname, texts in groups.items():
        out[gname] = {}
        for c in CANDS:
            tok, native = toks[c]
            n = mw = bmw = b = 0
            for text in texts:
                if native: study.validate_text(text)
                for a, e in tok.encode(text, add_special_tokens=False).offsets:
                    s = text[a:e]; n += 1; b += len(s)
                    if is_multiword(s): mw += 1; bmw += len(s)
            out[gname][c] = {"tokens": n, "multiword_tokens": mw, "multiword_token_share": mw / n if n else None,
                             "span_bytes": b, "multiword_span_bytes": bmw, "multiword_byte_share": bmw / b if b else None}
    return {"evidence": "HOST counts; ANALYTIC shares", "groups": out}

def rank_avg(x):
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]: j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r

def spearman(x, y):
    if len(x) < 3: return None
    rx, ry = rank_avg(x), rank_avg(y)
    if rx.std() == 0 or ry.std() == 0: return None
    return float(np.corrcoef(rx, ry)[0, 1])

def dose_bins(units_cov, edges, n_boot=N_BOOT, seed=SEED, key="gram_cov", stream_base=30):
    """Group units of both panels into coverage bins (fixed 4-gram occurrence-coverage edges) and report pooled
    native-vs-X deltas per panel and bin: the dose-response test of the in-distribution hypothesis."""
    out = []
    bounds = [-math.inf] + list(edges) + [math.inf]
    for bi, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        row = {key + "_lo": None if lo == -math.inf else lo, key + "_hi": None if hi == math.inf else hi, "panels": {}}
        for pi, panel in enumerate(sorted({p for p, _, _ in units_cov})):
            us = [u for p, u, c in units_cov if p == panel and c[key] is not None and lo <= c[key] < hi]
            if us:
                sm = summarize(us)
                bs, _ = bootstrap(us, n_boot, seed, stream_base + 2 * bi + pi)
                row["panels"][panel] = {"units": sm["units"], "bytes": sm["bytes"], "bytes_per_token": sm["bytes_per_token"],
                                        "native16K_over_Mellum_pct": sm["delta_pct"]["native16K_over_Mellum_pct"],
                                        "native16K_over_Mellum_ci95_pct": bs["pairs"]["native16K_vs_Mellum"]["delta_pct_ci95"],
                                        "native16K_over_Lightning_pct": sm["delta_pct"]["native16K_over_Lightning_pct"]}
        out.append(row)
    return out

# ---------------------------------------------------------------- stages
def load_inputs(source=SOURCE, panel=sp.PANEL, abi=sp.ABI):
    src = sp.read_pin(source, study.SOURCE_SHA)
    tr, dev, users, boundary = study.corpus(src)
    pbytes = sp.read_pin(panel, sp.PANEL_SHA)
    rows = [json.loads(l) for l in pbytes.decode("utf-8").splitlines() if l.strip()]
    _, allowed, controls = sp.load_abi(abi)
    included, rejected = sp.admit_rows(rows, allowed, controls)
    return {"train": tr, "dev": dev, "users": users, "boundary": boundary, "panel_rows": rows, "included": included,
            "rejected": rejected, "source_sha256": study.SOURCE_SHA, "panel_sha256": sp.PANEL_SHA}

def measure_panels(inp, toks, n_boot=N_BOOT, seed=SEED):
    """Light stage: pooled, stratum and bootstrap results for panel 1 (assistant, plus user as a supplement) and panel 2."""
    u1, rt1 = panel1_units(inp["dev"], toks)
    uu, rtu = panel1_units(inp["users"], toks)
    p2, p2p, p2r, rt2 = panel2_units(inp["included"], toks)
    res = {"units": {"panel1_assistant": u1, "panel1_user": uu, "panel2_pooled": p2, "panel2_prompt": p2p, "panel2_reference": p2r},
           "roundtrip_failures": {"panel1_assistant": rt1, "panel1_user": rtu, "panel2": rt2}}
    res["pooled"] = {k: summarize(v) for k, v in res["units"].items()}
    res["by_stratum"] = {k: by_stratum(v) for k, v in res["units"].items()}
    res["bootstrap"], samples = {}, {}
    for k, v in res["units"].items():
        res["bootstrap"][k], samples[k] = bootstrap(v, n_boot, seed, STREAMS[k])
    res["panel2_groups"] = panel2_groups(res["units"]["panel2_pooled"], n_boot, seed)
    res["panel_gap"] = {pair: panel_gap(samples["panel1_assistant"], samples["panel2_pooled"], pair) for pair in samples["panel1_assistant"]}
    for pair, g in res["panel_gap"].items():
        g["gap_pct_points_point_estimate"] = (res["pooled"]["panel1_assistant"]["bytes_per_token"][pair.split("_vs_")[0]] / res["pooled"]["panel1_assistant"]["bytes_per_token"][pair.split("_vs_")[1]]
                                               - res["pooled"]["panel2_pooled"]["bytes_per_token"][pair.split("_vs_")[0]] / res["pooled"]["panel2_pooled"]["bytes_per_token"][pair.split("_vs_")[1]]) * 100.0
    return res

def panel2_groups(units, n_boot=N_BOOT, seed=SEED):
    """Pooled panel 2 results by register group, with a bootstrap CI each (streams 6..8)."""
    members = {f: g for g, fams in P2_GROUPS.items() for f in fams}
    missing = sorted({u["stratum"] for u in units} - set(members))
    if missing: raise ValueError("families without a group: " + json.dumps(missing))
    out = {}
    for i, g in enumerate(sorted(P2_GROUPS)):
        us = [u for u in units if members[u["stratum"]] == g]
        sm = summarize(us)
        bs, _ = bootstrap(us, n_boot, seed, 6 + i)
        out[g] = dict(sm, families=list(P2_GROUPS[g]), byte_share=sm["bytes"] / sum(u["bytes"] for u in units),
                      bootstrap=bs["pairs"])
    return {"evidence": "HOST counts; ANALYTIC deltas and bootstrap", "groups": out}

def train_insample(inp, toks):
    """HOST: encode the native fit corpus itself (train assistant messages). In-sample for native16K only;
    brackets how much of native's lead is memorised fit-corpus structure."""
    units, rt = panel1_units(inp["train"], toks)
    return {"pooled": summarize(units), "by_stratum": by_stratum(units), "roundtrip_failures": rt}

def control_split(inp, target_bytes, seed=SEED):
    """Seeded held-out slice of the train messages (>= target_bytes): the in-distribution control for the overlap tables."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, STREAMS["control_holdout"]]))
    held, hb = [], 0
    for i in rng.permutation(len(inp["train"])):
        held.append(int(i)); hb += len(inp["train"][i]["text"].encode("utf-8"))
        if hb >= target_bytes: break
    return held, hb

def overlap_block(inp, units, n_draws=200, seed=SEED):
    """Overlap of each panel with the native fit corpus (train assistant messages), plus a held-out-from-train control."""
    fit_texts = [r["text"] for r in inp["train"]]
    fit = FitIndex(fit_texts)
    p1 = [u["texts"] for u in units["panel1_assistant"]]
    pu = [u["texts"] for u in units["panel1_user"]]
    p2 = [u["texts"] for u in units["panel2_pooled"]]
    flat = lambda ts: [t for x in ts for t in x]
    panel_bytes = {k: sum(u["bytes"] for u in units[k]) for k in ("panel1_assistant", "panel1_user", "panel2_pooled")}
    res = {"evidence": "HOST (counts); shares are ANALYTIC ratios of the counts",
           "fit_corpus": {"messages": fit.texts, "bytes": fit.bytes, "word_types": len(fit.words), "gram_types": int(fit.grams.size),
                          "definition": "train assistant messages of smol-magpie-ultra-short and smol-contraints (study.py corpus(): exactly the texts the native tokenizers were fitted on)",
                          "word_definition": "lowercased study.WORD matches (as study.word_tail)", "gram_definition": "byte 4-grams inside a message/part (no boundary crossing)"},
           "panels_full": {"panel1_assistant": coverage(flat(p1), fit), "panel1_user": coverage(flat(pu), fit), "panel2_pooled": coverage(flat(p2), fit)}}
    # held-out-from-train control: a seeded train subset as large as the panel 1 dev split, scored against the rest of train.
    held, hb = control_split(inp, panel_bytes["panel1_assistant"], seed)
    held_set = set(held)
    rest = FitIndex([inp["train"][i]["text"] for i in range(len(inp["train"])) if i not in held_set])
    held_texts = [inp["train"][i]["text"] for i in held]
    res["control_holdout_from_train"] = {"messages": len(held), "bytes": hb, "fit_messages": rest.texts, "fit_bytes": rest.bytes,
                                         "coverage": coverage(held_texts, rest),
                                         "note": "held-out slice of the fit corpus scored against the remaining train text: the in-distribution ceiling for a panel of this size"}
    # size-matched comparison: panel 1 and the control restricted to panel 2's byte count.
    t2 = panel_bytes["panel2_pooled"]
    res["size_matched_to_panel2_bytes"] = {
        "target_bytes": t2,
        "panel1_assistant": matched_draws(p1, t2, fit, n_draws, np.random.default_rng(np.random.SeedSequence([seed, STREAMS["matched_panel1"]]))),
        "control_holdout_from_train": matched_draws([[inp["train"][i]["text"]] for i in held], t2, rest, n_draws,
                                                    np.random.default_rng(np.random.SeedSequence([seed, STREAMS["matched_control"]]))),
        "panel2_pooled": {k: res["panels_full"]["panel2_pooled"][k] for k in SHARE_KEYS}}
    # per-stratum coverage and per-unit coverage for the dose-response analysis.
    res["by_stratum_coverage"] = {}
    for panel in ("panel1_assistant", "panel2_pooled"):
        groups = collections.defaultdict(list)
        for u in units[panel]: groups[u["stratum"]].append(u)
        res["by_stratum_coverage"][panel] = {s: coverage(flat(u["texts"] for u in us), fit) for s, us in sorted(groups.items())}
    cov = {"panel1_assistant": unit_coverage(units["panel1_assistant"], fit), "panel2_pooled": unit_coverage(units["panel2_pooled"], fit)}
    return res, fit, cov

LENGTH_BANDS = ((0, 150), (150, 300), (300, None))   # unit bytes; fixed a priori around panel 2's median (152) and max (260)

def length_by_coverage(ucov, cut, n_boot=N_BOOT, seed=SEED):
    """Length-confound control. Low-phrase-coverage units are short in both panels, so split each panel by unit byte length
    and by the low/high coverage cut (the first quartile edge of the pooled units); native-vs-X deltas per cell with bootstrap CIs."""
    cells, k = [], 0
    for panel in ("panel1_assistant", "panel2_pooled"):
        for lo, hi in LENGTH_BANDS:
            for side, test in (("low", lambda c: c < cut), ("high", lambda c: c >= cut)):
                us = [u for q, u, c in ucov if q == panel and c["phrase3_cov"] is not None and u["bytes"] >= lo and (hi is None or u["bytes"] < hi) and test(c["phrase3_cov"])]
                cell = {"panel": panel, "unit_bytes_lo": lo, "unit_bytes_hi": hi, "coverage_side": side, "units": len(us)}
                if us:
                    sm = summarize(us)
                    bs, _ = bootstrap(us, n_boot, seed, 70 + k)
                    cell.update(bytes=sm["bytes"], native16K_over_Mellum_pct=sm["delta_pct"]["native16K_over_Mellum_pct"],
                                native16K_over_Mellum_ci95_pct=bs["pairs"]["native16K_vs_Mellum"]["delta_pct_ci95"],
                                native16K_over_Lightning_pct=sm["delta_pct"]["native16K_over_Lightning_pct"])
                cells.append(cell); k += 1
    return {"evidence": "HOST counts; ANALYTIC deltas and bootstrap", "coverage_cut_word_3gram": cut, "cells": cells}

def phrase_block(inp, units, by_stratum_tables, n_boot=N_BOOT, seed=SEED):
    """HOST: word 2-gram / 3-gram occurrence coverage against the native fit corpus, per panel, per stratum, and for the
    held-out-from-train control; ANALYTIC Spearman between a stratum's phrase coverage and its native-vs-Mellum delta."""
    flat = lambda ts: [t for x in ts for t in x]
    fit = PhraseIndex([r["text"] for r in inp["train"]])
    res = {"evidence": "HOST counts; ANALYTIC shares and rank correlations",
           "fit_word_vocab": len(fit.vocab), "fit_distinct_ngrams": {str(n): int(fit.keys[n].size) for n in fit.orders},
           "panels": {k: fit.coverage(flat(u["texts"] for u in units[k])) for k in ("panel1_assistant", "panel1_user", "panel2_pooled")}}
    pbytes = sum(u["bytes"] for u in units["panel1_assistant"])
    held, _ = control_split(inp, pbytes, seed)
    hs = set(held)
    rest = PhraseIndex([inp["train"][i]["text"] for i in range(len(inp["train"])) if i not in hs])
    res["control_holdout_from_train"] = rest.coverage([inp["train"][i]["text"] for i in held])
    pts = []
    for panel in ("panel1_assistant", "panel2_pooled"):
        groups = collections.defaultdict(list)
        for u in units[panel]: groups[u["stratum"]].append(u)
        for row in by_stratum_tables[panel]["strata"]:
            c = fit.coverage(flat(u["texts"] for u in groups[row["stratum"]]))
            pts.append({"panel": panel, "stratum": row["stratum"], "units": row["units"], "bytes": row["bytes"],
                        "word_2gram_occurrence_share": c["word_2gram_occurrence_share"],
                        "word_3gram_occurrence_share": c["word_3gram_occurrence_share"],
                        "native16K_over_Mellum_pct": row["native16K_over_Mellum_pct"]})
    res["stratum_points"] = pts
    # unit-level dose-response on word 3-gram coverage (same rule as the 4-gram bins: pooled-unit quartiles)
    ucov = [(panel, u, {"phrase3_cov": fit.coverage(u["texts"])["word_3gram_occurrence_share"]}) for panel in ("panel1_assistant", "panel2_pooled") for u in units[panel]]
    vals = [c["phrase3_cov"] for _, _, c in ucov if c["phrase3_cov"] is not None]
    edges = sorted({float(x) for x in np.quantile(vals, [0.25, 0.5, 0.75])})
    bins = dose_bins(ucov, edges, n_boot, seed, key="phrase3_cov", stream_base=50)
    res["dose_bins_word_3gram"] = {"edge_rule": "quartiles of per-unit word 3-gram occurrence coverage over the pooled units of both panels (unweighted); units with fewer than 3 words excluded",
                                   "edges": edges, "units_without_3grams": {p: sum(c["phrase3_cov"] is None for q, _, c in ucov if q == p) for p in ("panel1_assistant", "panel2_pooled")},
                                   "bins": bins,
                                   "standardised": {"panel2_at_panel1_mix": standardise_by_bins(bins, "panel1_assistant", "panel2_pooled"),
                                                    "panel1_at_panel2_mix": standardise_by_bins(bins, "panel2_pooled", "panel1_assistant")}}
    res["length_by_coverage"] = length_by_coverage(ucov, edges[0], n_boot, seed)
    def corr(sel, key): return spearman([p[key] for p in sel], [p["native16K_over_Mellum_pct"] for p in sel])
    p2 = [p for p in pts if p["panel"] == "panel2_pooled"]
    res["spearman_native_over_Mellum_vs_phrase_coverage"] = {
        "both_panels_strata": {"n": len(pts), "word_2gram": corr(pts, "word_2gram_occurrence_share"), "word_3gram": corr(pts, "word_3gram_occurrence_share")},
        "panel2_families_all": {"n": len(p2), "word_2gram": corr(p2, "word_2gram_occurrence_share"), "word_3gram": corr(p2, "word_3gram_occurrence_share")}}
    return res

def standardise_by_bins(bins, source, target):
    """ANALYTIC direct standardisation: panel `target`'s per-bin tokens-per-byte re-weighted by panel `source`'s per-bin byte mix
    (bins where both panels have units). Answers: how much of the native-vs-X delta does the coverage mix alone move?"""
    use = [b for b in bins if source in b["panels"] and target in b["panels"]]
    wsum = sum(b["panels"][source]["bytes"] for b in use)
    w = [b["panels"][source]["bytes"] / wsum for b in use]
    tpb = {c: sum(wi / b["panels"][target]["bytes_per_token"][c] for wi, b in zip(w, use)) for c in CANDS}   # tokens per byte
    bpt = {c: 1.0 / tpb[c] for c in CANDS}
    return {"weights_from": source, "applied_to": target, "bins_used": len(use), "weights": w, "bytes_per_token": bpt,
            "delta_pct": delta_block(bpt)}

def dose_response(units, cov, overlap, by_stratum_tables, n_boot=N_BOOT, seed=SEED):
    allc = [c["gram_cov"] for p in cov for c in cov[p] if c["gram_cov"] is not None]
    edges = [float(x) for x in np.quantile(allc, [0.25, 0.5, 0.75])]
    ucov = [(p, u, c) for p in cov for u, c in zip(units[p], cov[p])]
    res = {"evidence": "HOST counts; ANALYTIC deltas and correlations",
           "bin_edges_gram_occurrence_coverage": edges, "edge_rule": "quartiles of per-unit 4-gram occurrence coverage over the pooled units of both panels (unweighted)",
           "bins": dose_bins(ucov, edges, n_boot, seed)}
    res["standardised"] = {
        "panel2_at_panel1_coverage_mix": standardise_by_bins(res["bins"], "panel1_assistant", "panel2_pooled"),
        "panel1_at_panel2_coverage_mix": standardise_by_bins(res["bins"], "panel2_pooled", "panel1_assistant")}
    pts = []
    for panel in ("panel1_assistant", "panel2_pooled"):
        sc = overlap["by_stratum_coverage"][panel]
        for row in by_stratum_tables[panel]["strata"]:
            pts.append({"panel": panel, "stratum": row["stratum"], "units": row["units"], "bytes": row["bytes"],
                        "gram_occurrence_share": sc[row["stratum"]]["gram_occurrence_share"],
                        "word_occurrence_share": sc[row["stratum"]]["word_occurrence_share"],
                        "native16K_over_Mellum_pct": row["native16K_over_Mellum_pct"]})
    res["stratum_points"] = pts
    def corr(sel, key):
        return spearman([p[key] for p in sel], [p["native16K_over_Mellum_pct"] for p in sel])
    p2 = [p for p in pts if p["panel"] == "panel2_pooled"]
    p2big = [p for p in p2 if p["units"] >= 3]
    res["spearman_native_over_Mellum_vs_coverage"] = {
        "panel2_families_all": {"n": len(p2), "gram": corr(p2, "gram_occurrence_share"), "word": corr(p2, "word_occurrence_share")},
        "panel2_families_ge3_units": {"n": len(p2big), "gram": corr(p2big, "gram_occurrence_share"), "word": corr(p2big, "word_occurrence_share")},
        "both_panels_strata": {"n": len(pts), "gram": corr(pts, "gram_occurrence_share"), "word": corr(pts, "word_occurrence_share")}}
    return res

def reproduction(inp, meas, aggregate_path=AGGREGATE):
    """Compare against SCO-637 (6 decimals) and aggregate_results.json (full precision)."""
    agg = json.loads(Path(aggregate_path).read_text(encoding="utf-8"))
    byname = {r["name"]: r for r in agg["results"]}
    key = {"native16K": "english_ascii_16384_uncapped", "Lightning": "teacher_subset_16384", "Mellum": "mellum_selected_16384"}
    p1, pu = meas["pooled"]["panel1_assistant"], meas["pooled"]["panel1_user"]
    out = {"sco637_pooled_bytes_per_token": {}, "first_panel": {}}
    for c in CANDS:
        got = meas["pooled"]["panel2_pooled"]["bytes_per_token"][c]
        out["sco637_pooled_bytes_per_token"][c] = {"expected_6dp": SCO637_POOLED[c], "got": got, "match_6dp": round(got, 6) == SCO637_POOLED[c]}
        a = byname[key[c]]
        out["first_panel"][c] = {
            "aggregate_assistant_bpt": a["dev_assistant"]["bytes_per_token"], "got_assistant_bpt": p1["bytes_per_token"][c],
            "aggregate_assistant_tokens": a["dev_assistant"]["tokens"], "got_assistant_tokens": p1["tokens"][c],
            "aggregate_user_bpt": a["dev_user"]["bytes_per_token"], "got_user_bpt": pu["bytes_per_token"][c],
            "aggregate_user_tokens": a["dev_user"]["tokens"], "got_user_tokens": pu["tokens"][c],
            "aggregate_by_source": {s: v["bytes_per_token"] for s, v in sorted(a["dev_assistant"]["by_source"].items())},
            "got_by_source": {r["stratum"]: r["bytes_per_token"][c] for r in meas["by_stratum"]["panel1_assistant"]["strata"]},
            "match_exact": (a["dev_assistant"]["tokens"] == p1["tokens"][c] and a["dev_user"]["tokens"] == pu["tokens"][c]
                            and abs(a["dev_assistant"]["bytes_per_token"] - p1["bytes_per_token"][c]) < 1e-12
                            and abs(a["dev_user"]["bytes_per_token"] - pu["bytes_per_token"][c]) < 1e-12)}
    out["first_panel"]["claim_native16K_over_Lightning_pct_2dp"] = round(p1["delta_pct"]["native16K_over_Lightning_pct"], 2)
    out["first_panel"]["claim_native16K_over_Mellum_pct_2dp"] = round(p1["delta_pct"]["native16K_over_Mellum_pct"], 2)
    out["first_panel"]["asserted_bytes"] = {"assistant": p1["bytes"], "user": pu["bytes"], "aggregate_assistant_bytes": agg["corpus_manifest"]["dev_assistant"]["original_bytes"],
                                            "aggregate_user_bytes": agg["corpus_manifest"]["dev_user"]["original_bytes"]}
    out["panel2_included_rows"] = len(inp["included"]); out["panel2_rejected_rows"] = len(inp["rejected"])
    return out

def compute(args_out=None, n_boot=N_BOOT, seed=SEED, heavy=True, run01=sp.RUN01, mellum=sp.MELLUM, log=print):
    t0 = time.time()
    inp = load_inputs()
    toks, pins = load_tokenizers(run01, mellum)
    log("loaded inputs: train %d dev %d user %d panel2 included %d (%.1fs)" % (len(inp["train"]), len(inp["dev"]), len(inp["users"]), len(inp["included"]), time.time() - t0))
    meas = measure_panels(inp, toks, n_boot, seed)
    log("measured panels and bootstraps (%.1fs)" % (time.time() - t0))
    results = {"schema": "panel_reconcile_v1", "scope": "SCO-827", "seed": seed, "n_boot": n_boot,
               "evidence_classes": {"HOST": "token/byte/overlap counts from stored tokenizers on pinned inputs (CPU)", "ANALYTIC": "arithmetic on those counts: percentages, ratios, decompositions, seeded bootstrap, rank correlation"},
               "pins": {"tokenizers": pins, "source_sha256": inp["source_sha256"], "panel_sha256": inp["panel_sha256"], "abi_sha256": sp.ABI_SHA},
               "corpus_boundaries": inp["boundary"],
               "pooled": meas["pooled"], "by_stratum": meas["by_stratum"], "bootstrap": meas["bootstrap"], "panel_gap": meas["panel_gap"],
               "panel2_groups": meas["panel2_groups"],
               "roundtrip_failures": meas["roundtrip_failures"], "reproduction": reproduction(inp, meas)}
    units_out = {k: [{"id": u["id"], "stratum": u["stratum"], "bytes": u["bytes"], "tokens": u["tokens"]} for u in v] for k, v in meas["units"].items()}
    if heavy:
        results["train_insample"] = train_insample(inp, toks)
        log("encoded train in-sample (%.1fs)" % (time.time() - t0))
        overlap, fit, cov = overlap_block(inp, meas["units"], seed=seed)
        results["overlap"] = overlap
        results["phrase_overlap"] = phrase_block(inp, meas["units"], meas["by_stratum"], n_boot, seed)
        results["word_tail"] = word_tail({k: meas["units"][k] for k in ("panel1_assistant", "panel1_user", "panel2_pooled")}, toks, fit)
        groups = {"train_fit_corpus": [r["text"] for r in inp["train"]]}
        for k in ("panel1_assistant", "panel1_user", "panel2_pooled"):
            groups[k] = [t for u in meas["units"][k] for t in u["texts"]]
        results["span_profile"] = span_profile(groups, toks)
        log("span profile (%.1fs)" % (time.time() - t0))
        results["dose_response"] = dose_response(meas["units"], cov, overlap, meas["by_stratum"], n_boot, seed)
        for p in cov:
            for u, c in zip(units_out[p], cov[p]): u["gram_cov"], u["word_cov"] = c["gram_cov"], c["word_cov"]
        log("overlap and dose-response (%.1fs)" % (time.time() - t0))
    return results, units_out, time.time() - t0

def run(args):
    out = Path(args.out)
    if out.exists(): raise ValueError("write-once output already exists: " + str(out))
    out.mkdir(parents=True)
    results, units, wall = compute(n_boot=args.n_boot, seed=args.seed, run01=args.run01, mellum=args.mellum, log=lambda s: print(s, flush=True))
    dump(out / "results.json", results)
    dump(out / "units.json", {"evidence": "HOST", "note": "per-unit bytes/tokens/coverage; ids only, no raw text", "units": units})
    dump(out / "run_meta.json", {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "tokenizers": tokenizers.__version__,
                                 "script_sha256": sha(Path(__file__).read_bytes()), "wall_seconds": round(wall, 2), "seed": args.seed, "n_boot": args.n_boot,
                                 "gpu_used": False, "training_performed": False, "network": False})
    manifest = {p.relative_to(out).as_posix(): {"bytes": p.stat().st_size, "sha256": sha(p.read_bytes())} for p in sorted(out.rglob("*")) if p.is_file()}
    dump(out / "SHA256_MANIFEST.json", manifest)
    print("COMPLETE %s wall %.1fs" % (out, wall), flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--run01", default=sp.RUN01)
    ap.add_argument("--mellum", default=sp.MELLUM)
    run(ap.parse_args())
