#!/usr/bin/env python3
"""SCO-636 merge-level diagnostic: native English 16K/12K vs Mellum16K by probe category.

CPU-only HOST analysis (no GPU, no training, no refit, no tokenizer replacement).
Reuses study.py loading/measuring helpers (PROBES, probe_rows, measure, encode_text,
read_pin, corpus, piece_bytes, sha) rather than reimplementing them.

Method (per issue):
  * For each probe word (whitespace-split, leading-space form kept) record the pieces
    under each tokenizer (isolated encoding).
  * List words where native16K (and native12K) use more pieces than Mellum16K.
  * For those words, list the Mellum pieces absent from the native vocabulary and the
    merge-rank window the piece's own merge would need to enter the native vocab.
  * Classify losses: markdown, number formatting, contraction/apostrophe, common
    function word, capitalized/proper-name, other (priority order documented below).

Acceptance: recomputed per-category full-text token totals (via study.measure, the
same helper that produced the panel) must exactly match synthetic_probes.by_source.
<category>.tokens recorded in each candidate's *.result.json.

Outputs (new private directory, refused if it exists):
  merge_diff_summary_v1.json   full analysis, deterministic
  word_segmentations_v1.csv    per-word segmentations under each tokenizer
  report_tables_v1.md          markdown table fragment for MERGE_DIFF_v1.md
"""
import argparse, collections, csv, json, socket, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tokenizer"))
import study  # noqa: E402  reused: PROBES, probe_rows, measure, encode_text, read_pin, corpus, piece_bytes, sha, SOURCE_SHA
import tokenizers  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

PANEL = Path("/Volumes/NVM/Tensor64-Private/working/training_panel/headrank_english_tokenizer_20261103_study_v2")
MELLUM_TOK = Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_expansion_20261102/selected_optimized_ascii16k_v1_run01/Mellum2_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json")

# (name, tokenizer path, recorded result.json, native flag used when the panel measured it)
CANDIDATES = [
    ("native16K", PANEL / "run01/english_ascii_16384_uncapped.tokenizer.json", PANEL / "run01/english_ascii_16384_uncapped.result.json", True),
    ("native12K", PANEL / "run01/english_ascii_12288_uncapped.tokenizer.json", PANEL / "run01/english_ascii_12288_uncapped.result.json", True),
    ("teacher16K", PANEL / "run01/teacher_subset_16384.tokenizer.json", PANEL / "run01/teacher_subset_16384.result.json", False),
    ("mellum16K", MELLUM_TOK, PANEL / "Mellum2_existing16K.result.json", False),
]

CATEGORIES = list(study.PROBES)
NAME_LOSING = ("prose", "dialogue", "factual_prompts", "names", "markdown")  # named in the issue

STOP = set("a an and are as at be been but by can did do does for from had has have he her his how i if in into is it its just me my no not of on or our she should so that the their them then there these they this those to was we were will with you your".split())

def load_candidates():
    out = {}
    for name, tok_path, res_path, native in CANDIDATES:
        blob = tok_path.read_bytes()
        rec = json.loads(res_path.read_text())
        if study.sha(blob) != rec["tokenizer_sha256"]:
            raise ValueError("tokenizer sha mismatch for " + name)
        tok = Tokenizer.from_str(blob.decode())
        obj = json.loads(blob)
        pieces = study.piece_bytes(obj, native)
        out[name] = {"tok": tok, "obj": obj, "pieces": pieces, "recorded": rec, "native": native, "sha": study.sha(blob)}
        out[name]["vocab_str"] = sorted(p.decode("latin-1") for p in pieces if p)
        out[name]["vocab_set"] = set(out[name]["vocab_str"])
        vocab = obj["model"]["vocab"]
        pairs = []
        for m in obj["model"]["merges"]:
            a, b = m if isinstance(m, list) else m.split(" ")
            pairs.append(pieces[vocab[a]] + pieces[vocab[b]])
        out[name]["merge_pairs"] = pairs
        out[name]["merge_rank"] = {p: i + 1 for i, p in enumerate(pairs)}
        out[name]["merge_capacity"] = len(pairs)
    return out

def acceptance(cands):
    """Recompute the panel's per-category probe totals with study.measure; exact match required."""
    rows = study.probe_rows()
    table, ok = {}, True
    for name, c in cands.items():
        m = study.measure(c["tok"], rows, c["native"])
        per = {}
        for cat in CATEGORIES:
            recorded = c["recorded"]["synthetic_probes"]["by_source"][cat]["tokens"]
            recomputed = m["by_source"][cat]["tokens"]
            per[cat] = {"recorded": recorded, "recomputed": recomputed, "match": recorded == recomputed}
            ok = ok and per[cat]["match"]
        table[name] = per
    return {"all_match": ok, "candidates": table}

def word_spans(text):
    spans, start = [], 0
    for w in text.split(" "):
        end = start + len(w)
        spans.append((start, end))
        start = end + 1
    return spans

def isolated_pieces(c, word):
    if not word:
        return []
    ids = study.encode_text(c["tok"], word, c["native"])
    return [c["pieces"][i] for i in ids]

def full_pieces(c, text):
    enc = c["tok"].encode(text, add_special_tokens=False)
    return [(c["pieces"][i], s, e) for i, (s, e) in zip(enc.ids, enc.offsets)]

def classify(w):
    """Loss class, first match wins:
    markdown > number formatting > contraction/apostrophe > common function word > capitalized/proper-name > other."""
    core = w.lstrip(" ")
    if not core:
        return "other"
    if any(ch in core for ch in "#*~|`[]"):
        return "markdown"
    if (core[0].isdigit() or core[0] in "+-$%") and any(ch.isdigit() for ch in core):
        return "number"
    if "'" in core:
        return "contraction"
    if core.lower().strip(".,!?;:()\"") in STOP:
        return "function_word"
    if any(ch.isupper() for ch in core):
        return "capitalized"
    return "other"

def sim_floor(c, piece_bytes):
    """Max merge rank fired inside `piece_bytes` when all native merges apply in order.

    The piece's own (absent) merge would need a rank later than this floor and no later
    than the merge capacity to exist in the vocabulary. Also verifies the simulated
    final segmentation equals the encoder's isolated segmentation (HOST cross-check).
    """
    lst = [bytes([b]) for b in piece_bytes]
    floor = 0
    for rank, pb in enumerate(c["merge_pairs"], 1):
        i = 0
        while i + 1 < len(lst):
            if lst[i] + lst[i + 1] == pb:
                lst[i:i + 2] = [pb]
                floor = rank
            else:
                i += 1
    enc = isolated_pieces(c, piece_bytes.decode("latin-1"))
    assert b"".join(lst) == piece_bytes
    assert lst == enc, "simulation diverged from encoder for %r" % piece_bytes
    return floor

def analyze(cands, fit_text):
    words_out, cat_stats, reconciliation = [], {}, {}
    for cat, texts in study.PROBES.items():
        cat_words = []
        iso_total, full_total = {n: 0 for n in cands}, {n: 0 for n in cands}
        for pi, text in enumerate(texts):
            spans = word_spans(text)
            full = {n: full_pieces(c, text) for n, c in cands.items()}
            for n in cands:
                full_total[n] += len(full[n])
            for wi, w in enumerate(text.split(" ")):
                s, e = spans[wi]
                row = {"cat": cat, "probe": pi, "word_i": wi, "word": w}
                for n, c in cands.items():
                    p = isolated_pieces(c, w)
                    row[n + "_pieces"] = [x.decode("latin-1") for x in p]
                    row[n + "_n"] = len(p)
                    iso_total[n] += len(p)
                    row[n + "_ctx_n"] = len([t for t in full[n] if t[1] < e and t[2] > s])
                cat_words.append(row)
                words_out.append(row)
        reconciliation[cat] = {
            n: {"recorded": cands[n]["recorded"]["synthetic_probes"]["by_source"][cat]["tokens"],
                "full": full_total[n], "isolated": iso_total[n]} for n in cands}
        for n in ("native16K", "native12K"):
            c = cands[n]
            losses = [r for r in cat_words if r[n + "_n"] > r["mellum16K_n"]]
            by_class, excess_by_class = collections.Counter(), collections.Counter()
            missing, excess_shared, mix = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
            for r in losses:
                cls = classify(r["word"])
                by_class[cls] += 1
                ex = r[n + "_n"] - r["mellum16K_n"]
                excess_by_class[cls] += ex
                for q in [x for x in r["mellum16K_pieces"] if x not in c["vocab_set"]]:
                    missing[q] += 1
                    excess_shared[q] += ex
                    mix[q][cls] += 1
            top = []
            for piece, cnt in missing.most_common():
                b = piece.encode("latin-1")
                floor = sim_floor(c, b)
                top.append({"piece": piece, "loss_words": cnt, "excess_pieces_shared": excess_shared[piece],
                            "class_mix": dict(mix[piece]), "merge_rank_floor": floor,
                            "merge_capacity": c["merge_capacity"],
                            "would_need": "its own merge selected after rank %d and <= %d" % (floor, c["merge_capacity"]),
                            "fit_corpus_substring_count": fit_text.count(piece)})
                if len(top) == 30:
                    break
            cat_stats.setdefault(cat, {})[n] = {
                "loss_words": len(losses),
                "total_excess_pieces": sum(r[n + "_n"] - r["mellum16K_n"] for r in losses),
                "class_breakdown": {k: {"words": by_class[k], "excess_pieces": excess_by_class[k]} for k in sorted(by_class)},
                "top30_missing_mellum_pieces": top,
            }
    return {"words": words_out, "cat_stats": cat_stats, "reconciliation": reconciliation}

def fit_corpus_text():
    manifest = json.loads((PANEL / "run01/input_manifest.json").read_text())
    src = study.read_pin(manifest["source_path"], study.SOURCE_SHA)
    tr, dev, users, _ = study.corpus(src)
    return "".join(r["text"] for r in tr)

def run_analysis():
    cands = load_candidates()
    fit_text = fit_corpus_text()
    acc = acceptance(cands)
    res = analyze(cands, fit_text)
    cat_totals = {}
    for cat in CATEGORIES:
        row = {n: cands[n]["recorded"]["synthetic_probes"]["by_source"][cat]["tokens"] for n in cands}
        row["native16K_loses"] = row["native16K"] > row["mellum16K"]
        row["native12K_loses"] = row["native12K"] > row["mellum16K"]
        cat_totals[cat] = row
    res["acceptance"] = acc
    res["cat_totals"] = cat_totals
    res["vocab"] = {n: cands[n]["vocab_str"] for n in cands}
    res["meta"] = {
        "evidence": "HOST",
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "tokenizers": tokenizers.__version__,
        "script_sha256": study.sha(Path(__file__).read_bytes()),
        "input_sha256": {n: cands[n]["sha"] for n in cands},
        "fit_corpus_sha256": study.SOURCE_SHA,
        "note": "isolated word encoding keeps leading-space form; full-text totals reconcile with recorded values via cross-boundary merges",
    }
    return res

def render_tables(res):
    L = []
    L.append("## Acceptance (HOST): recomputed per-category probe tokens (must equal recorded, exactly)")
    L.append("")
    L.append("| candidate | " + " | ".join(CATEGORIES) + " | all_match |")
    L.append("|---" * (len(CATEGORIES) + 2) + "|")
    for n, per in res["acceptance"]["candidates"].items():
        L.append("| " + n + " | " + " | ".join("%d" % per[c]["recomputed"] for c in CATEGORIES) + " | %s |" % res["acceptance"]["all_match"])
    L.append("")
    L.append("Recomputed equals recorded for every cell (see JSON `acceptance`, recorded/recomputed/match per category).")
    L.append("")
    L.append("## Recorded per-category probe tokens (full text)")
    L.append("")
    L.append("| category | native16K | native12K | teacher16K | mellum16K | n16 loses | n12 loses |")
    L.append("|---|---|---|---|---|---|---|")
    for cat in CATEGORIES:
        r = res["cat_totals"][cat]
        L.append("| %s | %d | %d | %d | %d | %s | %s |" % (cat, r["native16K"], r["native12K"], r["teacher16K"], r["mellum16K"], r["native16K_loses"], r["native12K_loses"]))
    L.append("")
    for n in ("native16K", "native12K"):
        L.append("## Loss words and missing Mellum pieces: %s vs mellum16K (isolated word encoding)" % n)
        L.append("")
        L.append("| category | loss_words | excess_pieces | class breakdown (words) |")
        L.append("|---|---|---|---|")
        for cat in CATEGORIES:
            s = res["cat_stats"][cat][n]
            cb = ", ".join("%s=%d" % (k, v["words"]) for k, v in s["class_breakdown"].items())
            L.append("| %s | %d | %d | %s |" % (cat, s["loss_words"], s["total_excess_pieces"], cb or "-"))
        L.append("")
        for cat in CATEGORIES:
            s = res["cat_stats"][cat][n]
            if not s["top30_missing_mellum_pieces"]:
                continue
            L.append("### %s — top missing Mellum pieces for %s (count = loss words containing the piece)" % (cat, n))
            L.append("")
            L.append("| piece | loss_words | excess(shared) | class mix | merge rank window | fit-corpus count |")
            L.append("|---|---|---|---|---|---|")
            for r in s["top30_missing_mellum_pieces"]:
                mix = ",".join("%s:%d" % kv for kv in sorted(r["class_mix"].items()))
                L.append("| `%s` | %d | %d | %s | after %d, <= %d | %d |" % (r["piece"], r["loss_words"], r["excess_pieces_shared"], mix, r["merge_rank_floor"], r["merge_capacity"], r["fit_corpus_substring_count"]))
            L.append("")
    return "\n".join(L) + "\n"

def write_outputs(res, out):
    if out.exists():
        raise ValueError("write-once output directory already exists: " + str(out))
    out.mkdir(parents=True)
    (out / "merge_diff_summary_v1.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    n16_vocab = set(res["vocab"]["native16K"])
    with (out / "word_segmentations_v1.csv").open("w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["cat", "probe", "word_i", "word",
                       "n16_pieces", "n16_n", "n16_ctx_n",
                       "n12_pieces", "n12_n", "n12_ctx_n",
                       "mel_pieces", "mel_n", "mel_ctx_n",
                       "tea_pieces", "tea_n", "tea_ctx_n",
                       "loss16", "loss12", "class16", "missing_pieces16"])
        for r in res["words"]:
            wcsv.writerow([
                r["cat"], r["probe"], r["word_i"], r["word"],
                json.dumps(r["native16K_pieces"]), r["native16K_n"], r["native16K_ctx_n"],
                json.dumps(r["native12K_pieces"]), r["native12K_n"], r["native12K_ctx_n"],
                json.dumps(r["mellum16K_pieces"]), r["mellum16K_n"], r["mellum16K_ctx_n"],
                json.dumps(r["teacher16K_pieces"]), r["teacher16K_n"], r["teacher16K_ctx_n"],
                r["native16K_n"] > r["mellum16K_n"], r["native12K_n"] > r["mellum16K_n"],
                classify(r["word"]) if r["native16K_n"] > r["mellum16K_n"] else "",
                json.dumps([x for x in r["mellum16K_pieces"] if x not in n16_vocab]),
            ])
    (out / "report_tables_v1.md").write_text(render_tables(res), encoding="utf-8")
    return {p.name: {"bytes": p.stat().st_size, "sha256": study.sha(p.read_bytes())} for p in sorted(out.iterdir())}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-out", required=True)
    a = ap.parse_args()
    res = run_analysis()
    if not res["acceptance"]["all_match"]:
        raise SystemExit("ACCEPTANCE FAILED: recomputed category totals differ from recorded result.json values")
    manifest = write_outputs(res, Path(a.private_out))
    print(json.dumps({"acceptance_all_match": True, "outputs": manifest}, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
