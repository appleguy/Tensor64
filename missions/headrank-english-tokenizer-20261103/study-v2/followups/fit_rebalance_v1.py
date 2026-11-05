#!/usr/bin/env python3
"""CPU-only, write-once HOST fit: native English 16K BPE (study-v2 recipe) with
deterministic in-corpus oversampling of Markdown/web + proper-name assistant
messages, measured at k=1/2/4 on dev, the nine probe categories and the SCO-637
second panel.

SCO-826. No GPU, no lease, no SC64, no paid API, no service changes. Every
number is HOST evidence on the Mac Pro. k=1 is the unmodified-corpus refit and
must reproduce the recorded run01 native-16K tokenizer (determinism gate)
before any comparison against the recorded baseline is meaningful.

Oversample rule (deterministic, train-split assistant text only; dev/probe/panel
text is never consulted for selection):
  A message qualifies if it contains a Markdown/web marker (a ``` fence, a ---
  run, a :// URL, a | table pipe, or a line starting with #) OR it contains at
  least 3 capitalized words that are not sentence-initial (a word starting with
  A-Z whose preceding non-space/tab character is not start-of-text and not one
  of . ! ? newline).
k is the TOTAL number of occurrences of each oversampled message in the
training iterator: k=1 leaves the corpus unmodified; k=2/4 append (k-1) further
copies of the oversample set, preserving corpus order within each pass.
"""
import argparse, collections, csv, io, json, os, platform, re, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOKENIZER_DIR = HERE.parent / "tokenizer"
if str(TOKENIZER_DIR) not in sys.path:
    sys.path.insert(0, str(TOKENIZER_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "2")
import tokenizers
from tokenizers import Tokenizer
import study
import second_panel_v1 as sp

SOURCE = ("/Volumes/NVM/Tensor64-Private/working/training_panel/"
          "headrank_english_tokenizer_20261103_study_v2/source-inputs/"
          "plain_ascii_core_CANDIDATE_ONLY.jsonl")
RUN01 = ("/Volumes/NVM/Tensor64-Private/working/training_panel/"
         "headrank_english_tokenizer_20261103_study_v2/run01")
PANEL = sp.PANEL
ABI = sp.ABI
MELLUM = sp.MELLUM
RECORDED_K1_SHA = "dd5f27c2d4c0cc8bd44082f29f1658b554c0e505a8e32c444cfb5aef52ed0552"
RECORDED_K1_DEV_TOKENS = 32915
RECORDED_K1_DEV_BPT = 4.674160716998329
RUN01_ASSET_FILES = ("ascii_base_ids.u16be", "decoder_offsets.u32be", "decoder_pool.bin",
                     "merge_lookup.u32be", "merge_order.u16be")
RECORDED_MELLUM_PANEL2 = {"prompt": 3.7909011373578303,
                          "reference": 4.229352346999406,
                          "pooled": 4.052016985138004}
ARMS = (1, 2, 4)
VOCAB = 16384
CAPS_THRESHOLD = 3

MD_HEADING = re.compile(r"(?m)^#")
SENT_END = set(".!?\n")

RULE_TEXT = ("A train-split assistant message is oversampled if it contains any "
             "Markdown/web marker (a ``` fence, a --- run, a :// URL, a | table "
             "pipe, or a line starting with #) OR it contains at least 3 "
             "capitalized words that are not sentence-initial (a word starting "
             "with A-Z whose preceding non-space/tab character is not "
             "start-of-text and not one of . ! ? newline). Selection is "
             "deterministic over train assistant text only; dev, probe and "
             "panel text is never consulted. k is the total number of "
             "occurrences of each oversampled message in the training "
             "iterator: k=1 leaves the corpus unmodified and k=2/4 append "
             "(k-1) further copies of the oversample set, preserving corpus "
             "order.")


def markdown_reasons(text):
    out = []
    if "```" in text: out.append("code_fence")
    if "---" in text: out.append("hr_or_table")
    if "://" in text: out.append("url")
    if "|" in text: out.append("table_pipe")
    if MD_HEADING.search(text): out.append("heading")
    return out


def non_sentence_initial_capitalized_words(text):
    n = 0
    for m in study.WORD.finditer(text):
        if not m.group()[0].isupper():
            continue
        j = m.start() - 1
        while j >= 0 and text[j] in " \t":
            j -= 1
        if j < 0 or text[j] in SENT_END:
            continue
        n += 1
    return n


def oversample_reasons(text):
    reasons = markdown_reasons(text)
    caps = non_sentence_initial_capitalized_words(text)
    if caps >= CAPS_THRESHOLD:
        reasons.append("proper_names_caps%d" % caps)
    return reasons


def select_oversample(tr):
    sel = []
    for i, r in enumerate(tr):
        reasons = oversample_reasons(r["text"])
        if reasons:
            sel.append((i, r, reasons))
    return sel


def training_texts(tr, oversample, k):
    base = [r["text"] for r in tr]
    extra = [r["text"] for _, r, _ in oversample]
    return base + extra * (k - 1)


def oversample_stats(tr, oversample):
    total_b = sum(len(r["text"].encode()) for r in tr)
    sel_b = sum(len(r["text"].encode()) for _, r, _ in oversample)
    md = sum(1 for _, r, _ in oversample if markdown_reasons(r["text"]))
    caps = sum(1 for _, r, _ in oversample if non_sentence_initial_capitalized_words(r["text"]) >= CAPS_THRESHOLD)
    return {"messages": len(oversample),
            "message_fraction": len(oversample) / len(tr),
            "bytes": sel_b,
            "byte_fraction": sel_b / total_b,
            "total_train_messages": len(tr),
            "total_train_bytes": total_b,
            "markdown_triggered": md,
            "caps_triggered": caps}


def determinism_gate(refit_sha, refit_dev_tokens):
    sha_match = refit_sha == RECORDED_K1_SHA
    dev_match = refit_dev_tokens == RECORDED_K1_DEV_TOKENS
    return {"recorded_run01_sha256": RECORDED_K1_SHA,
            "refit_sha256": refit_sha,
            "sha_match": sha_match,
            "recorded_dev_tokens": RECORDED_K1_DEV_TOKENS,
            "refit_dev_tokens": refit_dev_tokens,
            "dev_token_match": dev_match,
            "pass": sha_match or dev_match,
            "policy": "if both fail, stop comparison vs the recorded baseline and report environment versions"}


def abi_validation(tok, obj):
    pieces = study.piece_bytes(obj, True)  # asserts ALLOWED bytes + exactly 9 specials
    return {
        "vocab_exactly_16384": tok.get_vocab_size() == VOCAB,
        "control_ids_0_to_8": all(tok.token_to_id(c) == i for i, c in enumerate(study.CONTROLS)),
        "ascii_only_pieces": all(all(b < 128 for b in raw) for raw in pieces),
        "noncontrol_pieces_nonempty": all(len(raw) > 0 for i, raw in enumerate(pieces) if i >= len(study.CONTROLS)),
        "special_count_9": sum(1 for x in obj["added_tokens"] if x.get("special")) == 9,
    }


def arm_verdict(arm_pooled_bpt, arm_dev_bpt, k1_dev_bpt, mellum_pooled_bpt):
    overtake = (arm_pooled_bpt is not None and mellum_pooled_bpt is not None
                and arm_pooled_bpt > mellum_pooled_bpt)
    dev_loss_pct = ((k1_dev_bpt - arm_dev_bpt) / k1_dev_bpt * 100.0) if k1_dev_bpt else None
    acceptable = bool(overtake and dev_loss_pct is not None and dev_loss_pct <= 0.5)
    return {"overtakes_mellum_panel2_pooled": overtake,
            "dev_loss_vs_k1_pct": dev_loss_pct,
            "acceptable_overtake_without_gt_half_pct_dev_loss": acceptable}


def arm_compact(e, k1_dev_bpt):
    return {"arm": e["arm"], "k": e["k"],
            "tokenizer_sha256": e["tokenizer_sha256"],
            "fit_seconds": e["fit_seconds"],
            "dev_bytes_per_token": e["dev_assistant"]["bytes_per_token"],
            "dev_tokens": e["dev_assistant"]["tokens"],
            "delta_vs_k1_pct": 0.0 if e["k"] == 1
            else (e["dev_assistant"]["bytes_per_token"] / k1_dev_bpt - 1.0) * 100.0,
            "probe_category_tokens": {c: e["probe_categories"][c]["tokens"] for c in study.PROBES},
            "probe_category_bpt": {c: e["probe_categories"][c]["bytes_per_token"] for c in study.PROBES},
            "panel2_bpt": {p: e["panel2"][p]["bytes_per_token"] for p in ("prompt", "reference", "pooled")},
            "train_token_count": e["train_token_count"],
            "abi_pass": all(e["abi_validation"].values()),
            "boundary_failures": e["boundary_tests"]["failures"],
            "verdict": e["verdict"]}


def run(args):
    out = Path(args.out)
    if out.exists():
        raise ValueError("write-once output already exists: " + str(out))
    out.mkdir(parents=True)
    source = study.read_pin(args.source, study.SOURCE_SHA)
    tr, dev, users, boundary = study.corpus(source)
    oversample = select_oversample(tr)
    dev_hashes = {study.sha(r["text"].encode()) for r in dev + users}
    leak = [r["id"] for _, r, _ in oversample if study.sha(r["text"].encode()) in dev_hashes]
    if leak:
        raise ValueError("oversample set contains dev/user text: %s" % leak[:5])
    stats = oversample_stats(tr, oversample)
    print("oversample: %d/%d messages (%.1f%%), %d bytes (%.1f%%)"
          % (stats["messages"], len(tr), 100 * stats["message_fraction"],
             stats["bytes"], 100 * stats["byte_fraction"]), flush=True)

    abi, allowed, controls = sp.load_abi(args.abi)
    panel_bytes = study.read_pin(args.panel, sp.PANEL_SHA)
    rows = [json.loads(l) for l in panel_bytes.decode("utf-8").splitlines() if l.strip()]
    for r in rows:
        if study.sha(r["rendered_text"].encode("utf-8")) != r["text_sha256"]:
            raise ValueError("panel row text_sha256 mismatch: " + r["id"])
    included, rejected = sp.admit_rows(rows, allowed, controls)
    adm = sp.admission_summary(included)
    print("panel: %d/%d rows included after ABI admission" % (len(included), len(rows)), flush=True)

    # Mellum re-measured in-run on the identical admission (cross-check vs recorded).
    mdata = study.read_pin(args.mellum, sp.MELLUM_SHA)
    mtok = Tokenizer.from_str(mdata.decode("utf-8"))
    mres = sp.measure_candidate("Mellum2_OPTIMIZED_ASCII16K", mtok, included, native=False)
    study.dump(out / "mellum_panel2.result.json", mres)
    mellum_match = {k: mres[k]["bytes_per_token"] == RECORDED_MELLUM_PANEL2[k]
                    for k in ("prompt", "reference", "pooled")}
    print("mellum panel2 pooled: %s (recorded %s, exact_match=%s)"
          % (mres["pooled"]["bytes_per_token"], RECORDED_MELLUM_PANEL2["pooled"], mellum_match), flush=True)

    arms_out = []
    for k in ARMS:
        name = "rebalance_k%d" % k
        print("START " + name, flush=True)
        t0 = time.perf_counter()
        texts = training_texts(tr, oversample, k)
        tok = study.native_tokenizer(texts, VOCAB, None)
        fit_s = time.perf_counter() - t0
        path = out / (name + ".tokenizer.json")
        tok.save(str(path))
        tsha = study.sha(path.read_bytes())
        obj = json.loads(path.read_text())
        counts = collections.Counter(i for t in texts for i in study.encode_text(tok, t, True))
        dev_m = study.measure(tok, dev, True, counts)
        probe_m = study.measure(tok, study.probe_rows(), True, counts)
        panel_m = sp.measure_candidate(name, tok, included, True)
        assets = study.export_native(tok, out / (name + "_assets"))
        bt = study.boundary_tests(tok)
        abiv = abi_validation(tok, obj)
        if not all(abiv.values()):
            raise ValueError("ABI validation failed for %s: %s" % (name, json.dumps(abiv)))
        if bt["failures"]:
            raise ValueError("boundary failures for %s: %s" % (name, bt["failures"]))
        entry = {"arm": name, "k": k, "evidence": "HOST", "vocab": tok.get_vocab_size(),
                 "fit_seconds": round(fit_s, 3), "tokenizer_sha256": tsha,
                 "tokenizer_json_bytes": path.stat().st_size,
                 "training": {"base_messages": len(tr), "oversample_messages": stats["messages"],
                              "total_messages": len(texts),
                              "total_bytes": sum(len(t.encode()) for t in texts)},
                 "train_token_count": sum(counts.values()),
                 "dev_assistant": dev_m,
                 "probe_categories": {c: dict(probe_m["by_source"][c]) for c in study.PROBES},
                 "panel2": panel_m,
                 "assets": assets, "boundary_tests": bt, "abi_validation": abiv}
        study.dump(out / (name + ".result.json"), entry)
        arms_out.append(entry)
        print(json.dumps({"done": name, "sha": tsha[:16],
                          "dev_bpt": dev_m["bytes_per_token"], "dev_tokens": dev_m["tokens"],
                          "panel2_pooled": panel_m["pooled"]["bytes_per_token"],
                          "fit_seconds": round(fit_s, 1)}), flush=True)

    k1 = arms_out[0]
    k1_dev_bpt = k1["dev_assistant"]["bytes_per_token"]
    mellum_pooled = mres["pooled"]["bytes_per_token"]
    gate = determinism_gate(k1["tokenizer_sha256"], k1["dev_assistant"]["tokens"])
    run01_manifest = json.loads((Path(RUN01) / "SHA256_MANIFEST.json").read_text())
    asset_check = {}
    for f in RUN01_ASSET_FILES:
        got = k1["assets"]["files"].get(f, {}).get("sha256")
        want = run01_manifest.get("english_ascii_16384_uncapped_assets/" + f, {}).get("sha256")
        asset_check[f] = {"run01": want, "refit_k1": got, "match": got == want}
    gate["k1_assets_vs_run01"] = asset_check
    study.dump(out / "determinism_gate.json", gate)
    baseline_valid = "VALID" if gate["pass"] else "STOPPED"
    print("determinism gate: sha_match=%s dev_match=%s pass=%s baseline_comparison=%s"
          % (gate["sha_match"], gate["dev_token_match"], gate["pass"], baseline_valid), flush=True)

    for e in arms_out:
        if e["k"] == 1:
            e["verdict"] = {"baseline": True}
        else:
            e["verdict"] = arm_verdict(e["panel2"]["pooled"]["bytes_per_token"],
                                       e["dev_assistant"]["bytes_per_token"],
                                       k1_dev_bpt, mellum_pooled)
            study.dump(out / (e["arm"] + ".result.json"), e)
    acceptable = [e["arm"] for e in arms_out
                  if e["k"] > 1 and e["verdict"]["acceptable_overtake_without_gt_half_pct_dev_loss"]]

    cats = list(study.PROBES)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["arm", "k", "dev_bytes_per_token", "dev_tokens", "dev_delta_vs_k1_pct",
                "panel2_prompt_bpt", "panel2_reference_bpt", "panel2_pooled_bpt",
                "mellum_panel2_pooled_bpt", "overtakes_mellum_panel2_pooled",
                "dev_loss_vs_k1_pct", "acceptable_overtake_without_gt_half_pct_dev_loss"]
               + [c + "_tokens" for c in cats] + [c + "_bpt" for c in cats])
    for e in arms_out:
        v = e["verdict"]
        row = [e["arm"], e["k"], e["dev_assistant"]["bytes_per_token"], e["dev_assistant"]["tokens"],
               0.0 if e["k"] == 1 else (e["dev_assistant"]["bytes_per_token"] / k1_dev_bpt - 1.0) * 100.0,
               e["panel2"]["prompt"]["bytes_per_token"], e["panel2"]["reference"]["bytes_per_token"],
               e["panel2"]["pooled"]["bytes_per_token"], mellum_pooled,
               v.get("overtakes_mellum_panel2_pooled"), v.get("dev_loss_vs_k1_pct"),
               v.get("acceptable_overtake_without_gt_half_pct_dev_loss")]
        for c in cats:
            row += [e["probe_categories"][c]["tokens"], e["probe_categories"][c]["bytes_per_token"]]
        w.writerow(row)
    (out / "arm_table_v1.csv").write_text(buf.getvalue(), encoding="utf-8")

    study.dump(out / "input_manifest.json", {
        "evidence": "HOST",
        "scope": "SCO-826 deterministic in-corpus oversampling refit, k=1/2/4, native 16K",
        "source_path": args.source, "source_sha256": study.SOURCE_SHA, "source_bytes": len(source),
        "panel_path": args.panel, "panel_sha256": sp.PANEL_SHA, "panel_rows": len(rows),
        "panel_included_rows": len(included), "panel_rejected_rows": len(rejected),
        "abi_path": args.abi, "abi_sha256": sp.ABI_SHA,
        "mellum_path": args.mellum, "mellum_sha256": sp.MELLUM_SHA,
        "recorded_k1": {"sha256": RECORDED_K1_SHA, "dev_tokens": RECORDED_K1_DEV_TOKENS,
                        "dev_bpt": RECORDED_K1_DEV_BPT,
                        "assets_manifest": str(Path(RUN01) / "SHA256_MANIFEST.json")},
        "recorded_mellum_panel2": RECORDED_MELLUM_PANEL2,
        "mellum_inrun_exact_match": mellum_match,
        "arms": list(ARMS), "vocab": VOCAB,
        "corpus_boundaries": boundary,
        "data_admission": "CANDIDATE_ONLY train split; oversample rule documented in oversample_rule.json; no dev/probe/panel text used for selection",
        "python": sys.version, "platform": platform.platform(), "tokenizers": tokenizers.__version__,
        "script_sha256": study.sha(Path(__file__).read_bytes()),
        "gpu_used": False, "lease": None, "sc64": False, "paid_api": False})
    study.dump(out / "oversample_rule.json", {
        "evidence": "HOST", "rule": RULE_TEXT, "heading_regex": r"(?m)^#",
        "markers": ["```", "---", "://", "|"], "caps_threshold": CAPS_THRESHOLD,
        "selection_split": "train assistant only",
        "dev_probe_panel_text_used_for_selection": False,
        **stats, "leakage_vs_dev_user": {"checked": True, "leaks": []}})
    study.dump(out / "panel_admission.json", {
        "evidence": "HOST", "rows_total": len(rows), "included_rows": adm["included_rows"],
        "rejected_rows": len(rejected), "included_by_family": adm["by_family"],
        "included_totals": adm["totals"],
        "rejection_policy": "identical to SCO-637 second panel: fail-closed ABI, no normalization"})
    study.dump(out / "results.json", {
        "evidence": "HOST",
        "scope": "SCO-826 deterministic in-corpus oversampling refit, k=1/2/4, native 16K",
        "determinism_gate": gate, "baseline_comparison": baseline_valid,
        "environment": {"python": sys.version, "tokenizers": tokenizers.__version__,
                        "platform": platform.platform(),
                        "script_sha256": study.sha(Path(__file__).read_bytes())},
        "oversample": stats,
        "mellum_panel2": {"measured": {k: mres[k]["bytes_per_token"]
                                       for k in ("prompt", "reference", "pooled")},
                          "recorded": RECORDED_MELLUM_PANEL2, "exact_match": mellum_match},
        "arms": [arm_compact(e, k1_dev_bpt) for e in arms_out],
        "verdict": {"criterion": "an arm overtakes Mellum on the second panel (pooled bytes/token) without losing more than 0.5% of k=1 dev bytes/token",
                    "k1_dev_bpt": k1_dev_bpt, "mellum_panel2_pooled": mellum_pooled,
                    "acceptable_arms": acceptable, "any_acceptable": bool(acceptable)},
        "outputs": {"arm_table": "arm_table_v1.csv", "manifest": "SHA256_MANIFEST.json"}})
    manifest = {p.relative_to(out).as_posix(): {"bytes": p.stat().st_size, "sha256": study.sha(p.read_bytes())}
                for p in sorted(out.rglob("*")) if p.is_file()}
    study.dump(out / "SHA256_MANIFEST.json", manifest)
    print("COMPLETE " + str(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--panel", default=PANEL)
    parser.add_argument("--abi", default=ABI)
    parser.add_argument("--mellum", default=MELLUM)
    parser.add_argument("--out", required=True)
    run(parser.parse_args())
