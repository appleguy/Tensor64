"""CPU-only, source-pinned ASCII 16K candidate construction and paired comparison.

Runs on WRX80 against the existing PRIVATE 713 ASCII train-role excerpts.
Never writes raw examples or token IDs. No inference, GPU use, or student promotion.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(r"F:\Tensor64-TeacherEval\TOKENIZER_COMPARISON_ASCII_20261101")
SOURCES = Path(r"F:\Tensor64-TeacherEval\GROOT_NEMOTRON_COMPARE_20261101\TOKENIZERS_AND_TEMPLATES_V1")
OUT = ROOT / "ASCII_16K_CANDIDATES_V1"
CORPUS = ROOT / "ascii_only_train_role_713.jsonl"
ULTRA = Path(r"E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json")
EOS, PAD = "<|endoftext|>", "<|pad|>"
CORPUS_HASH = "d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00"
EXPECTED = {
    "Ultra16K": (ULTRA, "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"),
    "Nemotron": (SOURCES / "Nemotron_3_5_BF16/tokenizer.json", "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"),
    "LFM25": (ROOT / "LFM25_8B/tokenizer.json", "695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41"),
    "QwenGroot": (SOURCES / "Groot_BF16/tokenizer.json", "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
    "Ling": (ROOT / "Ling3tiny/tokenizer.json", "40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60"),
}
SEED, NBOOT = 20261101, 5000

# GPT-2 ByteLevel alphabet. Printable token glyphs such as Ġ are NOT UTF-8
# characters for the purpose of this policy. Inverse-decode to raw bytes.
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
cs = bs.copy()
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + len(cs) - 188)
BYTE_TO_GLYPH = dict(zip(bs, map(chr, cs)))
GLYPH_TO_BYTE = {v: k for k, v in BYTE_TO_GLYPH.items()}
assert len(BYTE_TO_GLYPH) == len(GLYPH_TO_BYTE) == 256
assert set(BYTE_TO_GLYPH) == set(range(256))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def piece_bytes(glyph):
    try:
        return bytes(GLYPH_TO_BYTE[c] for c in glyph)
    except KeyError:
        return None


def merged_ascii(glyph):
    b = piece_bytes(glyph)
    return b is not None and len(b) >= 2 and all(c < 128 for c in b)


def parse_merge(row):
    if isinstance(row, str):
        a = row.split(" ", 1)
    elif isinstance(row, list):
        a = row
    else:
        raise ValueError("Unrecognized BPE merge row")
    if len(a) != 2:
        raise ValueError("Malformed BPE merge row")
    return a


def ordinary_vocab_bytes(doc):
    special_ids = {int(t["id"]) for t in doc.get("added_tokens", [])}
    return {b for glyph, idx in doc["model"]["vocab"].items()
            if idx not in special_ids
            if (b := piece_bytes(glyph)) is not None and b}


def validate_child(doc, retained, selected):
    vocab = doc["model"]["vocab"]
    if len(vocab) != 16384 or set(vocab.values()) != set(range(16384)):
        raise ValueError("Student IDs not exactly continuous [0, 16384)")
    if vocab.get(EOS) != 0 or vocab.get(PAD) != 1:
        raise ValueError("EOS0/PAD1 violated")
    if len(doc.get("added_tokens", [])) != 2 or {x["content"] for x in doc["added_tokens"]} != {EOS, PAD}:
        raise ValueError("Teacher specials leaked")
    if {x["id"] for x in doc["added_tokens"]} != {0, 1}:
        raise ValueError("Special IDs mutated")
    if len(retained) != 16126 or len(selected) != 16382:
        raise ValueError("Wrong learned merge budget")
    if not set(BYTE_TO_GLYPH.values()).issubset(selected):
        raise ValueError("Missing base byte symbol")
    for glyph in selected:
        raw = piece_bytes(glyph)
        if raw is None or (len(raw) > 1 and any(x >= 128 for x in raw)):
            raise ValueError("Forbidden non-ASCII learned piece")
    closed = set(BYTE_TO_GLYPH.values())
    for row in retained:
        a, b = parse_merge(row)
        if a not in closed or b not in closed or not merged_ascii(a+b):
            raise ValueError("Merge dependency / ASCII failure")
        closed.add(a+b)
    if closed != selected:
        raise ValueError("Selected vocab does not match merge closure")
    return True


def build_candidate(parent):
    if parent["model"]["type"] != "BPE":
        raise ValueError("Not a BPE source")
    pv = parent["model"]["vocab"]
    base = set(BYTE_TO_GLYPH.values())
    if not base.issubset(pv) or len(base) != 256:
        raise ValueError("Source lacks full ByteLevel alphabet")
    selected = set(base)
    retained, scanned, skipped_nonascii, skipped_dep = [], 0, 0, 0
    first_nonascii = None
    teacher_specials = {x["content"] for x in parent.get("added_tokens", [])}
    for rank, row in enumerate(parent["model"]["merges"]):
        a, b = parse_merge(row)
        out = a+b
        if not merged_ascii(out):
            skipped_nonascii += 1
            if first_nonascii is None:
                first_nonascii = rank
            continue
        scanned += 1
        if a not in selected or b not in selected or out not in pv:
            skipped_dep += 1
            continue
        if out in selected:
            continue
        if out in teacher_specials or out in (EOS, PAD):
            raise ValueError("Teacher or student control formed by merge")
        retained.append(row)
        selected.add(out)
        if len(retained) == 16126:
            break
    if len(retained) != 16126:
        raise ValueError(f"Source yields only {len(retained)} ASCII reachable merges")
    ordered = sorted(selected, key=lambda x: pv[x])
    if len(ordered) != 16382 or len(set(ordered)) != 16382:
        raise ValueError("Candidate ordinary vocab length mismatch")
    child = copy.deepcopy(parent)
    child["model"]["vocab"] = {EOS: 0, PAD: 1, **{g: i+2 for i, g in enumerate(ordered)}}
    child["model"]["merges"] = retained
    child["model"]["unk_token"] = None
    child["added_tokens"] = [
        {"id": i, "content": t, "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True}
        for i, t in enumerate([EOS, PAD])
    ]
    child["padding"] = None
    child["truncation"] = None
    child["post_processor"] = None
    # Teacher NFC is lossy on decomposed Unicode. The student is required to
    # preserve all UTF-8 bytes, even though this study's metrics are ASCII.
    # Record the change; never claim Unicode-level native teacher equivalence.
    old_normalizer = child.get("normalizer")
    child["normalizer"] = None
    validate_child(child, retained, selected)
    tok = Tokenizer.from_str(json.dumps(child, ensure_ascii=False))
    if tok.get_vocab_size(with_added_tokens=True) != 16384:
        raise ValueError("Serialized tokenizer model width differs")
    if tok.token_to_id(EOS) != 0 or tok.token_to_id(PAD) != 1:
        raise ValueError("Special ID mismatch at runtime")
    info = {
        "source_merge_count": len(parent["model"]["merges"]),
        "first_forbidden_merge_rank": first_nonascii,
        "rejected_non_ascii_merges_seen": skipped_nonascii,
        "rejected_dependency_or_missing": skipped_dep,
        "last_source_merge_rank_scanned": scanned+skipped_nonascii+skipped_dep-1,
        "ordinary_pieces": 16382, "byte_bases": 256, "learned_merges": 16126,
        "EOS_id": 0, "PAD_id": 1, "ignore_merges": parent["model"].get("ignore_merges"),
        "source_normalizer": old_normalizer,
        "student_normalizer": None,
        "normalizer_identical_to_teacher": old_normalizer is None,
        "strict_source_teacher_merge_prefix": False,
        "ICLR_ordered_prefix_fast_scoring_proven": False,
        "initial_student_embeddings_remap_required": True,
    }
    return child, tok, info


def encode_exact(tok, doc, text):
    native = tok.encode(text, add_special_tokens=False)
    specials = {int(t["id"]) for t in doc.get("added_tokens", [])}
    if set(native.ids) & specials:
        raise ValueError("Input produced control ID")
    pieces = [piece_bytes(tok.id_to_token(i)) for i in native.ids]
    if not pieces or any(x is None or not x for x in pieces):
        raise ValueError("Non-bytelevel emitted symbol")
    if b"".join(pieces) != text.encode("utf-8"):
        raise ValueError("Encoded native byte pieces do not round-trip")
    if tok.decode(native.ids, skip_special_tokens=False) != text:
        raise ValueError("Decoder normalization/roundtrip changed text")
    return pieces


def endpoints(pieces):
    return set(itertools.accumulate(map(len, pieces)))


def metric(rows, group):
    n = [x for x in rows if group == "all" or x["split"] == group]
    if not n:
        raise ValueError("Empty source split")
    a = np.array([x["a"] for x in n], dtype=np.float64)
    s = np.array([x["s"] for x in n], dtype=np.float64)
    t = np.array([x["t"] for x in n], dtype=np.float64)
    o = np.array([x["o"] for x in n], dtype=np.float64)
    size = np.array([x["bytes"] for x in n], dtype=np.float64)
    return dict(docs=len(n), ASCII_bytes=int(size.sum()),
                student_tokens=int(s.sum()), teacher_tokens=int(t.sum()),
                student_boundary_coverage=float(a.sum()/s.sum()),
                teacher_boundary_retention=float(a.sum()/t.sum()),
                teacher_occurrence_exact=float(o.sum()/t.sum()),
                bytes_per_student_token=float(size.sum()/s.sum()),
                teacher_tokens_per_student=float(t.sum()/s.sum()))


def paired_ci(candidate_rows, control_rows, group):
    a = [(x["a"], x["s"]) for x in candidate_rows if group=="all" or x["split"]==group]
    b = [(x["a"], x["s"]) for x in control_rows if group=="all" or x["split"]==group]
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("Unpaired bootstrap cohort")
    aa, sa = np.array(a, dtype=float).T
    bb, sb = np.array(b, dtype=float).T
    ix = np.random.default_rng(SEED).integers(0,len(a),size=(NBOOT,len(a)))
    diff = aa[ix].sum(axis=1)/sa[ix].sum(axis=1) - bb[ix].sum(axis=1)/sb[ix].sum(axis=1)
    return [float(x) for x in np.percentile(diff,[2.5,97.5])]


def main():
    if (OUT/"COMPARISON_ASCII16K_V1.json").exists():
        raise FileExistsError("Create-only result; never overwrite")
    if sha(CORPUS) != CORPUS_HASH:
        raise ValueError("Original private ASCII source hash drift")
    docs = [json.loads(x) for x in CORPUS.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(docs) != 713 or sum(x["diagnostic_split"]=="design" for x in docs)!=567 or sum(x["diagnostic_split"]=="holdout" for x in docs)!=146:
        raise ValueError("Original cohort or partition changed")
    if any(x["source_role"]!="train" or not x["text"].isascii() for x in docs):
        raise ValueError("Dataset role or ASCII eligibility drift")
    parents, teachers = {}, {}
    for name,(path,digest) in EXPECTED.items():
        if sha(path) != digest:
            raise ValueError("Pinned source drift: "+name)
        parents[name] = json.loads(path.read_text(encoding="utf-8"))
        teachers[name] = Tokenizer.from_file(str(path))
    candidates = {"UltraControl": (parents["Ultra16K"], teachers["Ultra16K"], {"frozen_original": True})}
    for name in ("Nemotron","LFM25","QwenGroot","Ling"):
        candidates[name] = build_candidate(parents[name])
    # Explicit negative policy test, including the GPT-2 glyph for raw byte 0x80.
    if merged_ascii(BYTE_TO_GLYPH[0x80] + BYTE_TO_GLYPH[0x41]):
        raise AssertionError("Negative high-byte policy test failed")
    fixtures = ["e\u0301", "\u00e9", "\u6771\u4eac", "\U0001f680", "ma\u00f1ana",
                "x\n  y\r\n", "a\tb", "A\x00B", "https://example.org/q?a=%2B"]
    # The frozen Ultra is a historical control and NOT an ASCII-policy compliant
    # replacement; new candidates alone must pass byte-level OOD losslessness.
    for name,(doc,tok,info) in candidates.items():
        if name == "UltraControl":
            continue
        for text in fixtures:
            encode_exact(tok,doc,text)
    # Both teacher and candidate tokenization are done on the exact same rows.
    all_ordinary={key:ordinary_vocab_bytes(parent) for key,parent in parents.items()}
    encoded_teachers={}
    for teacher in ("Nemotron","LFM25","QwenGroot","Ling"):
        encoded_teachers[teacher]=[encode_exact(teachers[teacher],parents[teacher],x["text"]) for x in docs]
    encoded_students={}
    for candidate,(doc,tok,info) in candidates.items():
        encoded_students[candidate]=[encode_exact(tok,doc,x["text"]) for x in docs]
        if len(encoded_students[candidate]) != 713:
            raise ValueError("Student corpus failure")
    results={}
    for candidate,(child,tok,info) in candidates.items():
        v=ordinary_vocab_bytes(child)
        by_teacher={}
        for teacher in encoded_teachers:
            rows=[]
            for i,row in enumerate(docs):
                student=encoded_students[candidate][i]
                tp=encoded_teachers[teacher][i]
                rows.append({"split":row["diagnostic_split"],"bytes":len(row["text"]),
                             "a":len(endpoints(student)&endpoints(tp)),"s":len(student),
                             "t":len(tp),"o":sum(piece in v for piece in tp)})
            by_teacher[teacher]={
                "all":metric(rows,"all"), "design":metric(rows,"design"),
                "holdout":metric(rows,"holdout"),
                "ordinary_vocab_overlap":len(v&all_ordinary[teacher])/len(v),
            }
            if candidate!="UltraControl":
                control=[]
                for i,row in enumerate(docs):
                    sp=encoded_students["UltraControl"][i]
                    tp=encoded_teachers[teacher][i]
                    control.append({"split":row["diagnostic_split"],"s":len(sp),
                                    "a":len(endpoints(sp)&endpoints(tp))})
                for group in ("all","holdout"):
                    by_teacher[teacher][group]["paired_boot95_coverage_delta_vs_Ultra"]=paired_ci(rows,control,group)
                    by_teacher[teacher][group]["coverage_delta_vs_Ultra"]=(
                        by_teacher[teacher][group]["student_boundary_coverage"]-
                        metric([{"split":docs[i]["diagnostic_split"],"a":control[i]["a"],"s":control[i]["s"],"t":rows[i]["t"],"o":rows[i]["o"],"bytes":rows[i]["bytes"]} for i in range(713)],group)["student_boundary_coverage"])
        results[candidate]={"construction":info,"teachers":by_teacher}
    # Only aggregates and source hashes may leave the WRX private source.
    OUT.mkdir(parents=True,exist_ok=True)
    hashes={}
    for name,(child,tok,info) in candidates.items():
        if name=="UltraControl":continue
        filename=OUT/(name+"_ASCII16K_UNTRAINED.tokenizer.json")
        with filename.open("x",encoding="utf-8") as f:
            json.dump(child,f,ensure_ascii=False,sort_keys=True)
            f.write("\n")
        if Tokenizer.from_file(str(filename)).get_vocab_size(with_added_tokens=True)!=16384:
            raise ValueError("Reader-from-file failed: "+name)
        hashes[name]=sha(filename)
    report={
        "schema":"tensor64-ascii-constrained-16k-paired-source-study-v1",
        "run_host":"WRX80","GPU_used":False,"new_model_training":False,
        "source_role":"train-only, source-family-disjoint validation NOT done",
        "source_sha256":CORPUS_HASH,"source_doc_count":713,
        "design_docs":567,"diagnostic_docs":146,"diagnostic_not_clean_heldout":True,
        "original_tokenizers_sha256":{k:v[1] for k,v in EXPECTED.items()},
        "candidate_tokenizer_sha256":hashes,
        "normalizer_policy":"strip source normalization where present to guarantee lossless raw UTF-8; teacher equivalence only audited for ASCII",
        "exact_scoring_prefix_theorem_applicable":False,
        "all_new_student_heads_require_reinitialization_or_verified_remap":True,
        "source_training_approved":False,
        "results":results,
        "bootstrap_draws":NBOOT,"bootstrap_seed":SEED,
        "no_private_text_or_token_ids_exported":True,
        "retention":"keep original source and candidates at least through 2026-11-30",
    }
    path=OUT/"COMPARISON_ASCII16K_V1.json"
    with path.open("x",encoding="utf-8") as f:
        json.dump(report,f,sort_keys=True,indent=2,ensure_ascii=False)
        f.write("\n")
    if json.loads(path.read_text(encoding="utf-8"))!=report:
        raise IOError("Readback drift")
    print("RESULT", json.dumps({"report_sha":sha(path),"report_path":str(path),
                                 "candidate_hashes":hashes,
                                 "round_trip_docs":713,"source_sha":CORPUS_HASH,
                                 "metrics":{name:{teacher:{
                                    "C_s":round(val["all"]["student_boundary_coverage"],6),
                                    "bytes_per_token":round(val["all"]["bytes_per_student_token"],4),
                                    "coverage_delta":round(val["all"].get("coverage_delta_vs_Ultra",0),6)}
                                    for teacher,val in row["teachers"].items()}
                                    for name,row in results.items()}},sort_keys=True))
if __name__=="__main__":
    main()
