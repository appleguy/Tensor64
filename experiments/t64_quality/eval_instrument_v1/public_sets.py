#!/usr/bin/env python3
"""Pinned public benchmark item sets for eval instrument v1 (ARC-Easy/Challenge, SciQ, PIQA, HellaSwag, CSQA, LAMBADA).

Every set is built from ONE file at ONE pinned Hugging Face dataset revision; the raw file's sha256 is pinned here and
checked against the hub's own object id. The parsed items (tokenizer-independent JSONL: id, stem, context, choices, gold,
view) are written outside the repo; the committed `public_sets_manifest_v1.json` records source revision, item counts,
view counts and the sha256 of every built set, so a later `verify` proves the items did not move.

Scoring form (cloze / ranked continuation, the form that has signal at small size): the gold continuation's bits per
byte (`nll_dump.score_choices`, span_bpb), plus accuracy by byte-normalised choice likelihood as a guard. Prompt formats
follow lm-evaluation-harness at the pinned commit in HARNESS_REF, except where DEVIATIONS says otherwise.

Roles (eval strategy note section 6, rule 4): each item carries a `view`, assigned by a fixed hash of its id: about 20%
`calibration` (choose scoring form and tolerances), the rest `locked` (opened once per pre-registered look).

usage:  public_sets.py fetch|build|verify|contain-export [--data-dir DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = Path("/Volumes/NVM/Tensor64-Private/working/eval_instrument_v1")
MANIFEST_PATH = HERE / "public_sets_manifest_v1.json"
SCHEMA = "t64-public-sets-manifest-v1"
BUILDER_VERSION = 1
VIEW_RULE = "int(sha256(item id).hexdigest()[:8], 16) % 5 == 0 -> calibration (about 20%), else locked"

HARNESS_REF = {
    "repo": "EleutherAI/lm-evaluation-harness",
    "commit": "d6de81643928d653435c431bae19945d41d32520",
    "commit_date": "2026-09-14",
    "files_sha256": {
        "lm_eval/tasks/hellaswag/utils.py": "07d23b60b28f2a4f658dcf8440623a63fe6644854ce9b846a114dde980dc1214",
        "lm_eval/tasks/hellaswag/hellaswag.yaml": "e9ef8ac3fed02bf283777d946ae76cbf906152e9c92533c9794e5a9dad78d1cf",
        "lm_eval/tasks/arc/arc_easy.yaml": "96da1d9efe1df88659481cedc13985cb347dc068554a2eae561303fa39bfab3f",
        "lm_eval/tasks/arc/arc_challenge.yaml": "682621c26ae24b1065a2d732460a55a8ef2b9f2544574431666c9309a9efd7bd",
        "lm_eval/tasks/sciq/sciq.yaml": "d0409dc9466fed64e908c45111489a73c4a004d6af9a968dc5d85228823696de",
        "lm_eval/tasks/piqa/piqa.yaml": "e874f7956ccac325b888d4a5dc600bad867b79fba2bd358fe8761ab8263270fb",
        "lm_eval/tasks/commonsense_qa/default.yaml": "61699aec6e95c719576ba0a74c05ac4b46c01afa070f902d5c4d7732a86a559b",
        "lm_eval/tasks/lambada/lambada_openai.yaml": "96dee2fe378666b6b5411958a25ad5c83f5b43eb6b3c830f4b0fd485f9adb6a5",
    },
}

# name -> pin of the single raw file the set is built from
SOURCES = {
    "arc_easy": dict(repo="allenai/ai2_arc", revision="210d026faf9955653af8916fad021475a3f00453",
                     file="ARC-Easy/test-00000-of-00001.parquet", split="test", size=346257,
                     sha256="4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177", license="CC-BY-SA-4.0"),
    "arc_challenge": dict(repo="allenai/ai2_arc", revision="210d026faf9955653af8916fad021475a3f00453",
                          file="ARC-Challenge/test-00000-of-00001.parquet", split="test", size=203808,
                          sha256="62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9", license="CC-BY-SA-4.0"),
    "sciq_cb": dict(repo="allenai/sciq", revision="2c94ad3e1aafab77146f384e23536f97a4849815",
                    file="data/test-00000-of-00001.parquet", split="test", size=342808,
                    sha256="3a719356a29b127fc54ef3c7f51a034db4bd105d5717215e8c85d2aa58d60667",
                    license="CC-BY-NC-3.0 (evaluation use only, items are not redistributed)"),
    "piqa": dict(repo="baber/piqa", revision="142f6d7367fd9877f0fb3b5734ea6a545f54cdd1",
                 file="piqa_validation.parquet", split="validation", size=299694,
                 sha256="2b17ee1215b1ceb2ddabf4c90a05c5a8b833bef9d207960f57d111c43a2080f3",
                 license="unknown (the mirror states none; research benchmark, items are not redistributed)",
                 mirror_of="ybisk/piqa (official PIQA dev split; the official hub repo is a loading script only; "
                           "lm-evaluation-harness at the pinned commit also reads this mirror)"),
    "hellaswag": dict(repo="Rowan/hellaswag", revision="218ec52e09a7e7462a5400043bb9a69a41d06b76",
                      file="data/validation-00000-of-00001.parquet", split="validation", size=6315951,
                      sha256="899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
                      license="MIT per upstream repository (no license tag on the hub page)"),
    "csqa": dict(repo="tau/commonsense_qa", revision="94630fe30dad47192a8546eb75f094926d47e155",
                 file="data/validation-00000-of-00001.parquet", split="validation", size=160240,
                 sha256="bdbd9bf9cc4d2349b24901038b2ab2f58e10e4e507ad2fd425dca55cd3cb6660", license="MIT"),
    "lambada": dict(repo="EleutherAI/lambada_openai", revision="900124bf3b8235c6daf21033af9948b3f07346c4",
                    file="data/lambada_test.jsonl", split="test", size=1819752,
                    sha256="4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226", license="MIT"),
}
SET_NAMES = list(SOURCES)

PROMPTS = {
    "arc_easy": "context 'Question: {question}\\nAnswer:'; choices = the answer texts (lm-eval arc_easy)",
    "arc_challenge": "same as arc_easy (lm-eval arc_challenge includes arc_easy)",
    "sciq_cb": "context 'Question: {question}\\nAnswer:'; choices = [distractor1, distractor2, distractor3, correct_answer]",
    "piqa": "context 'Question: {goal}\\nAnswer:'; choices = [sol1, sol2] (lm-eval piqa)",
    "hellaswag": "lm-eval hellaswag: context = preprocess(activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize()); "
                 "choices = preprocess(endings)",
    "csqa": "context 'Question: {question}\\nAnswer:'; choices = the five answer texts",
    "lambada": "lm-eval lambada_openai: context = text without its last space-separated word; one choice = that word",
}
DEVIATIONS = {
    "sciq_cb": "closed-book: the support passage lm-eval puts before the question is omitted, because the student "
               "context is 128 tokens (left truncation would cut the passage arbitrarily); renamed sciq_cb",
    "csqa": "cloze scoring of the answer text; lm-eval's csqa lists the five options and scores the letter A-E, a form "
            "a small model cannot use",
    "piqa": "validation split (labels of the test split are hidden upstream), as lm-eval",
    "hellaswag": "validation split (test labels hidden upstream), as lm-eval",
}


# ---------------------------------------------------------------------------------------------------------------- utils
def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def view_of(item_id: str) -> str:
    return "calibration" if int(hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:8], 16) % 5 == 0 else "locked"


def raw_path(data_dir: Path, name: str) -> Path:
    return Path(data_dir) / "public_raw" / name / Path(SOURCES[name]["file"]).name


def set_path(data_dir: Path, name: str) -> Path:
    return Path(data_dir) / "sets" / f"public_{name}.jsonl"


def read_rows(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


# ------------------------------------------------------------------------------------------------------------- parsers
def _item(name: str, uid, category: str, stem: str, context: str, choices: list[str], gold: int) -> dict:
    if not choices or not 0 <= gold < len(choices) or any(not isinstance(c, str) or not c.strip() for c in choices):
        raise ValueError(f"{name}/{uid}: bad choices {choices!r} gold {gold!r}")
    iid = f"{name}/{uid}"
    return {"id": iid, "set": name, "source": name, "category": category, "stem": stem, "context": context,
            "choices": list(choices), "gold": int(gold), "answer": choices[gold], "view": view_of(iid)}


def _qa_context(q: str) -> str:
    return f"Question: {q}\nAnswer:"


def parse_arc(name: str, rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        ch = r["choices"]
        out.append(_item(name, r["id"], name, r["question"], _qa_context(r["question"]), list(ch["text"]),
                         list(ch["label"]).index(r["answerKey"])))
    return out


def parse_sciq(name: str, rows: list[dict]) -> list[dict]:
    return [_item(name, f"{i:04d}", name, r["question"], _qa_context(r["question"]),
                  [r["distractor1"], r["distractor2"], r["distractor3"], r["correct_answer"]], 3)
            for i, r in enumerate(rows)]


def parse_piqa(name: str, rows: list[dict]) -> list[dict]:
    return [_item(name, f"{i:04d}", name, r["goal"], _qa_context(r["goal"]), [r["sol1"], r["sol2"]], int(r["label"]))
            for i, r in enumerate(rows)]


def hs_preprocess(text: str) -> str:  # verbatim lm_eval/tasks/hellaswag/utils.py at HARNESS_REF
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def parse_hellaswag(name: str, rows: list[dict]) -> list[dict]:
    out = []
    for i, r in enumerate(rows):  # upstream `ind` is a string and repeats across the in-domain / zero-shot halves
        ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
        query = hs_preprocess(r["activity_label"] + ": " + ctx)
        out.append(_item(name, f"{i:05d}", r.get("split_type") or name, query, query,
                         [hs_preprocess(e) for e in r["endings"]], int(r["label"])))
    return out


def parse_csqa(name: str, rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        ch, q = r["choices"], r["question"].strip()
        out.append(_item(name, r["id"], name, q, _qa_context(q), list(ch["text"]), list(ch["label"]).index(r["answerKey"])))
    return out


def parse_lambada(name: str, rows: list[dict]) -> list[dict]:
    out = []
    for i, r in enumerate(rows):
        words = r["text"].split(" ")
        out.append(_item(name, f"{i:04d}", name, r["text"], " ".join(words[:-1]), [words[-1]], 0))
    return out


PARSERS = {"arc_easy": parse_arc, "arc_challenge": parse_arc, "sciq_cb": parse_sciq, "piqa": parse_piqa,
           "hellaswag": parse_hellaswag, "csqa": parse_csqa, "lambada": parse_lambada}


def build_set(data_dir: Path, name: str) -> list[dict]:
    p = raw_path(data_dir, name)
    got = file_sha256(p)
    if got != SOURCES[name]["sha256"]:
        raise ValueError(f"{name}: raw file {p} sha256 {got} != pinned {SOURCES[name]['sha256']}")
    items = PARSERS[name](name, read_rows(p))
    if len({i["id"] for i in items}) != len(items):
        raise ValueError(f"{name}: duplicate item ids")
    return items


def dumps_items(items: list[dict]) -> bytes:
    return "".join(json.dumps(i, ensure_ascii=False, sort_keys=True) + "\n" for i in items).encode("utf-8")


def set_stats(items: list[dict]) -> dict:
    n_ch = [len(i["choices"]) for i in items]
    views = {v: sum(1 for i in items if i["view"] == v) for v in ("calibration", "locked")}
    return {"items": len(items), "views": views, "choices_min": min(n_ch), "choices_max": max(n_ch),
            "chance_accuracy": None if max(n_ch) == 1 else sum(1 / c for c in n_ch) / len(n_ch),
            "gold_answer_bytes": sum(len((" " + i["answer"]).encode("utf-8")) for i in items)}


def manifest_entry(name: str, items: list[dict]) -> dict:
    src = SOURCES[name]
    e = {"source": {k: v for k, v in src.items() if k not in ("license", "mirror_of")},
         "license": src["license"], "prompt": PROMPTS[name], "set_file": f"public_{name}.jsonl",
         "set_sha256": hashlib.sha256(dumps_items(items)).hexdigest(), **set_stats(items)}
    if "mirror_of" in src:
        e["source"]["mirror_of"] = src["mirror_of"]
    if name in DEVIATIONS:
        e["deviation_from_harness"] = DEVIATIONS[name]
    return e


def build_manifest(data_dir: Path, write_sets: bool) -> dict:
    sets = {}
    for name in SET_NAMES:
        items = build_set(data_dir, name)
        if write_sets:
            sp = set_path(data_dir, name)
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_bytes(dumps_items(items))
        sets[name] = manifest_entry(name, items)
    return {"schema": SCHEMA, "builder_version": BUILDER_VERSION, "view_rule": VIEW_RULE, "harness_reference": HARNESS_REF,
            "pin_check": "on 2026-10-25 every raw file's sha256 was compared by hand with the hub's own LFS object id at "
                         "the pinned revision (api/datasets/<repo>/revision/<rev>?blobs=true); all seven matched",
            "scoring": "gold continuation bits per byte (span_bpb) primary; accuracy by byte-normalised choice likelihood "
                       "(strict: ties are wrong) as a guard; LAMBADA has one choice so only bits per byte",
            "sets": sets}


# ---------------------------------------------------------------------------------------------------------- commands
def cmd_fetch(data_dir: Path) -> None:
    for name in SET_NAMES:
        p = raw_path(data_dir, name)
        if p.exists() and file_sha256(p) == SOURCES[name]["sha256"]:
            print(f"{name}: present, hash ok")
            continue
        s = SOURCES[name]
        url = f"https://huggingface.co/datasets/{s['repo']}/resolve/{s['revision']}/{s['file']}"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
            f.write(r.read())
        if file_sha256(tmp) != s["sha256"]:
            tmp.unlink()
            raise ValueError(f"{name}: downloaded file does not match the pinned sha256")
        tmp.rename(p)
        print(f"{name}: fetched {s['size']} bytes, hash ok")


def cmd_verify(data_dir: Path) -> int:
    committed = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    fresh = build_manifest(data_dir, write_sets=False)
    bad = [n for n in SET_NAMES if committed["sets"].get(n) != fresh["sets"][n]]
    for n in SET_NAMES:
        print(f"{n}: {'OK' if n not in bad else 'MISMATCH'} items {fresh['sets'][n]['items']}")
    return 1 if bad or committed["view_rule"] != VIEW_RULE or committed["harness_reference"] != HARNESS_REF else 0


def contain_rows(items: list[dict]) -> list[dict]:
    """Two rows per item for the containment tool: the question stem, and the stem with its gold answer."""
    rows = []
    for i in items:
        rows.append({"id": i["id"] + "#stem", "text": i["stem"]})
        rows.append({"id": i["id"] + "#gold", "text": i["stem"] + " " + i["answer"]})
    return rows


def cmd_contain_export(data_dir: Path, out_dir: Path) -> None:
    """Write <set>.jsonl rows {id, text} for `contain -mode exact` (and 8-gram shingles). Includes BLiMP sentences."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in SET_NAMES:
        items = [json.loads(l) for l in set_path(data_dir, name).read_text(encoding="utf-8").splitlines()]
        rows = contain_rows(items)
        (out_dir / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{name}: {len(rows)} rows")
    blimp = data_dir / "sets" / "blimp.jsonl"
    if blimp.exists():
        rows = []
        for l in blimp.read_text(encoding="utf-8").splitlines():
            b = json.loads(l)
            rows.append({"id": b["id"] + "#good", "text": b["good"]})
            rows.append({"id": b["id"] + "#bad", "text": b["bad"]})
        (out_dir / "blimp.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"blimp: {len(rows)} rows")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["fetch", "build", "verify", "contain-export"])
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--manifest-out", type=Path, default=MANIFEST_PATH, help="build: where to write the manifest")
    ap.add_argument("--out-dir", type=Path, default=None, help="contain-export: default <data-dir>/contain_inputs")
    a = ap.parse_args()
    if a.command == "fetch":
        cmd_fetch(a.data_dir)
    elif a.command == "build":
        m = build_manifest(a.data_dir, write_sets=True)
        a.manifest_out.write_text(json.dumps(m, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        for n, e in m["sets"].items():
            print(f"{n}: {e['items']} items, views {e['views']}, set sha256 {e['set_sha256'][:16]}")
    elif a.command == "verify":
        sys.exit(cmd_verify(a.data_dir))
    else:
        cmd_contain_export(a.data_dir, a.out_dir or a.data_dir / "contain_inputs")


if __name__ == "__main__":
    main()
