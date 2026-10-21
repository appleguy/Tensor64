#!/usr/bin/env python3
"""Byte-for-byte parity of `t64-pipeline-rust-v1 build-root` against g2_build_root_v1.py on a synthetic corpus.
Usage: test_build_root_rust_parity_v1.py --rust-binary BIN --scratch EMPTY_DIR [--docs N]
Generates its own 8192-vocab byte-level tokenizer and JSONL; no private data. Needs numpy + tokenizers (the oracle's imports)."""
import argparse, json, random, subprocess, sys
from pathlib import Path
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

HERE = Path(__file__).resolve().parent


def make_tokenizer(d: Path):
    d.mkdir(parents=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = ["the quick brown fox jumps over the lazy dog %d café naïve 日本語 😀" % i for i in range(300)]
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=500, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    from tokenizers import AddedToken
    tok.add_tokens([AddedToken(f"<|fill{i}|>", special=True) for i in range(8192 - tok.get_vocab_size())])
    assert tok.get_vocab_size() == 8192
    tok.save(str(d / "tokenizer.json"))


def make_corpus(final: Path, n: int, seed=7):
    final.mkdir(parents=True)
    rnd = random.Random(seed)
    words = "alpha beta gamma delta café naïve 日本語 😀 ́e \"quote\" back\\slash tab\there".split(" ")
    rows = []
    for pos in range(n):
        src = rnd.choice(["s0", "s1"])
        g = rnd.choice([None, "", "grp-é", "grp-b", "grp-c"])
        text = (" ".join(rnd.choice(words) for _ in range(rnd.randint(1, 40))) + rnd.choice(["", "\r\n  ", "\n\n", " "]))
        m = {"shard": rnd.choice(["a.parquet", "b.parquet"]), "row": rnd.choice([pos, None, "r%d" % pos, 1.5]), "origin_url": rnd.choice([None, "http://é/x"]),
             "host": "h", "title": rnd.choice([None, "T é"])}
        if rnd.random() < .8: m["edu_score"] = rnd.random() * 5
        if rnd.random() < .8: m["edu_int_score"] = rnd.randint(0, 5)
        if rnd.random() < .5: m["fasttext_score"] = rnd.random()
        if rnd.random() < .5: m["language_score"] = rnd.random()
        if rnd.random() < .1: m["persona_marker"] = True
        rows.append({"id": f"{src}:{pos}", "text": text, "meta": m, "source_group": g, "cluster": 0, "pos": pos})
    for r in rows:  # clusters point at 1-based earlier positions (or 0)
        if rnd.random() < .3: r["cluster"] = rnd.randint(1, n)
    half = n // 2
    for name, part in (("f1.jsonl", rows[:half]), ("f2.jsonl", rows[half:])):
        (final / name).write_text("".join(json.dumps(r, ensure_ascii=rnd.random() < .5) + "\n" for r in part), encoding="utf8")
    (final / "dedup_counts.json").write_text(json.dumps({"total": n}))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rust-binary", type=Path, required=True); ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--docs", type=int, default=9000); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.scratch.exists() and any(a.scratch.iterdir()): sys.exit("scratch must be empty")
    a.scratch.mkdir(parents=True, exist_ok=True)
    make_tokenizer(a.scratch / "tok"); make_corpus(a.scratch / "final", a.docs)
    reg = {"sources": [{"name": "s0", "license": "x", "revision": "r0"}, {"name": "s1", "license": "é", "revision": "r1"}],
           "shards": {"a.parquet": {"lfs_sha256": "aa" * 32}, "s1/b.parquet": {"lfs_sha256": "bb" * 32}, "b.parquet": {"lfs_sha256": "cc" * 32}},
           "policy": {"rule_module_sha256": "1" * 64, "marker_list_sha256": "2" * 64}}
    (a.scratch / "reg.json").write_text(json.dumps(reg))
    common = [str(a.scratch / "final"), None, str(a.scratch / "tok"), str(a.scratch / "reg.json"), "f1.jsonl", "f2.jsonl"]
    def cmd(out, extra=()):
        c = list(common); c[1] = str(out); return c + list(extra)
    py = subprocess.run([sys.executable, str(HERE.parent / "g2_build_root_v1.py")] + cmd(a.scratch / "py"), check=True, capture_output=True, text=True).stdout
    rs = subprocess.run([str(a.rust_binary), "build-root"] + cmd(a.scratch / "rs", ["--threads", str(a.threads)]), check=True, capture_output=True, text=True).stdout
    assert py == rs, (py, rs)
    names = sorted(p.name for p in (a.scratch / "py").iterdir())
    assert names == sorted(p.name for p in (a.scratch / "rs").iterdir()), "file sets differ"
    bad = [n for n in names if (a.scratch / "py" / n).read_bytes() != (a.scratch / "rs" / n).read_bytes()]
    assert not bad, f"byte differences: {bad}"
    r = subprocess.run([str(a.rust_binary), "build-root"] + cmd(a.scratch / "rs"), capture_output=True, text=True)
    assert r.returncode != 0 and "output exists" in r.stderr
    print("PARITY OK", py.strip(), "files:", len(names))


if __name__ == "__main__":
    main()
