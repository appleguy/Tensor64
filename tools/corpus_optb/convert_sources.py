#!/usr/bin/env python3
"""Convert downloaded option-B sources to JSONL ({"text": ...}) for corpus_optb.
usage: convert_sources.py SRC_DIR OUT_DIR NAME [max_rows]
NAME: simplewiki wikinews soda tinystories_v2 cosmopedia_stories nemotron_factseeking dolly
Needs pyarrow (flux: PYTHONPATH=/home/tech/optb-pylib).
"""
import json, os, random, sys

SRC, OUT, NAME = sys.argv[1], sys.argv[2], sys.argv[3]
MAXN = int(sys.argv[4]) if len(sys.argv) > 4 else None
os.makedirs(OUT, exist_ok=True)
out = open(os.path.join(OUT, NAME + ".jsonl"), "w", encoding="utf-8")
n = 0
rnd = random.Random(1996)


def emit(text):
    global n
    out.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    n += 1
    return MAXN is not None and n >= MAXN


def parquet_rows(path, cols, batch=20000):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    for b in pf.iter_batches(batch_size=batch, columns=cols):
        d = b.to_pydict()
        for i in range(b.num_rows):
            yield {c: d[c][i] for c in cols}


def main():
    global n
    if NAME == "simplewiki":
        for r in parquet_rows(f"{SRC}/simplewiki/train.parquet", ["title", "text"]):
            t = r["title"]
            if t.startswith("List of") or t.startswith("Lists of") or "may refer to" in r["text"][:400] or "may mean" in r["text"][:400]:
                continue
            if emit(r["text"]):
                return
    elif NAME == "wikinews":
        for r in parquet_rows(f"{SRC}/wikinews/train.parquet", ["title", "text"]):
            if emit(r["title"].strip() + "\n\n" + r["text"].strip()):
                return
    elif NAME == "soda":
        for r in parquet_rows(f"{SRC}/soda/train.parquet", ["narrative", "dialogue", "speakers"]):
            if rnd.random() > 0.30:  # subsample: SODA budget is ~0.1B tokens of ~0.4B available
                continue
            d, s = r["dialogue"], r["speakers"]
            if not d or not s or len(d) != len(s) or len(d) < 2:
                continue
            lines = [f"{sp}: {u.strip()}" for sp, u in zip(s, d)]
            if emit(r["narrative"].strip() + "\n\n" + "\n".join(lines)):
                return
    elif NAME == "tinystories_v2":
        for i in range(1, 28):
            buf = open(f"{SRC}/tinystories_v2/part{i}.txt", encoding="utf-8", errors="replace").read()
            for st in buf.split("<|endoftext|>"):
                st = st.strip()
                if st and emit(st):
                    return
    elif NAME == "cosmopedia_stories":
        # young-audience / shorter part: young_children stories, plus any story <= 500 source tokens
        import glob
        for f in sorted(glob.glob(f"{SRC}/cosmopedia_stories/train-*.parquet")):
            for r in parquet_rows(f, ["text", "audience", "format", "text_token_length"]):
                if r["audience"] == "young_children" or int(r["text_token_length"]) <= 500:
                    if emit(r["text"].strip()):
                        return
    elif NAME == "nemotron_factseeking":
        import glob
        for f in sorted(glob.glob(f"{SRC}/nemotron_factseeking/part_*.parquet")):
            for r in parquet_rows(f, ["text", "license"], batch=50000):
                if r["license"] != "cc-by-4.0" or rnd.random() > 0.125:  # 1-in-8 subsample of 16M rows
                    continue
                if emit(r["text"].strip()):
                    return
    elif NAME == "dolly":
        for line in open(f"{SRC}/mac_copies/dolly/databricks-dolly-15k.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r.get("context"):
                continue
            if emit(r["instruction"].strip() + "\n\n" + r["response"].strip()):
                return
    else:
        raise SystemExit("unknown " + NAME)


main()
out.close()
print(NAME, n)
