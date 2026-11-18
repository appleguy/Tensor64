"""Audit confirmed llama_prefill_topk JSONL next-ID rows against source documents.

Reports byte-boundary coverage and same-byte token support, not event-exact KD:
neither a byte-vocab match nor a standalone encode constrains how either
tokenizer segments counterfactual continuations in context.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from tokenizers import Tokenizer

from experiments.g2b_sft_design.kd_cache_qwen import byte_decoder


def byte_vocab(config):
    if config["model"]["type"] != "BPE" or config["decoder"]["type"] != "ByteLevel":
        raise ValueError("expected ByteLevel BPE")
    added = {t["id"] for t in config["added_tokens"]}
    decoder = byte_decoder()
    out = {}
    for string, token in config["model"]["vocab"].items():
        if token not in added:
            out[token] = bytes(decoder[c] for c in string)
    return out


def starts(ids, vocab, raw):
    cursor, offsets = 0, []
    for token in ids:
        part = vocab.get(token)
        if not part or not raw.startswith(part, cursor):
            raise ValueError("token bytes do not exactly partition source")
        offsets.append(cursor)
        cursor += len(part)
    if cursor != len(raw):
        raise ValueError("token bytes end before source")
    return offsets


def confirmed_rows(record, source_ids):
    ids, top, lp = (record[k] for k in ("ids", "top_ids", "top_lp"))
    if not (record["n"] == len(ids) == len(top) == len(lp)) or ids != source_ids:
        raise ValueError("not a full next-ID scorer record bound to this source")
    for c, l in zip(top, lp, strict=True):
        if len(c) != 32 or len(l) != 32 or len(set(c)) != 32:
            raise ValueError("expected 32 distinct candidates and 32 logprobs")
        p = [math.exp(x) for x in l]
        mass = sum(p)
        if not (0 < mass <= 1.002 and all(math.isfinite(x) and x <= 0 for x in l)):
            raise ValueError("invalid rounded logprob row")
        yield c, p, mass


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit(cache, docs, teacher, students):
    texts = {}
    with docs.open(encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in texts:
                raise ValueError("duplicate source ID")
            texts[r["id"]] = r["text"]

    def load(path):
        return Tokenizer.from_file(str(path)), byte_vocab(json.loads(path.read_text()))

    tt, tv = load(teacher)
    arms = []
    for student in students:
        st, sv = load(student)
        arms.append((st, sv, set(sv.values()),
                     dict(student_positions=0, common=0, token_byte_mass=0.,
                          token_byte_top32_share=0., legacy_shift_common=0,
                          legacy_shift_token_byte_top32_share=0.)))
    count = correct_hits = shifted_hits = doc_count = 0
    seen = set()
    total_mass = 0.
    with cache.open(encoding="utf8") as f:
        for line in f:
            rec = json.loads(line)
            rid = rec["id"]
            if rid in seen:
                raise ValueError("duplicate scorer ID")
            seen.add(rid)
            try:
                text = texts[rid]
                raw = text.encode("utf8")
                ids = tt.encode(text, add_special_tokens=False).ids
                ts = starts(ids, tv, raw)
                paths = []
                for st, sv, vs, r in arms:
                    ss = starts(st.encode(text, add_special_tokens=False).ids, sv, raw)
                    r["student_positions"] += len(ss)
                    paths.append((set(ss), vs, r))
                for j, (c, ps, m) in enumerate(confirmed_rows(rec, ids)):
                    total_mass += m
                    correct_hits += ids[j] in c
                    nxt = j + 1 < len(ts)
                    shifted_hits += nxt and ids[j + 1] in c
                    count += 1
                    pairs = [(tv.get(tok), p) for tok, p in zip(c, ps, strict=True)]
                    for ss, vs, r in paths:
                        here = ts[j] in ss
                        shift = nxt and ts[j + 1] in ss
                        if here or shift:
                            supported = sum(p for b, p in pairs if b in vs)
                            if here:
                                r["common"] += 1
                                r["token_byte_mass"] += supported
                                r["token_byte_top32_share"] += supported / m
                            if shift:
                                r["legacy_shift_common"] += 1
                                r["legacy_shift_token_byte_top32_share"] += supported / m
                doc_count += 1
            except (ValueError, KeyError) as exc:
                raise ValueError(f"scorer document {doc_count + 1}: {exc}") from exc
    if seen != texts.keys() or not count:
        raise ValueError("cache must cover every source document")
    out = []
    for path, (_, _, _, r) in zip(students, arms, strict=True):
        out.append(dict(tokenizer_sha256=digest(path),
                        student_positions=r["student_positions"],
                        common=r["common"], legacy_shift_common=r["legacy_shift_common"],
                        mean_full_softmax_supported_mass=r["token_byte_mass"] / count,
                        mean_top32_relative_supported_share=r["token_byte_top32_share"] / count,
                        legacy_shift_mean_top32_relative_supported_share=(
                            r["legacy_shift_token_byte_top32_share"] / (count - doc_count)
                            if count > doc_count else None)))
    return dict(source_sha256=digest(docs), scorer_sha256=digest(cache),
                teacher_sha256=digest(teacher), documents=doc_count, teacher_positions=count,
                correct_top32_reference_hits=correct_hits, shifted_top32_reference_hits=shifted_hits,
                mean_full_softmax_top32_mass=total_mass / count, arms=out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--students", type=Path, nargs="+", required=True)
    args = ap.parse_args()
    print(json.dumps(audit(args.cache, args.docs, args.teacher, args.students), indent=2))


if __name__ == "__main__":
    main()
