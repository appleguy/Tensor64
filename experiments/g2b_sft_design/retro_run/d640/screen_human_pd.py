#!/usr/bin/env python3
"""Re-screen every pinned US public-domain story edition for the D640 mixed arm.

Whole stories with a real ending at 50-512 supervised D640 tokens; front matter,
notes and morals-only footers are stripped rather than emitted; exact and
normalized 8-gram duplicates are removed within and across editions; every kept
story is audited against incumbent training records, all D640 evaluation panels
(Job38 openings included) and the sealed ARL panel. No new web sources.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.audit_story_bedtime_supply import (
    BOOKS as BEDTIME_BOOKS, extract as bedtime_extract,
)
from experiments.g2b_sft_design.retro_run.d640.audit_story_compact_additions import (
    BOOKS as ADDITIONS_BOOKS, extract as additions_extract,
)
from experiments.g2b_sft_design.retro_run.d640.inventory_story_supplement import (
    clean, pg_stories,
)
from experiments.g2b_sft_design.retro_run.d640.story_supply_freeze import (
    near_duplicate, shingles,
)
from experiments.g2b_sft_design.templates import chat
from tokenizers import Tokenizer

MIN_TOKENS, MAX_TOKENS = 50, 512
PROMPT = "Write a short story."
TOKENIZER_SHA = "27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611"
NS = {"x": "http://www.w3.org/1999/xhtml"}
SE_TYPE = "{http://www.idpf.org/2007/ops}type"
SE_INLINE = {"a", "b", "em", "i", "span", "strong", "small", "sup", "sub", "cite", "abbr"}
ENDINGS = '.!?"\u201d\u2019)\u2026'

# Every pinned edition named in the pilot note's US public-domain table.
EDITIONS = [
    dict(key="se:aesop-vernon-jones", source="StandardEbooks-AesopVernonJones", kind="se",
         repo="aesop_fables_v-s-vernon-jones", commit="d3714f88cc628d014053e4e57b0a490fa05dd3af",
         edition="Aesop, Fables, V. S. Vernon Jones (Standard Ebooks)",
         locator="https://standardebooks.org/ebooks/aesop/fables/vernon-jones"),
    dict(key="se:grimm-hunt", source="StandardEbooks-GrimmHunt", kind="se",
         repo="grimm_household-tales_margaret-hunt", commit="68bdc1de8fd22fdd9dcfee354b3c89ebc07ec771",
         edition="Grimm, Household Tales, Margaret Hunt (Standard Ebooks)",
         locator="https://standardebooks.org/ebooks/jacob-grimm_wilhelm-grimm/household-tales/margaret-hunt"),
    dict(key="se:jacobs-indian", source="StandardEbooks-JacobsIndian", kind="se",
         repo="jacobs_indian-fairy-tales", commit="77ce73546b206ed698837a0e83a5e8971fb2776d",
         edition="Joseph Jacobs, Indian Fairy Tales (Standard Ebooks)",
         locator="https://standardebooks.org/ebooks/joseph-jacobs/indian-fairy-tales"),
    dict(key="pg:374", source="Gutenberg-374", kind="pg", gid="374",
         repo="fantastic-fables_374", commit="60457945ddd7388d34f0e2bac81a42c341cb89f5",
         edition="Fantastic Fables, Gutenberg eBook 374 (GITenberg)",
         locator="https://www.gutenberg.org/ebooks/374"),
    dict(key="pg:25322", source="Gutenberg-25322", kind="pg", gid="25322",
         repo="fables-in-slang_25322", commit="f9ff53aee00f6b5949650923553393b2a000d512",
         edition="Fables in Slang, Gutenberg eBook 25322 (GITenberg)",
         locator="https://www.gutenberg.org/ebooks/25322"),
    dict(key="se:potter-short-fiction", source="StandardEbooks-PotterShortFiction", kind="se",
         repo="potter_short-fiction", commit="ff968870435cc43dbfe5fc153e54f4813a0dc7d6",
         edition="Beatrix Potter, Short Fiction (Standard Ebooks)",
         locator="https://standardebooks.org/ebooks/beatrix-potter/short-fiction"),
    dict(key="pg:18442", source="Gutenberg-18442", kind="additions", gid="18442",
         repo="fifty-famous-stories_18442", commit="84ed7bd74d6dcbd52cd9455f07fe438ff9fd71e3",
         edition="Baldwin, Fifty Famous Stories Retold, Gutenberg 18442 (GITenberg)",
         locator="https://www.gutenberg.org/ebooks/18442"),
    dict(key="pg:45384", source="Gutenberg-45384", kind="additions", gid="45384",
         repo="book-of-fables_45384", commit="d561f9eb27c33ce9b5af3c3413f1c7dd3e6339fe",
         edition="Scudder, The Book of Fables and Folk Stories, Gutenberg 45384 (GITenberg)",
         locator="https://www.gutenberg.org/ebooks/45384"),
    dict(key="pg:30272", source="Gutenberg-30272", kind="bedtime", gid="30272",
         repo="very-short-stories_30272", commit="35f0f28eb330067d4ea386beb7a65023df4f18df",
         edition="Clifford, Very Short Stories and Verses for Children, Gutenberg 30272 (GITenberg)",
         locator="https://www.gutenberg.org/ebooks/30272"),
    dict(key="pg:20962", source="Gutenberg-20962", kind="bedtime", gid="20962",
         repo="sandmans-goodnight_20962", commit="3244fcfca0404b02659a27198d522e642e3c4d8f",
         edition="Walker, Sandman's Goodnight Stories, Gutenberg 20962 (GITenberg)",
         locator="https://www.gutenberg.org/ebooks/20962"),
]
LICENSE = "Public domain in the USA (Project Gutenberg / Standard Ebooks catalogue)"
LICENSE_NOTE = "catalogue rights statement and pinned revision; provenance receipt, not a legal determination"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def se_prose(raw):
    """Yield (id, title, body) for complete se:short-story prose; morals footers stripped."""
    for node in ET.fromstring(raw).findall(".//x:article", NS):
        if "se:short-story" not in node.get(SE_TYPE, "").split():
            continue
        title, paras, ok = None, [], True
        for child in node:
            tag = child.tag.split("}")[-1]
            if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                if title is None:
                    title = clean(" ".join(child.itertext()))
                continue
            if tag == "footer":
                continue  # morals-only fragment, never part of the story body
            if tag in {"figure", "hr"}:
                continue  # illustration or scene-break marker, not prose
            if tag != "p":
                ok = False
                break
            if any(sub.tag.split("}")[-1] not in SE_INLINE
                   for sub in child.iter() if sub is not child):
                ok = False
                break
            text = clean(" ".join(child.itertext()))
            if text:
                paras.append(text)
        if ok and title:
            body = "\n\n".join(paras)
            if body:
                yield node.get("id") or title.casefold(), title, body


def edition_stories(root, spec):
    """Extract (id, title, body) rows from one pinned edition at its exact commit."""
    repo = root / spec["repo"]
    head = git(repo, "rev-parse", "HEAD").decode().strip()
    if head != spec["commit"]:
        raise ValueError(f"wrong pinned revision for {spec['repo']}: {head}")
    kind = spec["kind"]
    if kind == "se":
        paths = sorted(git(repo, "ls-tree", "-r", "--name-only", spec["commit"],
                           "src/epub/text/").decode().splitlines())
        for path in paths:
            if not path.endswith(".xhtml"):
                continue
            raw = git(repo, "show", f"{spec['commit']}:{path}")
            for uid, title, body in se_prose(raw):
                yield uid, title, body
        return
    gid = spec["gid"]
    path = f"{gid}-h/{gid}-h.htm"
    raw = git(repo, "show", f"{spec['commit']}:{path}")
    if kind == "pg":
        for title, body in pg_stories(raw, gid):
            if body is not None:
                yield (title.casefold().strip(), title, body)
        return
    if kind == "additions":
        rev, digest, start, last, count = ADDITIONS_BOOKS[gid]
        if sha(raw) != digest:
            raise ValueError(f"pinned HTML mismatch for {gid}")
        works = additions_extract(raw, start, last, count)
        for title, body in works:
            if body is not None:
                yield (title.casefold().strip(), title, body)
        return
    if kind == "bedtime":
        rev, digest, *bounds = BEDTIME_BOOKS[gid]
        if sha(raw) != digest:
            raise ValueError(f"pinned HTML mismatch for {gid}")
        for title, body in bedtime_extract(raw, *bounds):
            if body is not None:
                yield (title.casefold().strip(), title, body)
        return
    raise ValueError(f"unknown edition kind: {kind}")


def audit_grams(records_path, panels_path, panel_path):
    """Union of normalized 8-grams from incumbent records and every evaluation panel."""
    grams = set()
    rows = 0
    with records_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("accepted_for_training") is not True or row.get("completion_finished") is not True:
                continue
            rows += 1
            for turn in row.get("turns") or ():
                if isinstance(turn, list) and len(turn) == 2 and isinstance(turn[1], str):
                    grams |= shingles(turn[1])
    panels = Counter()
    with panels_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            grams |= shingles(row["text"])
            panels[row["source"]] += 1
    panels["sealed_ARL_panel"] = 0
    with panel_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            grams |= shingles(row["text"])
            panels["sealed_ARL_panel"] += 1
    return grams, rows, dict(sorted(panels.items()))


def screen(root, tokenizer_path, records_path, panels_path, panel_path, out):
    if sha(tokenizer_path.read_bytes()) != TOKENIZER_SHA:
        raise ValueError("wrong D640 tokenizer")
    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.encode_special_tokens = True
    grams_audit, audit_rows, panels = audit_grams(records_path, panels_path, panel_path)

    kept, postings, gram_counts = [], defaultdict(list), []
    report = {}
    stats = Counter()
    for spec in EDITIONS:
        edition_rows = []
        reasons = Counter()
        for uid, title, body in edition_stories(root, spec):
            stats["sections_with_prose"] += 1
            if body.rstrip()[-1:] not in ENDINGS:
                reasons["no_terminal_ending"] += 1
                continue
            body_tokens = len(tok.encode(body, add_special_tokens=False).ids)
            if not MIN_TOKENS <= body_tokens <= MAX_TOKENS:
                reasons["body_length"] += 1
                continue
            try:
                ids, labels = chat(tok, [("user", PROMPT), ("assistant", body)], max_tokens=512)
            except ValueError:
                reasons["context_or_template"] += 1
                continue
            supervised = sum(x >= 0 for x in labels)
            if not MIN_TOKENS <= supervised <= MAX_TOKENS:
                reasons["supervised_length"] += 1
                continue
            grams = shingles(body)
            if not grams:
                reasons["too_short_for_8gram"] += 1
                continue
            # Deterministic cross-source near-duplicate screen (Jaccard >= .8).
            shared = Counter(index for gram in grams for index in postings.get(gram, ()))
            if any(n / (len(grams) + gram_counts[i] - n) >= .8 for i, n in shared.items()):
                reasons["near_duplicate_8gram"] += 1
                continue
            if grams & grams_audit:
                reasons["incumbent_or_eval_8gram_overlap"] += 1
                continue
            row = dict(
                id=f"{spec['key']}:{uid}", source=spec["source"], edition=spec["edition"],
                license=LICENSE, license_locator=f"{spec['locator']}; {spec['repo']}@{spec['commit']}",
                source_record_id=f"{spec['key']}:{uid}", origin="human-pd", synthetic=False,
                title=title, text=body, body_tokens=body_tokens, supervised_tokens=supervised,
            )
            edition_rows.append(row)
            index = len(gram_counts)
            gram_counts.append(len(grams))
            for gram in grams:
                postings[gram].append(index)
        edition_rows.sort(key=lambda r: r["id"])
        kept.extend(edition_rows)
        tokens = sum(r["supervised_tokens"] for r in edition_rows)
        stats["kept_rows"] += len(edition_rows)
        stats["kept_supervised_tokens"] += tokens
        report[spec["key"]] = dict(source=spec["source"], edition=spec["edition"],
                                   repo=spec["repo"], commit=spec["commit"],
                                   rows=len(edition_rows), supervised_tokens=tokens,
                                   rejected=dict(sorted(reasons.items())),
                                   license=LICENSE, license_locator=LICENSE_NOTE)
    kept.sort(key=lambda r: r["id"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    summary = dict(editions=report, kept_rows=len(kept),
                   kept_supervised_tokens=sum(r["supervised_tokens"] for r in kept),
                   incumbent_rows_audited=audit_rows, evaluation_panels=panels,
                   audit_8gram_set_size=len(grams_audit), prompt=PROMPT,
                   tokenizer_sha256=TOKENIZER_SHA, output=str(out),
                   scope="human row screen only; freeze and control are separate")
    print(json.dumps(summary, sort_keys=True))
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source_root", type=Path)
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("records", type=Path)
    cli.add_argument("panels", type=Path)
    cli.add_argument("sealed_panel", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    screen(args.source_root, args.tokenizer, args.records, args.panels,
           args.sealed_panel, args.output)


if __name__ == "__main__":
    main()
