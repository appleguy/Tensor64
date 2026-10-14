#!/usr/bin/env python3
"""knowledge_v1 step 1a: Simple English Wikipedia dump -> clean plain-text documents.

Streams the pinned pages-articles.xml.bz2, keeps namespace-0 non-redirect, non-disambiguation,
non-list articles, strips markup/templates/tables/references/headings-only sections, drops
code-like pages and stubs (<80 words), writes JSONL {"id","title","text"} plus a link-count table
(inbound wikilinks, redirect-resolved, one count per source page) used to rank entities for Wikidata.
CPU only; no LLM. Usage: kv1_simplewiki.py DUMP.bz2 OUTDIR [--workers 10]
"""
from __future__ import annotations
import argparse, bz2, collections, json, re, sys, unicodedata
from multiprocessing import Pool
import xml.etree.ElementTree as ET

DROP_SECTIONS = {"see also", "references", "other websites", "notes", "further reading", "related pages",
                 "sources", "external links", "footnotes", "bibliography", "gallery", "citations"}
DISAMBIG = re.compile(r"\{\{\s*(disambig|disambiguation|dab|surname|given name|set index|hndis|geodis|"
                      r"school disambig|shipindex|species disambiguation|roadindex)", re.I)
CODEY = re.compile(r"<\s*(syntaxhighlight|source|pre|code|math|nowiki|score|timeline|graph|mapframe|templatedata)\b", re.I)
REDIRECT = re.compile(r"^\s*#redirect\s*\[\[([^\]|#]+)", re.I)
LINK = re.compile(r"\[\[([^\]|#\[\n]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
MIN_WORDS = 80


def norm_title(t: str) -> str:
    t = t.replace("_", " ").strip()
    return t[:1].upper() + t[1:] if t else t


def strip_tables(s: str) -> str:
    # remove {| ... |} blocks, innermost first
    pat = re.compile(r"\{\|(?:(?!\{\|).)*?\|\}", re.S)
    for _ in range(6):
        s2 = pat.sub("", s)
        if s2 == s:
            break
        s = s2
    return s


def clean(title: str, text: str):
    """Return plain text or (None, reason)."""
    import mwparserfromhell as mw
    if CODEY.search(text):
        return None, "code_tags"
    s = strip_tables(text)
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"<ref[^>/]*/>", "", s)
    s = re.sub(r"<ref\b.*?</ref>", "", s, flags=re.S | re.I)
    s = re.sub(r"<(gallery|imagemap|poem|noinclude|includeonly)\b.*?</\1>", "", s, flags=re.S | re.I)
    s = re.sub(r"\[\[\s*(File|Image|Category|Media)\s*:[^\n]*?\]\]\s*", "", s, flags=re.I)
    code = mw.parse(s)
    plain = code.strip_code(normalize=True, collapse=True)
    plain = re.sub(r"<[^>\n]{1,200}>", "", plain)
    plain = plain.replace("\xa0", " ")
    out, skip = [], False
    for line in plain.split("\n"):
        line = line.strip()
        m = re.fullmatch(r"(=+)\s*(.*?)\s*\1", line)
        if m:
            skip = m.group(2).strip().lower() in DROP_SECTIONS
            continue
        if skip or not line:
            continue
        if line[0] in "*#;:|!{}":
            continue  # list/table/indent leftovers
        if re.match(r"^(thumb|thumbnail|left|right|upright|\d+px)\b", line, re.I):
            continue
        if len(line.split()) < 5:
            continue
        line = re.sub(r"\s+", " ", unicodedata.normalize("NFC", line))
        if sum(c.isalpha() or c == " " for c in line) < 0.8 * len(line):
            continue
        out.append(line)
    body = "\n\n".join(out)
    if len(body.split()) < MIN_WORDS:
        return None, "stub_or_list_only"
    return title + "\n\n" + body, None


def work(item):
    pid, title, text = item
    try:
        links = {norm_title(m.group(1)) for m in LINK.finditer(text) if ":" not in m.group(1)}
        doc, why = clean(title, text)
    except Exception as e:  # keep going, count it
        return pid, title, None, "error:" + type(e).__name__, []
    return pid, title, doc, why, sorted(links)


def pages(path):
    with bz2.open(path, "rb") as f:
        ns = ""
        for ev, el in ET.iterparse(f, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "page":
                nsel = el.find("./{*}ns")
                if nsel is not None and nsel.text == "0":
                    t = el.findtext("./{*}title")
                    pid = el.findtext("./{*}id")
                    rev = el.find("./{*}revision")
                    text = rev.findtext("./{*}text") if rev is not None else ""
                    yield pid, t, text or ""
                el.clear()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump"); ap.add_argument("outdir"); ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    from pathlib import Path
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    redirects, kept_titles = {}, set()
    inbound = collections.Counter()
    raw_links = []  # (src_title, links) kept for redirect resolution
    def items():
        for pid, t, text in pages(a.dump):
            stats["ns0_pages"] += 1
            m = REDIRECT.match(text)
            if m:
                redirects[norm_title(t)] = norm_title(m.group(1)); stats["redirects"] += 1; continue
            if DISAMBIG.search(text):
                stats["disambiguation"] += 1; continue
            if t.startswith(("List of ", "Lists of ", "Timeline of ", "Index of ")):
                stats["list_titles"] += 1; continue
            yield pid, t, text
    with Pool(a.workers) as pool, (out / "simplewiki_docs.jsonl").open("w", encoding="utf8") as fo:
        for pid, title, doc, why, links in pool.imap(work, items(), chunksize=32):
            raw_links.append((norm_title(title), links))
            if doc is None:
                stats["dropped_" + why] += 1; continue
            kept_titles.add(norm_title(title)); stats["kept_docs"] += 1
            stats["kept_words"] += len(doc.split())
            fo.write(json.dumps({"id": pid, "title": title, "text": doc}, ensure_ascii=False) + "\n")
    for src, links in raw_links:
        for l in links:
            l = redirects.get(l, l)
            if l != src:
                inbound[l] += 1
    ranked = [(t, c) for t, c in inbound.most_common() if t in kept_titles]
    (out / "link_counts_ranked.json").write_text(json.dumps(ranked, ensure_ascii=False), encoding="utf8")
    (out / "simplewiki_stats.json").write_text(json.dumps(dict(stats), indent=1), encoding="utf8")
    print(dict(stats), "ranked", len(ranked))

if __name__ == "__main__":
    main()
