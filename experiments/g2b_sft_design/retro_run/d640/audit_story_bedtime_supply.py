"""Size independent compact bedtime prose against the exact incumbent CE geometry."""
import argparse
from collections import Counter
from itertools import chain
import json
from pathlib import Path
import re
import subprocess

from lxml import html

from .audit_story_boundary_supply import EDITION_SHA, SUPPLEMENT_SHA, read_supplement, size_boundaries
from .audit_story_compact_additions import INLINE, read_additions
from .audit_story_instruction_supply import (
    RECORDS, TOKENIZER, INSTRUCTION, SEQ, add_control, load_tokenizer, pinned, read_stories, sha, size_openings, text_ids,
)
from .inventory_story_supplement import clean

BOOKS = {
    "30272": ("35f0f28eb330067d4ea386beb7a65023df4f18df",
              "ce3ff09ab23702df1c7f3a640e2a2de624c937d1140b04a30ec53fca74755e9c",
              "h2", "MASTER WILLIE.", "h2", "NEW BOOKS FOR CHILDREN.", "GOOD-DAY, GENTLE FOLK.", 46),
    "20962": ("3244fcfca0404b02659a27198d522e642e3c4d8f",
              "b481ff844274ad0426de0f1e58bd038d33f3131b204439435670bceb09f3b19c",
              "h3", "THE EATYOUP", "p", "***END OF THE PROJECT GUTENBERG EBOOK SANDMAN'S GOODNIGHT STORIES***",
              "LITTLE NEVER-UPSET", 28),
}


def span_prose(node):
    if node.get("class", ""):
        return None
    for sub in list(node.iterdescendants()):
        if sub.tag not in INLINE:
            return None
        if sub.tag == "span" and sub.get("class") == "pagenum":
            if (not re.fullmatch(r"\[Pg \d+\]", clean(sub.text_content()))
                    or any(n.tag != "a" for n in sub.iterdescendants())):
                return None
            sub.drop_tree()
    return clean(node.text_content())


def extract(raw, tag, start, end_tag, end, last, count):
    body = html.document_fromstring(raw, parser=html.HTMLParser(no_network=True)).find("body")
    if body is None:
        raise ValueError("missing book body")
    title = None
    paras, works = [], []
    active, complete, valid = False, False, True

    def finish():
        if title:
            works.append((title, "\n\n".join(paras) if valid and paras else None))

    for node in body:
        text = clean(node.text_content()) if isinstance(node.tag, str) else ""
        if not active:
            active = node.tag == tag and text == start
            if not active:
                continue
        if node.tag == end_tag and text == end:
            finish()
            complete = True
            break
        if clean(node.tail or ""):
            raise ValueError("unexpected prose outside story blocks")
        if node.tag == tag and text:
            finish()
            title, paras, valid = text, [], True
        elif node.tag == "p":
            paragraph = span_prose(node)
            valid &= paragraph is not None
            if paragraph:
                paras.append(paragraph)
        elif node.tag in {"hr", "br", "a"} and not text and len(node) == 0:
            pass
        elif (tag == "h3" and node.tag == "center"
              and [sub.tag for sub in node] == ["img", "h3"] and text == clean(node[1].text_content())
              and not paras):
            pass  # Chapter-opening illustration and caption only; never include image text.
        else:
            valid = False  # Reject verses or ambiguous markup without chopping prose.
    if not complete or len(works) != count or works[-1][0] != last:
        raise ValueError("wrong book boundaries or story count")
    return works


def read_bedtime(bedtime, tok):
    books, new = {}, []
    for book, (rev, digest, *bounds) in BOOKS.items():
        path = f"{book}-h/{book}-h.htm"
        raw = subprocess.check_output(["git", "-C", str(bedtime / book), "show", f"{rev}:{path}"])
        if sha(raw) != digest:
            raise ValueError(f"bad pinned HTML from book {book}")
        works = extract(raw, *bounds)
        bodies = [(f"pg:{book}", p) for _, p in works if p]
        new.extend(bodies)
        lengths = sorted(len(text_ids(tok, body)) for _, body in bodies)
        books[book] = dict(commit=rev, source_sha256=digest, sections=len(works),
                           heading_duplicates=sum(n-1 for n in Counter(t for t, _ in works).values()),
                           complete_paragraph_prose=len(bodies),
                           shortest_raw_body_tokens=lengths[0],
                           median_raw_body_tokens=lengths[len(lengths)//2],
                           raw_bodies_over_training_context=sum(n > SEQ for n in lengths),
                           instruction_fixed_prefix_tokens=len(text_ids(tok, INSTRUCTION)))
    return books, new


def run(records, tokenizer, primary, supplement, additions, bedtime):
    data = pinned(records, RECORDS)
    pinned(tokenizer, TOKENIZER)
    tok = load_tokenizer(tokenizer)
    pool, _ = add_control(tok, (json.loads(row) for row in data.splitlines() if row.strip()))
    old, _ = read_additions(additions)
    base = list(chain(read_stories(primary, primary / "inventory.json", EDITION_SHA),
                      read_supplement(supplement, supplement / "supplement.json"), old))
    books, new = read_bedtime(bedtime, tok)
    return dict(books=books, new_sources_first_paragraph=size_openings(tok, new, pool),
                joint_ten_editions=size_boundaries(tok, base + new, pool),
                joint_excluding_bierce=size_boundaries(tok, [r for r in base + new if r[0] != "supplement:374"], pool),
                input_sha256=dict(records=RECORDS, tokenizer=TOKENIZER,
                                  primary=EDITION_SHA, supplement=SUPPLEMENT_SHA),
                scope="candidate prose and tokenizer/packing geometry only; not final rights, content or heldout clearance",
                training_authorized=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "tokenizer", "primary", "supplement", "additions", "bedtime"):
        cli.add_argument(name, type=Path)
    print(json.dumps(run(**vars(cli.parse_args())), sort_keys=True, indent=2))
