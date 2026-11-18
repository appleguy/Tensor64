"""Screen complete paragraph prose from two additional byte-pinned books."""
import argparse
from collections import Counter
from itertools import chain
import json
from pathlib import Path
import re
import subprocess

from lxml import html

from experiments.g2b_sft_design.retro_run.d640.audit_story_boundary_supply import (
    EDITION_SHA, SUPPLEMENT_SHA, read_supplement, size_boundaries,
)
from experiments.g2b_sft_design.retro_run.d640.audit_story_instruction_supply import (
    RECORDS, TOKENIZER, add_control, load_tokenizer, pinned, read_stories, sha, size_openings,
)
from experiments.g2b_sft_design.retro_run.d640.inventory_story_supplement import clean

BOOKS = {
    "18442": ("84ed7bd74d6dcbd52cd9455f07fe438ff9fd71e3",
              "7ac3433866ca6291f7735e2bacfb92094ba3fe7ab65f13c92ebfbcca58bd0bfe",
              "FIFTY FAMOUS STORIES RETOLD.", "MIGNON.", 50),
    "45384": ("d561f9eb27c33ce9b5af3c3413f1c7dd3e6339fe",
              "6479a3ce1efc2c9178b51d0a4f15bc4ac4d4e98243245263e2633b4fe045674c",
              "THE BOOK OF FABLES AND FOLK STORIES", "THE FROGS ASK FOR A KING", 56),
}
INLINE = {"a", "b", "em", "i", "span", "strong"}


def paragraph(node):
    if node.get("class", "") not in {"", "pfirst"}:
        return None
    for el in list(node.iterdescendants()):
        if el.tag not in INLINE:
            return None
        if (el.tag == "span" and el.get("class") == "pagenum"
                and re.fullmatch(r"\[\s*\d+\s*\]", clean(el.text_content()))):
            el.drop_tree()
    return clean(node.text_content())


def extract(raw, start, last, count):
    body = html.document_fromstring(raw, parser=html.HTMLParser(no_network=True)).find("body")
    if body is None:
        raise ValueError("missing book body")
    works, title, paras, valid, active, end = [], None, [], True, False, False

    def finish():
        if title is not None:
            works.append((title, "\n\n".join(paras) if valid and paras else None))

    for node in body:
        text = clean(node.text_content()) if isinstance(node.tag, str) else ""
        if not active:
            active = node.tag == "h2" and text == start
            continue
        if node.tag == "pre" and "End of" in text and "Project Gutenberg" in text[:100]:
            finish()
            end = True
            break
        if clean(node.tail or ""):
            raise ValueError("nonwhitespace text outside a block")
        if node.tag == "h2":
            finish()
            title, paras, valid = text, [], True
        elif title is not None:
            if (node.tag == "p" and not text
                    and all(el.tag in {"br", "a"} for el in node.iterdescendants())):
                pass  # Page spacing and cross-reference targets only.
            elif node.tag == "p":
                prose = paragraph(node)
                valid &= prose is not None
                if prose:
                    paras.append(prose)
            elif node.tag == "hr" and not text:
                pass
            elif (node.tag == "div" and not text
                  and all(el.tag in {"a", "img", "br"} for el in node.iterdescendants())):
                pass  # Anchors or uncaptioned figures, not prose.
            elif (node.tag == "h5" and text == "Original"
                  and len(node.xpath("./a[starts-with(@href, 'images/')]")) == 1):
                pass  # Repeated link label on this pinned Scudder edition.
            else:
                valid = False  # Reject poetry, intertitles, notes, and captions rather than silently trimming.
    if not end or len(works) != count or works[-1][0] != last or len(set(t for t, _ in works)) != count:
        raise ValueError("book boundary, story count or unique title mismatch")
    return works


def read_additions(additions):
    books = {}
    new = []
    for book, (rev, digest, start, last, count) in BOOKS.items():
        path = f"{book}-h/{book}-h.htm"
        source = subprocess.check_output(["git", "-C", str(additions / book), "show", f"{rev}:{path}"])
        if sha(source) != digest:
            raise ValueError("addition source hash mismatch")
        works = extract(source, start, last, count)
        eligible = [(f"pg:{book}", body) for _, body in works if body]
        new.extend(eligible)
        books[book] = {"commit": rev, "source_sha256": digest, "complete_paragraph_prose": len(eligible),
                       "excluded_markup": count - len(eligible)}
    return new, books


def run(record_path, tokenizer_path, primary, supplement, additions):
    raw = pinned(record_path, RECORDS)
    pinned(tokenizer_path, TOKENIZER)
    tok = load_tokenizer(tokenizer_path)
    pool, _ = add_control(tok, (json.loads(row) for row in raw.splitlines() if row.strip()))
    base = list(chain(read_stories(primary, primary / "inventory.json", EDITION_SHA),
                      read_supplement(supplement, supplement / "supplement.json")))
    new, books = read_additions(additions)
    return {
        "books": books,
        "new_sources_first_paragraph": size_openings(tok, new, pool),
        "joint_eight_editions": size_boundaries(tok, base + new, pool),
        "joint_excluding_bierce": size_boundaries(tok, [row for row in base + new if row[0] != "supplement:374"], pool),
        "input_sha256": {"records": RECORDS, "tokenizer": TOKENIZER,
                         "primary_inventory": EDITION_SHA, "supplement_inventory": SUPPLEMENT_SHA},
        "scope": "geometry only; fresh books need narrative review, final rights/split review, and canonical retelling dedup",
        "training_authorized": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "tokenizer", "primary", "supplement", "additions"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    print(json.dumps(run(a.records, a.tokenizer, a.primary, a.supplement, a.additions),
                     indent=2, sort_keys=True))
