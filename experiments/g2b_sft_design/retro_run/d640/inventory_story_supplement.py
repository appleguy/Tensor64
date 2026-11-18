"""Size additional pinned editions for D640; does not authorize training."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import unicodedata
import xml.etree.ElementTree as ET

from lxml import html

from experiments.g2b_sft_design.retro_run.d640.inventory_story_editions import (
    NS, TOKENIZER, TYPE, sha, text,
)
from experiments.g2b_sft_design.templates import document, load_tokenizer

EDITIONS = {
    "374": ("https://github.com/GITenberg/Fantastic-Fables_374",
            "60457945ddd7388d34f0e2bac81a42c341cb89f5", "374-h/374-h.htm"),
    "25322": ("https://github.com/GITenberg/Fables-in-Slang_25322",
              "f9ff53aee00f6b5949650923553393b2a000d512", "25322-h/25322-h.htm"),
    "potter": ("https://github.com/standardebooks/beatrix-potter_short-fiction",
               "ff968870435cc43dbfe5fc153e54f4813a0dc7d6", "src/epub/text/"),
}
BIERCE_FIRST = "The Moral Principle and the Material Interest . . ."
BIERCE_STOP = "AESOPUS EMENDATUS"
ADE_STOP = "OTHER BOOKS By GEORGE ADE"
INLINE = {"i", "b", "em", "strong", "span", "small", "sup", "sub", "cite", "abbr"}


def clean(s):
    return unicodedata.normalize("NFC", " ".join(s.split()))


def pg_stories(raw, edition):
    body = html.fromstring(raw, parser=html.HTMLParser(no_network=True)).find("body")
    title, nodes, stopped = None, [], False

    def prose():
        out, after_image = [], False
        for e in nodes:
            s = clean(e.text_content())
            image = edition == "25322" and e.tag == "p" and e.get("class") == "center"
            if image and not s and [c.tag for c in e] == ["img"]:
                after_image = True
                continue
            if image and after_image and s and s.isupper() and len(e) == 0:
                after_image = False
                continue
            after_image = False
            if e.tag == "hr" and not s and len(e) == 0:
                continue
            if (e.tag != "p" or image
                    or any(c.tag not in INLINE for c in e.iterdescendants())
                    or clean(e.tail or "")):
                return None
            if s:
                out.append(s)
        return "\n\n".join(out) or None

    for e in body:
        if not isinstance(e.tag, str):
            if title and clean(e.tail or ""):
                raise ValueError("unclassified text outside paragraph")
            continue
        start = ((e.tag == "h2" and clean(e.text_content()) == BIERCE_FIRST)
                 if edition == "374" else
                 (e.tag == "h2" and e.xpath("./a[starts-with(@id, 'THE_FABLE_OF_')]")))
        if title is None and not start:
            continue
        stop = (e.tag, clean(e.text_content())) == (
            ("h2", BIERCE_STOP) if edition == "374" else ("h3", ADE_STOP)
        )
        boundary = e.tag == "h2" if edition == "374" else start
        if stop or boundary:
            if title is not None:
                yield title, prose()
            if stop:
                stopped = True
                break
            title, nodes = clean(e.text_content()), []
            if not title or clean(e.tail or ""):
                raise ValueError("unexpected story heading")
        else:
            nodes.append(e)
    if not stopped:
        raise ValueError("missing pinned edition boundaries")


def potter_stories(raw):
    xhtml = NS["x"]
    for el in ET.fromstring(raw).findall(".//x:article", NS):
        if "se:short-story" not in el.get(TYPE, "").split():
            continue
        uid, out, structured = el.attrib["id"], [], bool(clean(el.text or ""))
        for node in el:
            tag = node.tag.removeprefix(f"{{{xhtml}}}")
            structured |= bool(clean(node.tail or ""))
            if tag == "figure":
                # The prose-only screen never includes alt text. Reject
                # captions or any image markup other than a single XHTML img.
                structured |= (bool(clean("".join(node.itertext())))
                               or [c.tag for c in node] != [f"{{{xhtml}}}img"])
            elif tag == "p":
                structured |= any(n.tag.removeprefix(f"{{{xhtml}}}") not in INLINE
                                  for n in node.iter() if n is not node)
                out.append(clean(text(node)))
            elif tag not in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                structured = True
        yield uid, (None if structured else "\n\n".join(filter(None, out)) or None)


def inventory(root, token_path):
    if sha(token_path.read_bytes()) != TOKENIZER:
        raise ValueError("wrong D640 tokenizer")
    tok, seen, editions = load_tokenizer(token_path), set(), {}
    for name, (repo, revision, base) in EDITIONS.items():
        cmd = ["git", "-C", str(root / name)]
        paths = (subprocess.check_output(cmd + ["ls-tree", "-r", "--name-only", revision, base],
                                         text=True).splitlines()
                 if name == "potter" else [base])
        rows, counts, uids = [], Counter(), set()
        for path in paths:
            if not path.endswith((".htm", ".xhtml")):
                continue
            raw = subprocess.check_output(cmd + ["show", f"{revision}:{path}"])
            infile = sha(raw)
            items = potter_stories(raw) if name == "potter" else pg_stories(raw, name)
            for uid, body in items:
                if uid in uids:
                    raise ValueError(f"duplicate story locator in {name}: {uid}")
                uids.add(uid)
                counts["stories"] += 1
                row = dict(id=uid, path=path, input_sha256=infile, structured=body is None)
                if body is None:
                    counts["structured_excluded"] += 1
                else:
                    ids, labels = document(tok, body)
                    if len(ids) < 2 or len(ids) != len(labels):
                        raise ValueError("unexpected D640 document template")
                    norm = tuple(re.findall(r"[^\W_]+", body.casefold()))
                    duplicate = norm in seen
                    seen.add(norm)
                    row.update(text_sha256=sha(body.encode()), positions=len(ids),
                               normalized_duplicate=duplicate)
                    counts["normalized_duplicates"] += int(duplicate)
                    for cap in (350, 512):
                        if 50 <= len(ids) <= cap and not duplicate:
                            counts[f"eligible_50_to_{cap}_stories"] += 1
                            counts[f"eligible_50_to_{cap}_positions"] += len(ids)
                rows.append(row)
        if not rows:
            raise ValueError(f"empty edition: {name}")
        editions[name] = dict(repo=repo, commit=revision, counts=dict(counts), rows=rows)
    return dict(scope="isolated supplemental source screen, not joined or held-out vetted",
                training_authorized=False, tokenizer_sha256=TOKENIZER, editions=editions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("tokenizer", type=Path)
    args = cli.parse_args()
    print(json.dumps(inventory(args.root, args.tokenizer), indent=2, sort_keys=True))
