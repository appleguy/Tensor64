"""Inventory story-sized documents at pinned publisher revisions, not a training manifest."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import unicodedata
import xml.etree.ElementTree as ET

from experiments.g2b_sft_design.templates import document, load_tokenizer

NS = {"x": "http://www.w3.org/1999/xhtml"}
TYPE = "{http://www.idpf.org/2007/ops}type"
TOKENIZER = "27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611"
BOOKS = {
    "aesop_fables_v-s-vernon-jones": "d3714f88cc628d014053e4e57b0a490fa05dd3af",
    "jacob-grimm_wilhelm-grimm_household-tales_margaret-hunt": "68bdc1de8fd22fdd9dcfee354b3c89ebc07ec771",
    "joseph-jacobs_indian-fairy-tales": "77ce73546b206ed698837a0e83a5e8971fb2776d",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def text(el):
    parts = [el.text or ""]
    for child in el:
        if "noteref" not in child.get(TYPE, "").split():
            parts.append(text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def stories(raw):
    for node in ET.fromstring(raw).findall(".//x:article", NS):
        if "se:short-story" not in node.get(TYPE, "").split():
            continue
        # Limit the sizing screen to paragraph prose. Flag alternate markup
        # rather than quietly treating a prose excerpt as a whole story.
        headings = {f"h{i}" for i in range(1, 7)}
        allowed = headings | {"p"}
        structured = any(e.tag.split("}")[-1] not in allowed for e in node)
        paras = [" ".join(text(e).split()) for e in node.findall("x:p", NS)]
        body = unicodedata.normalize("NFC", "\n\n".join(p for p in paras if p))
        if not node.get("id") or (not body and not structured):
            raise ValueError("story without ID or extractable prose")
        yield node.get("id"), body, structured


def inventory(root, token_path):
    if sha(token_path.read_bytes()) != TOKENIZER:
        raise ValueError("wrong D640 tokenizer")
    tok = load_tokenizer(token_path)
    seen = set()
    editions = {}
    for name, rev in BOOKS.items():
        repo = root/name
        cmd = ["git", "-C", str(repo)]
        # Read from pinned Git objects, never an editable checkout or remote HEAD.
        base = "src/epub/text/"
        paths = subprocess.check_output(cmd+["ls-tree", "-r", "--name-only", rev, base],
                                        text=True).splitlines()
        rows, counts = [], Counter()
        for path in paths:
            raw = subprocess.check_output(cmd+["show", f"{rev}:{path}"])
            for uid, body, structured in stories(raw):
                if any(r["id"] == uid for r in rows):
                    raise ValueError("duplicate story ID in pinned edition")
                ids, labels = document(tok, body) if body else ([], [])
                if len(ids) != len(labels) or (len(ids) < 2 and not structured):
                    raise ValueError("unexpected raw document template")
                digest = sha(body.encode())
                exact_repeat = digest in seen
                seen.add(digest)
                context = len(ids)
                counts["tagged_articles"] += 1
                counts["structured_or_excluded_markup"] += int(structured)
                counts["exact_duplicates"] += int(exact_repeat)
                if not structured and not exact_repeat:
                    for cap in (350, 512):
                        if 50 <= context <= cap:
                            counts[f"eligible_length_50_to_{cap}_stories"] += 1
                            counts[f"eligible_length_50_to_{cap}_positions"] += context
                rows.append(dict(id=uid, path=path, xhtml_sha256=sha(raw), text_sha256=digest,
                                 positions=context, structured=structured, exact_repeat=exact_repeat))
        editions[name] = dict(commit=rev, counts=dict(counts), rows=rows)
    return dict(tokenizer_sha256=TOKENIZER, scope="length and paragraph-markup feasibility only",
                training_authorized=False, editions=editions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("tokenizer", type=Path)
    a = cli.parse_args()
    print(json.dumps(inventory(a.root, a.tokenizer), sort_keys=True, indent=2))
