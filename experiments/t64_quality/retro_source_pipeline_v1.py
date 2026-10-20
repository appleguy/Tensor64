#!/usr/bin/env python3
"""Normalize OCR and born-digital retro sources into the T64 input schema.

This is a source-specific adapter around the existing policy screen. It does
not fetch remote sources. Internet Archive files are identified in the pinned
retro_fetch_list_v1.json; only already-present text/OCR derivatives are read.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import html
from html.parser import HTMLParser
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import policy_screen_pretrain_v1 as PS  # noqa: E402

NORMALIZER_VERSION = "retro-source-normalizer-v1"
G1_MIN_WORDS_FOR_SIGNATURE = 5

_WORD = re.compile(r"\w+", re.UNICODE)
_BOX = re.compile(r"bbox\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)")
_HYPHEN = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")
_BOILERPLATE = re.compile(
    r"^\s*(?:advertisement\b.*|advertising\s*$|ad\s*:?\s*$|subscribe\s+today\s*$|"
    r"subscription\s+form\s*$|order\s+form\s*$|copyright\b.*|"
    r"all\s+rights\s+reserved\b.*|printed\s+in\s+(?:the\s+)?u\.?s\.?a\.?\s*$|"
    r"nintendo\s+power\s*(?:\d+|volume\s+\d+)?\s*$|"
    r"nintendo\s+of\s+america(?:,?\s+inc\.?)?\s*$|"
    r"editorial\s+staff\s*$|(?:staff\s+)?credits?\s*:?\s*.*|contributors?\s*:?\s*.*)\s*$",
    re.IGNORECASE,
)
_PERSONA = re.compile(
    r"\b(?:as an ai(?: language model)?|as a language model|i(?:'m| am) an ai\b|"
    r"my name is (?:claude|chatgpt|assistant)|openai|chatgpt|language model developed|"
    r"you are a helpful assistant|\[?(?:user|assistant)\]?:\s)",
    re.IGNORECASE,
)
_REFUSAL = re.compile(
    r"\b(?:i(?:'m| am) sorry, but i (?:can(?:no|')t|am unable)|"
    r"i cannot (?:assist|help|fulfill|comply)|i can(?:'|no)t (?:assist|help with)\b)",
    re.IGNORECASE,
)


def _bbox(value: str | None) -> tuple[int, int, int, int] | None:
    if not value:
        return None
    match = _BOX.search(value)
    return tuple(map(int, match.groups())) if match else None


class HocrParser(HTMLParser):
    """Extract hOCR page lines and preserve their bounding boxes."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.pages: list[dict[str, Any]] = []
        self._page: dict[str, Any] | None = None
        self._page_depth = 0
        self._line: dict[str, Any] | None = None
        self._line_depth = 0

    @staticmethod
    def _classes(attrs: list[tuple[str, str | None]]) -> set[str]:
        return set(dict(attrs).get("class", "").split())

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes = self._classes(attrs)
        attr = dict(attrs)
        if tag == "div":
            if "ocr_page" in classes:
                self._finish_page()
                self._page = {"bbox": _bbox(attr.get("title")), "lines": []}
                self._page_depth = 1
            elif self._page is not None:
                self._page_depth += 1
        if tag == "span" and "ocr_line" in classes:
            if self._line:
                self._finish_line()
            self._line = {"bbox": _bbox(attr.get("title")), "parts": []}
            self._line_depth = 1
        elif tag == "span" and self._line:
            self._line_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "span" and self._line:
            self._line_depth -= 1
            if self._line_depth <= 0:
                self._finish_line()
        elif tag == "div" and self._page:
            self._page_depth -= 1
            if self._page_depth <= 0:
                self._finish_page()

    def handle_data(self, data: str) -> None:
        if self._line is not None:
            self._line["parts"].append(data)

    def close(self) -> None:
        super().close()
        self._finish_line()
        self._finish_page()

    def _finish_line(self) -> None:
        if not self._line:
            return
        text = " ".join("".join(self._line["parts"]).split())
        if text and self._page is not None:
            self._page["lines"].append({"text": text, "bbox": self._line["bbox"]})
        self._line = None
        self._line_depth = 0

    def _finish_page(self) -> None:
        if self._page is None:
            return
        self._finish_line()
        if self._page["lines"]:
            self.pages.append(self._page)
        self._page = None
        self._page_depth = 0


class PlainHtmlParser(HTMLParser):
    """Extract editorial text while dropping markup, code, and layout chrome."""

    SKIP = {"script", "style", "nav", "header", "footer", "aside", "form", "button", "table", "pre", "code", "svg", "noscript"}
    SKIP_CLASSES = {
        "mw-navigation", "mw-footer", "mw-panel", "mw-portlet", "toc", "mw-editsection",
        "catlinks", "mw-jump-link", "mw-indicators", "navbox", "metadata", "noprint",
    }
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._stack: list[tuple[str, bool]] = []
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = dict(attrs)
        classes = set((attr.get("class") or "").split())
        skip = tag in self.SKIP or bool(classes & self.SKIP_CLASSES)
        if skip:
            self._skip_depth += 1
        if tag not in self.VOID:
            self._stack.append((tag, skip))
        if tag in {"p", "br", "div", "li", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        for i in range(len(self._stack) - 1, -1, -1):
            if self._stack[i][0] == tag:
                self._skip_depth -= sum(int(skip) for _, skip in self._stack[i:])
                del self._stack[i:]
                break
        if tag in {"p", "br", "div", "li", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)


def _order_hocr_lines(page: dict[str, Any]) -> tuple[list[str], bool]:
    lines = page["lines"]
    bbox = page.get("bbox")
    page_width = (bbox[2] - bbox[0]) if bbox else 0
    boxed = [line for line in lines if line.get("bbox")]
    if len(boxed) != len(lines):
        return [line["text"] for line in lines], False
    if len(boxed) < 6 or page_width <= 0:
        return [line["text"] for line in lines], False

    narrow = [line for line in boxed if line["bbox"][2] - line["bbox"][0] < page_width * 0.76]
    starts = sorted(set(line["bbox"][0] for line in narrow))
    candidates = []
    for left, right in zip(starts, starts[1:]):
        gap = right - left
        lcount = sum(line["bbox"][0] <= left for line in narrow)
        rcount = sum(line["bbox"][0] >= right for line in narrow)
        if gap >= max(35, int(page_width * 0.12)) and lcount >= 3 and rcount >= 3:
            candidates.append((gap, left, right))
    if not candidates:
        return [line["text"] for line in sorted(boxed, key=lambda x: (x["bbox"][1], x["bbox"][0]))], False

    _, left_edge, right_edge = max(candidates)
    mid = (left_edge + right_edge) / 2
    left = [line for line in narrow if line["bbox"][0] < mid]
    right = [line for line in narrow if line["bbox"][0] >= mid]
    if len(left) < 3 or len(right) < 3:
        return [line["text"] for line in sorted(boxed, key=lambda x: (x["bbox"][1], x["bbox"][0]))], False
    full = [line for line in boxed if line not in narrow]
    left.sort(key=lambda x: (x["bbox"][1], x["bbox"][0]))
    right.sort(key=lambda x: (x["bbox"][1], x["bbox"][0]))
    full.sort(key=lambda x: (x["bbox"][1], x["bbox"][0]))
    ordered: list[dict[str, Any]] = []
    full_before_columns = bool(full) and min(x["bbox"][1] for x in full) < min(x["bbox"][1] for x in left + right)
    if full_before_columns:
        ordered.extend(full)
    ordered.extend(left)
    ordered.extend(right)
    if full and not full_before_columns:
        ordered.extend(full)
    return [line["text"] for line in ordered], True


def _hocr_pages(raw: str) -> tuple[list[str], int]:
    parser = HocrParser()
    parser.feed(raw)
    parser.close()
    pages: list[str] = []
    columns = 0
    for page in parser.pages:
        ordered, split = _order_hocr_lines(page)
        columns += int(split)
        pages.append("\n".join(ordered))
    if not pages:
        plain = PlainHtmlParser()
        plain.feed(raw)
        plain.close()
        pages = ["".join(plain.parts)]
    return pages, columns


def _garbage_ratio(line: str) -> float:
    chars = [c for c in line if not c.isspace()]
    if not chars:
        return 0.0
    clean = sum(c.isalnum() or c in "'’.,!?;:()[]%&+-/\"" for c in chars)
    return 1.0 - clean / len(chars)


def clean_ocr(text: str) -> tuple[str, dict[str, int | float]]:
    """Apply conservative OCR line cleanup and return measured cleanup counts."""
    text = html.unescape(text).replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = text.splitlines()
    output: list[str] = []
    counts: collections.Counter[str] = collections.Counter()
    for line in raw_lines:
        line = re.sub(r"[\t\u00a0 ]+", " ", line).strip()
        if not line:
            counts["blank_lines"] += 1
            continue
        if _BOILERPLATE.match(line):
            counts["boilerplate_lines"] += 1
            continue
        noise = _garbage_ratio(line)
        suspicious = line.count("\ufffd") / max(1, len(line))
        if len(line) >= 12 and (noise > 0.42 or suspicious > 0.015 or sum(c.isalpha() for c in line) / len(line) < 0.22):
            counts["ocr_garbage_lines"] += 1
            counts["ocr_garbage_chars"] += len(line)
            continue
        output.append(line)

    joined = "\n".join(output)
    dehyphenated, n = _HYPHEN.subn(r"\1\2", joined)
    counts["dehyphenations"] = n
    counts["input_lines"] = len(raw_lines)
    counts["input_chars"] = sum(len(x) for x in raw_lines)
    counts["kept_lines"] = len(output)
    counts["garbage_line_ratio"] = counts["ocr_garbage_lines"] / max(1, len(raw_lines))
    counts["garbage_char_ratio"] = counts["ocr_garbage_chars"] / max(1, sum(len(x) for x in raw_lines))
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", dehyphenated)]
    return "\n".join(p for p in paragraphs if p), dict(counts)


def _read_text(path: Path) -> str:
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        return f.read()


def _source_pages(path: Path) -> tuple[list[str], int, bool]:
    raw = _read_text(path)
    name = path.name.lower()
    if "hocr" in name and (name.endswith((".html", ".html.gz", ".hocr", ".hocr.gz"))):
        pages, columns = _hocr_pages(raw)
        return pages, columns, True
    if name.endswith((".html", ".htm", ".html.gz", ".htm.gz")):
        parser = PlainHtmlParser()
        parser.feed(raw)
        parser.close()
        return ["".join(parser.parts)], 0, False
    parts = raw.split("\f")
    pages = [part for part in parts if part.strip()] or [raw]
    return pages, 0, len(parts) > 1


def _selected_lookup(source_root: Path) -> dict[str, dict[str, Any]]:
    selection_path = source_root / "selection.json"
    if not selection_path.exists():
        return {}
    data = json.loads(selection_path.read_text(encoding="utf-8"))
    result: dict[str, dict[str, Any]] = {}
    for row in data.get("selected", {}).values():
        names = [row.get("djvu", {}).get("name")]
        names.extend(row.get("alts", []))
        for name in names:
            if name:
                result[Path(name).name.casefold()] = row
    return result


def infer_issue(path: Path, selected: dict[str, dict[str, Any]]) -> dict[str, Any]:
    row = selected.get(path.name.casefold(), {})
    issue = row.get("issue")
    date = row.get("cover_date")
    source_id = row.get("identifier")
    if issue is None:
        match = re.search(r"(?:issue|vol(?:ume)?)[\s_#.-]*(\d{1,4})", path.name, re.I)
        issue = int(match.group(1)) if match else None
    if not date:
        match = re.search(r"(?<!\d)(19\d{2}|20\d{2})[-_. ](0?[1-9]|1[0-2])(?:[-_. ]\d{1,2})?", path.name)
        if match:
            date = f"{match.group(1)}-{int(match.group(2)):02d}"
    if not source_id:
        source_id = path.stem
    return {"issue": issue, "date": date, "source_item": source_id}


def page_record(
    text: str,
    *,
    doc_id: str,
    origin: str,
    rights_note: str,
    issue: int | str | None = None,
    date: str | None = None,
    page: int | None = None,
    revision: str | int | None = None,
    license: str | None = None,
    source_group: str = "retro_magazine",
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    cleaned, cleanup = clean_ocr(text)
    reasons = PS.reasons(PS.features(cleaned))
    words = _WORD.findall(cleaned)
    if reasons:
        state = "policy_excluded"
    elif len(words) < G1_MIN_WORDS_FOR_SIGNATURE:
        reasons = ["too_short_for_sig"]
        state = "too_short_for_sig"
    elif _PERSONA.search(cleaned):
        reasons = ["persona_marker"]
        state = "persona_marker"
    elif _REFUSAL.search(cleaned):
        reasons = ["refusal_marker"]
        state = "refusal_marker"
    else:
        state = "kept"
    stats: dict[str, Any] = {"state": state, "reasons": reasons, **cleanup, "chars": len(cleaned), "words": len(words)}
    if state != "kept":
        return None, stats
    return {
        "text": cleaned,
        "id": doc_id,
        "source_group": source_group,
        "meta": {
            "issue": issue,
            "date": date,
            "page": page,
            "revision": revision,
            "license": license,
            "normalizer_version": NORMALIZER_VERSION,
            "policy_version": PS.RULE_VERSION,
            "policy_screen": "g1_screen_v1 rules + task-specific persona/refusal exclusion",
        },
        "origin": origin,
        "rights_note": rights_note,
    }, stats


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    temp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with temp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    temp.replace(path)
    return n


def _line_counters(items: list[dict[str, Any]]) -> dict[str, Any]:
    c: collections.Counter[str] = collections.Counter()
    for row in items:
        c[row["state"]] += 1
        for reason in row.get("reasons", []):
            c["reason:" + reason] += 1
        for k in ("input_lines", "input_chars", "kept_lines", "boilerplate_lines", "ocr_garbage_lines", "ocr_garbage_chars", "dehyphenations"):
            c[k] += int(row.get(k, 0))
    c["garbage_line_ratio"] = c["ocr_garbage_lines"] / max(1, c["input_lines"])
    c["garbage_char_ratio"] = c["ocr_garbage_chars"] / max(1, c["input_chars"])
    c["total_chars"] = sum(int(x.get("chars", 0)) for x in items)
    c["kept_chars"] = sum(int(x.get("chars", 0)) for x in items if x["state"] == "kept")
    c["char_keep_rate"] = c["kept_chars"] / max(1, c["total_chars"])
    c["estimated_tokens_chars_div_4_2"] = round(c["total_chars"] / 4.2)
    c["estimated_kept_tokens_chars_div_4_2"] = round(c["kept_chars"] / 4.2)
    return dict(c)


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    src = Path(args.input)
    pages, columns, page_numbers_known = _source_pages(src)
    kept: list[dict[str, Any]] = []
    stats: list[dict[str, Any]] = []
    for page_no, page_text in enumerate(pages, start=1):
        row, stat = page_record(
            page_text,
            doc_id=f"{args.source_id}:p{page_no}" if page_numbers_known else args.source_id,
            origin=args.origin,
            rights_note=args.rights_note,
            issue=args.issue,
            date=args.date,
            page=page_no if page_numbers_known else None,
            revision=args.revision,
            license=args.license,
            source_group=args.source_group,
        )
        stats.append(stat)
        if row:
            kept.append(row)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = _write_jsonl(output, kept)
    report = {
        "input": str(src),
        "input_bytes": src.stat().st_size,
        "source_id": args.source_id,
        "source_group": args.source_group,
        "pages_examined": len(pages),
        "pages_column_split_detected": columns,
        "counts": _line_counters(stats),
        "keep_rate": count / max(1, len(pages)),
        "page_numbers_known": page_numbers_known,
        "screened_records": count,
        "estimated_tokens_method": "chars/4.2; tokenizer runtime unavailable on this Mac",
        "revision": args.revision,
        "license": args.license,
    }
    count_path = output.with_suffix(".counts.json")
    tmp = count_path.with_suffix(count_path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(count_path)
    return report


def run_local(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.source_root)
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    if any(outdir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {outdir}")
    catalog_path = root / "catalog.json"
    discovery_path = root / "discovery.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8")) if catalog_path.exists() else []
    discovery = json.loads(discovery_path.read_text(encoding="utf-8")) if discovery_path.exists() else []
    selected = _selected_lookup(root)
    source_dirs = [root / name for name in ("raw", "text", "clean")]
    extensions = ("*.txt", "*.html", "*.htm", "*.txt.gz", "*.html.gz")
    files = sorted({p for d in source_dirs if d.exists() for pattern in extensions for p in d.rglob(pattern) if p.is_file()})
    kept: list[dict[str, Any]] = []
    stats: list[dict[str, Any]] = []
    columns = 0
    for path in files:
        meta = infer_issue(path, selected)
        pages, page_columns, page_numbers_known = _source_pages(path)
        columns += page_columns
        for page_no, page_text in enumerate(pages, start=1):
            row, stat = page_record(
                page_text,
                doc_id=f"nintendo-power:{meta['source_item']}:p{page_no}" if page_numbers_known else f"nintendo-power:{meta['source_item']}",
                origin=f"https://archive.org/details/{meta['source_item']}",
                rights_note="Copyright status not specified in the local metadata; Internet Archive access is not a training license.",
                issue=meta["issue"],
                date=meta["date"],
                page=page_no if page_numbers_known else None,
                revision=meta.get("revision"),
                license=meta.get("license"),
            )
            stats.append(stat)
            if row:
                row["meta"]["source_item"] = meta["source_item"]
                row["meta"]["relative_path"] = str(path.relative_to(root))
                kept.append(row)
    dest = outdir / "nintendo_power_screened_input_v1.jsonl"
    n_kept = _write_jsonl(dest, kept)
    report = {
        "normalizer_version": NORMALIZER_VERSION,
        "policy_version": PS.RULE_VERSION,
        "source_root": str(root),
        "catalog_records": len(catalog),
        "discovery_records": len(discovery),
        "selected_issue_records": len(json.loads((root / "selection.json").read_text(encoding="utf-8")).get("selected", {})) if (root / "selection.json").exists() else 0,
        "text_files_found": len(files),
        "pages_examined": len(stats),
        "pages_column_split_detected": columns,
        "counts": _line_counters(stats),
        "screened_records": n_kept,
        "input_status": "screened" if files else "metadata_only_no_text_payloads",
        "input_files": [str(p.relative_to(root)) for p in files],
        "rights_note": "Local metadata does not grant training rights; preserve item-level rights notes in downstream provenance.",
        "token_estimate_method": "chars/4.2 fallback; frozen tokenizer JSON exists locally but tokenizers runtime is unavailable.",
    }
    count_path = outdir / "nintendo_power_screen_counts_v1.json"
    tmp = count_path.with_suffix(count_path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(count_path)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    local = sub.add_parser("local", help="screen local Nintendo Power OCR derivatives without fetching")
    local.add_argument("--source-root", required=True, type=Path)
    local.add_argument("--out-dir", required=True, type=Path)
    probe = sub.add_parser("probe", help="normalize and screen a single <=5 MB source probe")
    probe.add_argument("--input", required=True, type=Path)
    probe.add_argument("--out", required=True, type=Path)
    probe.add_argument("--source-id", required=True)
    probe.add_argument("--origin", required=True)
    probe.add_argument("--rights-note", required=True)
    probe.add_argument("--source-group", default="retro_magazine")
    probe.add_argument("--issue")
    probe.add_argument("--date")
    probe.add_argument("--revision")
    probe.add_argument("--license")
    args = ap.parse_args()
    result = run_local(args) if args.command == "local" else run_probe(args)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
