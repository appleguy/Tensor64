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
import hashlib
import html
from html.parser import HTMLParser
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import policy_screen_pretrain_v1 as PS  # noqa: E402

NORMALIZER_VERSION = "retro-source-normalizer-v1"
G1_MIN_WORDS_FOR_SIGNATURE = 5
IA_MIN_PASSAGE_CHARS = 500
IA_MAX_PASSAGE_CHARS = 20_000
IA_TARGET_PASSAGE_CHARS = 8_000
IA_DEFAULT_TOKENIZER = Path(
    "/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/"
    "frozen8k_tokenizer_with_metadata_v1"
)
IA_MANUAL_OCR_DROP_RECOMMENDATIONS = {
    "Nintendo_Ultra64_Programming_Manual": (
        "9 of 10 deterministic random kept-passage excerpts show visible OCR corruption, "
        "including symbol/letter substitutions in API and prose text (for example passages 0002, 0004, 0005, 0013, 0019, 0020, 0023, 0027, and 0029); passage 0024 is the readable exception."
    ),
    "diddy-kong-racing-n64-manual-nus-ndye-usa": (
        "Both kept passages (2 of 2) show pervasive OCR substitutions in the random excerpts, "
        "including the cover text and the first gameplay instructions."
    ),
}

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


_IA_SUFFIXES = (
    ("_hocr_searchtext.txt.gz", "OCR Search Text", 2),
    ("_hocr.html", "hOCR", 1),
    ("_djvu.txt", "DjVuTXT", 0),
)
_MONTHS = {
    name.casefold(): f"{i:02d}"
    for i, names in enumerate((
        ("january", "jan"), ("february", "feb"), ("march", "mar"),
        ("april", "apr"), ("may",), ("june", "jun"), ("july", "jul"),
        ("august", "aug"), ("september", "sep", "sept"), ("october", "oct"),
        ("november", "nov"), ("december", "dec"),
    ), start=1) for name in names
}


def _ia_base_name(filename: str) -> str:
    low = filename.casefold()
    for suffix, _, _ in _IA_SUFFIXES:
        if low.endswith(suffix):
            return filename[:-len(suffix)]
    return Path(filename).stem


def parse_ia_issue_filename(filename: str) -> dict[str, Any]:
    """Read issue/date hints from the derivative filename without guessing from content."""
    base = _ia_base_name(filename)
    title = re.sub(r"\s+", " ", re.sub(r"[_]+", " ", base)).strip(" ._-\t")
    low = title.casefold()
    issue: int | None = None
    volume: int | None = None

    issue_match = re.search(r"\bissue\s*[#._ -]*0*(\d{1,4})\b", low)
    vol_no = re.search(
        r"\b(?:volume|vol|v)\.?\s*0*(\d+)\s*[._ -]*?(?:number|no\.?|n)\.?\s*0*(\d+)\b",
        low,
    )
    if issue_match:
        issue = int(issue_match.group(1))
        if vol_no:
            volume = int(vol_no.group(1))
    elif vol_no:
        volume, issue = int(vol_no.group(1)), int(vol_no.group(2))
    else:
        issue_match = re.search(r"\b(?:no\.?|number|vol(?:ume)?)\s*[#._ -]*0*(\d{1,4})\b", low)
        if issue_match:
            issue = int(issue_match.group(1))
        elif re.search(r"\bretro\s+gamer\b", low):
            tail = re.search(r"\b(\d{1,4})\s*$", low)
            if tail:
                issue = int(tail.group(1))
        elif "byte" in low:
            byte_volume_issue = re.search(r"\bbyte\s+0*(\d{1,2})-(\d{1,2})\b", low)
            if byte_volume_issue:
                volume, issue = int(byte_volume_issue.group(1)), int(byte_volume_issue.group(2))
        elif "magazine" in low:
            magazine_issue = re.search(r"\bmagazine\s*0*(\d{1,4})\b", low)
            if magazine_issue:
                issue = int(magazine_issue.group(1))
        elif "compute" in low:
            compute = re.search(r"\bcompute\s+0*(\d{1,4})\b", low)
            if compute:
                issue = int(compute.group(1))

    date: str | None = None
    # Month names may be a single month or a range (July-August 1988).
    month_words = "|".join(sorted(_MONTHS, key=len, reverse=True))
    named = re.search(
        rf"\b({month_words})(?:\s*[-/&]\s*({month_words}))?\s*,?\s+(19\d{{2}}|20\d{{2}})\b",
        low,
    )
    if named:
        date = f"{named.group(3)}-{_MONTHS[named.group(1)]}"
    else:
        reverse_named = re.search(
            rf"\b(19\d{{2}}|20\d{{2}})\s+({month_words})(?:\s*[-/&]\s*({month_words}))?\b",
            low,
        )
        if reverse_named:
            date = f"{reverse_named.group(1)}-{_MONTHS[reverse_named.group(2)]}"
        else:
            year_month = re.search(r"\b(19\d{2}|20\d{2})[-_ .](0?[1-9]|1[0-2])\b", low)
            if year_month:
                date = f"{year_month.group(1)}-{int(year_month.group(2)):02d}"
            else:
                season = re.search(r"\b(19\d{2}|20\d{2})[-_ ](spring|summer|fall|autumn|winter)\b", low)
                if season:
                    label = "fall" if season.group(2) == "autumn" else season.group(2)
                    date = f"{season.group(1)}-{label.title()}"
                else:
                    year_season = re.search(r"\b(spr|sum|fal|win)(\d{2})\b", low)
                    if year_season:
                        year = int(year_season.group(2))
                        year += 1900 if year >= 70 else 2000
                        season_name = {"spr": "Spring", "sum": "Summer", "fal": "Fall", "win": "Winter"}[year_season.group(1)]
                        date = f"{year}-{season_name}"

    result: dict[str, Any] = {"title": title, "issue": issue, "date": date}
    if volume is not None:
        result["volume"] = volume
    return result


def select_ia_derivatives(fetch_rows: list[dict[str, Any]], ia_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Choose one available derivative for each item/issue, preferring DjVuTXT."""
    grouped: dict[tuple[str, str], list[tuple[dict[str, Any], Path, int]]] = collections.defaultdict(list)
    missing: list[str] = []
    for row in fetch_rows:
        fmt = str(row.get("format", ""))
        priority = next((p for _, label, p in _IA_SUFFIXES if label.casefold() == fmt.casefold()), None)
        if priority is None:
            continue
        identifier = str(row.get("identifier", ""))
        filename = str(row.get("path", ""))
        source = ia_root / identifier / filename
        if not source.is_file():
            missing.append(f"{identifier}/{filename}")
            continue
        issue_key = _ia_base_name(Path(filename).name).casefold()
        grouped[(identifier, issue_key)].append((row, source, priority))

    selected: list[dict[str, Any]] = []
    for (identifier, issue_key), candidates in sorted(grouped.items()):
        row, source, priority = min(candidates, key=lambda x: (x[2], str(x[0].get("path", "")).casefold()))
        selected.append({
            "identifier": identifier,
            "issue_key": issue_key,
            "row": row,
            "path": source,
            "available_derivatives": [x[0].get("format") for x in sorted(candidates, key=lambda x: x[2])],
            "selected_priority": priority,
        })
    return selected, {"missing_files": missing, "issue_groups": len(selected)}


def _ocr_garbage_totals(text: str) -> tuple[int, int]:
    total = garbage = 0
    for line in text.splitlines() or [text]:
        visible = sum(not c.isspace() for c in line)
        if not visible:
            continue
        total += visible
        garbage += round(_garbage_ratio(line) * visible)
    return garbage, total


def _split_at_word_boundaries(text: str, max_chars: int) -> list[str]:
    remaining = text.strip()
    chunks: list[str] = []
    while len(remaining) > max_chars:
        cut = remaining.rfind(" ", 0, max_chars + 1)
        if cut < max_chars // 2:
            cut = remaining.find(" ", max_chars)
        if cut < 0:
            cut = max_chars
        part = remaining[:cut].strip()
        if part:
            chunks.append(part)
        remaining = remaining[cut:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def segment_ia_passages(pages: list[str]) -> tuple[list[str], int]:
    """Reflow OCR pages into approximately 8K character passages bounded to 500..20K."""
    page_chunks: list[str] = []
    for page in pages:
        flat = re.sub(r"\s+", " ", page).strip()
        if flat:
            page_chunks.extend(_split_at_word_boundaries(flat, IA_MAX_PASSAGE_CHARS))

    passages: list[str] = []
    pending = ""
    for chunk in page_chunks:
        candidate = f"{pending}\n\n{chunk}" if pending else chunk
        if pending and len(candidate) > IA_TARGET_PASSAGE_CHARS and len(pending) >= IA_MIN_PASSAGE_CHARS:
            passages.append(pending)
            pending = chunk
        else:
            pending = candidate
    short_chars = 0
    if pending:
        if len(pending) < IA_MIN_PASSAGE_CHARS:
            if passages and len(passages[-1]) + 2 + len(pending) <= IA_MAX_PASSAGE_CHARS:
                passages[-1] += "\n\n" + pending
            else:
                short_chars = len(pending)
        else:
            passages.append(pending)

    # A single oversized OCR page can produce several neighboring chunks; combine
    # short end fragments without crossing the hard maximum.
    merged: list[str] = []
    for passage in passages:
        if len(passage) < IA_MIN_PASSAGE_CHARS and merged and len(merged[-1]) + 2 + len(passage) <= IA_MAX_PASSAGE_CHARS:
            merged[-1] += "\n\n" + passage
        else:
            merged.append(passage)
    return merged, short_chars


def _safe_stem(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-") or "retro_ia_item"


def _private_sample_report_path(path: Path) -> Path:
    resolved = path.resolve()
    repo_root = HERE.parents[1].resolve()
    if resolved == repo_root or repo_root in resolved.parents:
        raise ValueError("verbatim OCR sample reports must be written outside the Git repository")
    return resolved


def _load_ia_tokenizer(path: Path) -> tuple[Any | None, str, str | None]:
    if not path.exists():
        return None, "chars/4.2", f"tokenizer path does not exist: {path}"
    tokenizer_file = path
    if path.is_dir():
        direct = path / "tokenizer.json"
        tokenizer_file = direct if direct.is_file() else next(iter(sorted(path.rglob("tokenizer.json"))), path)
    if not tokenizer_file.is_file():
        return None, "chars/4.2", f"no tokenizer.json found under: {path}"
    try:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_file))
        return tokenizer, "frozen_tokenizers_tokenizer_json", str(tokenizer_file)
    except Exception as exc:
        return None, "chars/4.2", f"could not load {tokenizer_file}: {type(exc).__name__}: {exc}"


def _estimate_ia_tokens(text: str, tokenizer: Any | None) -> int:
    if tokenizer is None:
        return round(len(text) / 4.2)
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def _short_sample(text: str, max_chars: int = 320) -> str:
    if len(text) <= max_chars:
        return text
    boundary = text.rfind(" ", 0, max_chars)
    if boundary < max_chars // 2:
        boundary = max_chars
    return text[:boundary].rstrip() + " …"


def _write_ia_report(
    path: Path,
    result: dict[str, Any],
    samples: dict[str, list[dict[str, str]]],
    *,
    include_sample_text: bool = False,
    private_sample_report: Path | None = None,
) -> None:
    lines = [
        "# Retro IA derivative screen results (2026-10-20)",
        "",
        "## Method",
        "",
        f"- Input: `{result['source_root']}`; metadata: `{result['fetch_list']}`.",
        "- One derivative per filename-level issue was screened, preferring DjVuTXT, then hOCR, then OCR Search Text. Missing local derivatives were recorded and never substituted with a second copy of the same issue.",
        f"- Passage bounds: {IA_MIN_PASSAGE_CHARS:,}–{IA_MAX_PASSAGE_CHARS:,} characters, with an {IA_TARGET_PASSAGE_CHARS:,}-character target. OCR line cleanup runs before segmentation.",
        "- Policy: `g1_screen_v1.py normalized_g1_v1`, `--min-edu 0`; G1 signatures are retained. Persona markers are flagged by the existing screen and refusals are excluded.",
        f"- Token estimates: `{result['token_estimate_method']}` ({result.get('tokenizer_detail') or 'chars/4.2 fallback'}). Counts are per passage with no added special tokens.",
        "- OCR garbage ratio is the weighted share of non-whitespace characters classified as punctuation/replacement debris, measured after derivative text extraction and after OCR cleanup.",
        "- Rights notes are copied into each screened passage's `meta.rights_note`; no licence gate was applied.",
        "",
        "## Per-item results",
        "",
        "| Item | Source group | Issues | Passages candidate/kept | Chars candidate/kept | Estimated kept tokens | Keep rate | OCR garbage before → after | Top policy exclusions |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in result["items"]:
        top = ", ".join(f"{r['reason']} ({r['count']})" for r in item["top_policy_exclusion_reasons"]) or "none"
        lines.append(
            f"| {item['title']} (`{item['identifier']}`) | `{item['source_group']}` | {item['issues']} | "
            f"{item['candidate_passages']:,}/{item['kept_passages']:,} | "
            f"{item['candidate_chars']:,}/{item['kept_chars']:,} | {item['estimated_kept_tokens']:,} | "
            f"{item['keep_rate']:.1%} | {item['ocr_garbage_ratio_before']:.2%} → {item['ocr_garbage_ratio_after']:.2%} | {top} |"
        )
    totals = result["totals"]
    lines.extend([
        "",
        "## Totals",
        "",
        f"- Issues screened: {totals['issues']:,}; passages: {totals['candidate_passages']:,} candidate, {totals['kept_passages']:,} kept ({totals['keep_rate']:.1%}).",
        f"- Cleaned characters: {totals['candidate_chars']:,} candidate, {totals['kept_chars']:,} kept; estimated kept tokens: {totals['estimated_kept_tokens']:,}.",
        f"- Missing listed derivatives: {len(result['missing_files']):,}; no duplicate issue derivatives were included.",
        "",
        "## OCR quality drop candidates",
        "",
    ])
    drop_items = [item for item in result["items"] if item["ocr_quality_drop_recommended"]]
    if drop_items:
        lines.append("Items recommended for exclusion after OCR review:")
        for item in drop_items:
            evidence = item.get("ocr_quality_drop_evidence")
            if evidence:
                lines.append(f"- `{item['identifier']}` ({item['title']}): {evidence}")
            else:
                lines.append(
                    f"- `{item['identifier']}` ({item['title']}): character-quality review threshold exceeded; "
                    f"before {item['ocr_garbage_ratio_before']:.2%}, after {item['ocr_garbage_ratio_after']:.2%}; "
                    f"garbage lines removed {item['ocr_garbage_line_ratio_removed']:.2%}."
                )
    else:
        lines.append("No items were recommended for exclusion after OCR review.")
    lines.append(
        "The punctuation/replacement-character ratios do not measure alphabetic OCR substitutions; the recommendations above come from the random kept-passage excerpts below."
        if include_sample_text else
        "The punctuation/replacement-character ratios do not measure alphabetic OCR substitutions; the recommendations above come from the random samples listed in the private report referenced below."
    )
    filename_gaps = [
        issue
        for item in result["items"]
        for issue in item["issues_detail"]
        if issue["issue"] is None or issue["date"] is None
    ]
    lines.extend(["", "## Filename metadata gaps", ""])
    if filename_gaps:
        lines.append("Issue number and date stay null when the derivative filename does not encode them:")
        for issue in filename_gaps:
            lines.append(
                f"- `{issue['identifier']}/{issue['source_filename']}` — "
                f"issue {issue['issue'] if issue['issue'] is not None else 'unknown'}, "
                f"date {issue['date'] if issue['date'] is not None else 'unknown'}."
            )
    else:
        lines.append("Every screened issue filename supplied an issue number and date.")
    sample_intro = (
        "Each excerpt is a verbatim prefix of a deterministically sampled kept passage, capped at 320 characters; up to 10 are shown per source group (all are shown when fewer than 10 passed)."
        if include_sample_text else
        f"Verbatim excerpts are stored in the private sample report at `{private_sample_report}`; this report lists only the sampled passage IDs."
    )
    lines.extend([
        "",
        "## Random kept passage excerpts",
        "",
        sample_intro,
    ])
    for group in sorted(samples):
        lines.extend(["", f"### `{group}`", ""])
        if not samples[group]:
            lines.append("No kept passages.")
            continue
        for sample in samples[group]:
            if include_sample_text:
                lines.extend([f"**{sample['id']}** — {sample['title']}", "", f"> {sample['text']}", ""])
            else:
                lines.append(f"- `{sample['id']}` — {sample['title']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def run_ia(args: argparse.Namespace) -> dict[str, Any]:
    source_root = Path(args.source_root)
    manifest_path = Path(args.fetch_list)
    outdir = Path(args.out_dir)
    sample_report = _private_sample_report_path(Path(args.sample_report))
    scratch_root = Path(args.scratch_root)
    if not source_root.is_dir():
        raise FileNotFoundError(f"IA source root not found: {source_root}")
    fetch_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fetch_rows = fetch_manifest.get("files")
    if not isinstance(fetch_rows, list):
        raise ValueError("fetch list must contain a files array")
    selected, selection_stats = select_ia_derivatives(fetch_rows, source_root)
    by_item: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for issue in selected:
        by_item[issue["identifier"]].append(issue)
    identifiers = sorted({str(row.get("identifier", "")) for row in fetch_rows if row.get("identifier")})
    scratch_root.mkdir(parents=True, exist_ok=True)
    tokenizer, token_method, tokenizer_detail = _load_ia_tokenizer(Path(args.tokenizer))
    if outdir.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {outdir}")
    if not 1 <= args.workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    g1_script = HERE / "g1_screen_v1.py"
    if not g1_script.is_file():
        raise FileNotFoundError(f"G1 screen script not found: {g1_script}")

    outdir.mkdir(parents=True, exist_ok=False)
    item_results: list[dict[str, Any]] = []
    overall_counts: collections.Counter[str] = collections.Counter()
    samples: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    sample_seen: collections.Counter[str] = collections.Counter()
    sample_rngs: dict[str, random.Random] = {}

    with tempfile.TemporaryDirectory(prefix="retro-ia-", dir=scratch_root) as temp_name:
        temp_root = Path(temp_name)
        input_dir = temp_root / "inputs"
        g1_out = temp_root / "g1"
        input_dir.mkdir()
        g1_out.mkdir()

        for identifier in identifiers:
            issues = sorted(by_item.get(identifier, []), key=lambda x: x["issue_key"])
            safe = _safe_stem(identifier)
            normalized_path = input_dir / f"{safe}.jsonl"
            issue_results: list[dict[str, Any]] = []
            metadata_by_normalized_id: dict[str, dict[str, Any]] = {}
            input_garbage = input_nonspace = 0
            output_garbage = output_nonspace = 0
            input_lines = removed_garbage_lines = 0
            candidate_passages = candidate_chars = candidate_tokens = 0

            with normalized_path.open("w", encoding="utf-8") as writer:
                for issue_info in issues:
                    row = issue_info["row"]
                    path = issue_info["path"]
                    parsed = parse_ia_issue_filename(path.name)
                    raw_pages, columns, page_numbers_known = _source_pages(path)
                    cleaned_pages: list[str] = []
                    issue_stats: collections.Counter[str] = collections.Counter()
                    before_bad = before_total = after_bad = after_total = 0
                    for raw_page in raw_pages:
                        bad, total = _ocr_garbage_totals(raw_page)
                        before_bad += bad
                        before_total += total
                        cleaned, cleanup = clean_ocr(raw_page)
                        bad_after, total_after = _ocr_garbage_totals(cleaned)
                        after_bad += bad_after
                        after_total += total_after
                        for key in ("input_chars", "input_lines", "ocr_garbage_chars", "ocr_garbage_lines", "boilerplate_lines", "dehyphenations"):
                            issue_stats[key] += int(cleanup.get(key, 0))
                        if cleaned:
                            cleaned_pages.append(cleaned)
                    passages, short_text_chars = segment_ia_passages(cleaned_pages)
                    issue_id = f"{identifier}:{_safe_stem(issue_info['issue_key'])}"
                    provenance = {
                        "identifier": identifier,
                        "title": parsed["title"],
                        "item_title": row.get("title"),
                        "issue": parsed["issue"],
                        "date": parsed["date"],
                        "volume": parsed.get("volume"),
                        "derivative_used": row.get("format"),
                        "source_filename": row.get("path"),
                        "source_path": f"{identifier}/{row.get('path')}",
                        "origin_url": row.get("origin_url"),
                        "rights_note": row.get("rights_note"),
                        "source_group": row.get("source_group", "retro_magazine"),
                        "revision": row.get("rev"),
                        "license": row.get("license"),
                        "source_pages": len(raw_pages),
                        "hocr_column_pages": columns,
                        "page_numbers_known": page_numbers_known,
                    }
                    item_candidate_chars = 0
                    item_candidate_tokens = 0
                    for passage_index, text in enumerate(passages, start=1):
                        normalized_id = f"ia:{issue_id}:passage-{passage_index:04d}"
                        meta = {**provenance, "passage_index": passage_index}
                        record = {"id": normalized_id, "text": text, "source_group": provenance["source_group"], "meta": meta}
                        writer.write(json.dumps(record, ensure_ascii=False) + "\n")
                        metadata_by_normalized_id[f"normalized_g1_v1:{normalized_id}"] = meta
                        chars = len(text)
                        tokens = _estimate_ia_tokens(text, tokenizer)
                        item_candidate_chars += chars
                        item_candidate_tokens += tokens
                    issue_result = {
                        **provenance,
                        "issue_key": issue_info["issue_key"],
                        "available_derivatives": issue_info["available_derivatives"],
                        "input_bytes": path.stat().st_size,
                        "passages": len(passages),
                        "candidate_chars": item_candidate_chars,
                        "estimated_tokens": item_candidate_tokens,
                        "short_text_chars_below_minimum": short_text_chars,
                        "ocr_garbage_chars_before": before_bad,
                        "ocr_nonspace_chars_before": before_total,
                        "ocr_garbage_ratio_before": before_bad / max(1, before_total),
                        "ocr_garbage_chars_after": after_bad,
                        "ocr_nonspace_chars_after": after_total,
                        "ocr_garbage_ratio_after": after_bad / max(1, after_total),
                        "ocr_garbage_lines_removed": int(issue_stats["ocr_garbage_lines"]),
                        "input_lines": int(issue_stats["input_lines"]),
                        "input_chars": int(issue_stats["input_chars"]),
                        "boilerplate_lines_removed": int(issue_stats["boilerplate_lines"]),
                        "dehyphenations": int(issue_stats["dehyphenations"]),
                    }
                    issue_results.append(issue_result)
                    input_lines += issue_result["input_lines"]
                    removed_garbage_lines += issue_result["ocr_garbage_lines_removed"]
                    input_garbage += before_bad
                    input_nonspace += before_total
                    output_garbage += after_bad
                    output_nonspace += after_total
                    candidate_passages += len(passages)
                    candidate_chars += item_candidate_chars
                    candidate_tokens += item_candidate_tokens

            # Run the existing screen once per IA item so its standard counts file
            # and output schema stay aligned with the other normalized G1 sources.
            g1_cmd = [
                sys.executable, str(g1_script), "normalized_g1_v1", str(normalized_path), str(g1_out),
                "--min-edu", "0", "--workers", str(args.workers),
            ]
            proc = subprocess.run(g1_cmd, capture_output=True, text=True)
            if proc.returncode:
                raise RuntimeError(
                    f"G1 screening failed for {identifier} (exit {proc.returncode}): "
                    f"{(proc.stderr or proc.stdout)[-3000:]}"
                )
            stage_jsonl = g1_out / f"{safe}.jsonl"
            stage_counts_path = g1_out / f"{safe}.counts.json"
            g1_counts_doc = json.loads(stage_counts_path.read_text(encoding="utf-8"))
            g1_counts = g1_counts_doc.get("counts", {})
            final_jsonl = outdir / f"{safe}.jsonl"
            kept_rows: list[dict[str, Any]] = []
            kept_chars = kept_tokens = 0
            if stage_jsonl.exists():
                with stage_jsonl.open(encoding="utf-8") as source:
                    for line in source:
                        if not line.strip():
                            continue
                        kept = json.loads(line)
                        source_meta = metadata_by_normalized_id.get(kept.get("id"))
                        if source_meta is None:
                            raise ValueError(f"G1 output id has no IA provenance mapping: {kept.get('id')}")
                        kept["meta"].update(source_meta)
                        kept_rows.append(kept)
                        kept_chars += len(kept["text"])
                        kept_tokens += _estimate_ia_tokens(kept["text"], tokenizer)
                        group = kept["source_group"]
                        rng = sample_rngs.setdefault(
                            group,
                            random.Random(int(hashlib.sha256(group.encode("utf-8")).hexdigest()[:16], 16) ^ 20261020),
                        )
                        sample_seen[group] += 1
                        sample = {"id": kept["id"], "title": str(kept["meta"].get("title") or ""), "text": _short_sample(kept["text"])}
                        if len(samples[group]) < 10:
                            samples[group].append(sample)
                        else:
                            replacement = rng.randrange(sample_seen[group])
                            if replacement < 10:
                                samples[group][replacement] = sample
            with final_jsonl.open("w", encoding="utf-8") as writer:
                for kept in kept_rows:
                    writer.write(json.dumps(kept, ensure_ascii=False) + "\n")
            reason_counts = [
                {"reason": key[len("reason:"):], "count": int(value)}
                for key, value in g1_counts.items() if key.startswith("reason:") and int(value) > 0
            ]
            reason_counts.sort(key=lambda x: (-x["count"], x["reason"]))
            before_ratio = input_garbage / max(1, input_nonspace)
            after_ratio = output_garbage / max(1, output_nonspace)
            garbage_line_ratio = removed_garbage_lines / max(1, input_lines)
            title = next((x["row"].get("title") for x in issues if x["row"].get("title")), identifier)
            source_group = next((x["row"].get("source_group") for x in issues), "retro_magazine")
            issue_count = len(issues)
            kept_passages = int(g1_counts.get("kept", len(kept_rows)))
            item_result = {
                "identifier": identifier,
                "title": title,
                "source_group": source_group,
                "issues": issue_count,
                "candidate_passages": candidate_passages,
                "kept_passages": kept_passages,
                "candidate_chars": candidate_chars,
                "kept_chars": kept_chars,
                "estimated_candidate_tokens": candidate_tokens,
                "estimated_kept_tokens": kept_tokens,
                "keep_rate": kept_passages / max(1, candidate_passages),
                "ocr_garbage_ratio_before": before_ratio,
                "ocr_garbage_ratio_after": after_ratio,
                "ocr_garbage_line_ratio_removed": garbage_line_ratio,
                "ocr_quality_character_threshold_flag": after_ratio > 0.05 or garbage_line_ratio > 0.20,
                "ocr_quality_drop_recommended": (
                    after_ratio > 0.05 or garbage_line_ratio > 0.20
                    or identifier in IA_MANUAL_OCR_DROP_RECOMMENDATIONS
                ),
                "ocr_quality_drop_evidence": IA_MANUAL_OCR_DROP_RECOMMENDATIONS.get(identifier),
                "top_policy_exclusion_reasons": reason_counts[:5],
                "counts_file": f"{safe}.counts.json",
                "jsonl_file": f"{safe}.jsonl",
                "issues_detail": issue_results,
                "g1_counts": g1_counts,
                "estimated_tokens_method": token_method,
            }
            item_results.append(item_result)
            overall_counts.update({k: int(v) for k, v in g1_counts.items() if isinstance(v, (int, float))})
            per_file = {
                "source": "normalized_g1_v1",
                "source_root": str(source_root),
                "fetch_list": str(manifest_path),
                "normalizer_version": NORMALIZER_VERSION,
                "policy_version": PS.RULE_VERSION,
                "min_edu": 0,
                "token_estimate_method": token_method,
                "tokenizer_detail": tokenizer_detail,
                "item": item_result,
                "issues": issue_results,
                "g1_screen_counts": g1_counts_doc,
            }
            (outdir / f"{safe}.counts.json").write_text(json.dumps(per_file, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    totals = {
        "issues": sum(x["issues"] for x in item_results),
        "candidate_passages": sum(x["candidate_passages"] for x in item_results),
        "kept_passages": sum(x["kept_passages"] for x in item_results),
        "candidate_chars": sum(x["candidate_chars"] for x in item_results),
        "kept_chars": sum(x["kept_chars"] for x in item_results),
        "estimated_candidate_tokens": sum(x["estimated_candidate_tokens"] for x in item_results),
        "estimated_kept_tokens": sum(x["estimated_kept_tokens"] for x in item_results),
    }
    totals["keep_rate"] = totals["kept_passages"] / max(1, totals["candidate_passages"])
    result = {
        "normalizer_version": NORMALIZER_VERSION,
        "source_root": str(source_root),
        "fetch_list": str(manifest_path),
        "output_root": str(outdir),
        "screen_script": str(g1_script),
        "screen_source": "normalized_g1_v1",
        "min_edu": 0,
        "token_estimate_method": token_method,
        "tokenizer_detail": tokenizer_detail,
        "report": str(args.report),
        "private_sample_report": str(sample_report),
        "selection": selection_stats,
        "missing_files": selection_stats["missing_files"],
        "items": item_results,
        "totals": totals,
        "g1_counts": dict(overall_counts),
    }
    (outdir / "counts.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_ia_report(Path(args.report), result, samples, private_sample_report=sample_report)
    _write_ia_report(sample_report, result, samples, include_sample_text=True, private_sample_report=sample_report)
    return result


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
    ia = sub.add_parser("ia", help="screen already-fetched Internet Archive text derivatives")
    ia.add_argument("--source-root", required=True, type=Path)
    ia.add_argument("--fetch-list", required=True, type=Path)
    ia.add_argument("--out-dir", required=True, type=Path)
    ia.add_argument("--report", required=True, type=Path)
    ia.add_argument("--sample-report", type=Path)
    ia.add_argument(
        "--scratch-root", type=Path,
        default=Path("/Volumes/NVM/AI Agent Runtime/tmp/t64-data"),
    )
    ia.add_argument("--tokenizer", type=Path, default=IA_DEFAULT_TOKENIZER)
    ia.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.command == "local":
        result = run_local(args)
    elif args.command == "probe":
        result = run_probe(args)
    else:
        if args.sample_report is None:
            args.sample_report = args.out_dir / "private_sample_excerpts_v1.md"
        result = run_ia(args)
        result = {k: v for k, v in result.items() if k not in ("items", "g1_counts")}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
