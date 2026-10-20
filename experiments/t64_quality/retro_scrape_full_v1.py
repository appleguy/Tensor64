#!/usr/bin/env python3
"""Full, resumable extraction and normalization for the 2026-10-20 retro run.

Source text, extracted archive members, API responses, state, and JSONL outputs
stay below the private ``scrape/`` tree. Repository files contain code/tests and
the aggregate report only.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from typing import Any, Iterable
from urllib.parse import quote, urlencode, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import retro_scrape_v1 as RS  # noqa: E402

TASK_ID = "20261020-112045-a0c5"
DEFAULT_ROOT = RS.DEFAULT_OUT
MAX_PASSAGE_CHARS = 20_000
MIN_PASSAGE_CHARS = 500
STRATEGYWIKI_BATCH_SIZE = 50
STRATEGYWIKI_ENUM_LIMIT = 500
STRATEGYWIKI_HOURLY_CAP = 30
STRATEGYWIKI_CHUNK_HOURS = 12
MAX_API_RESPONSE_BYTES = 32 * 1024 * 1024

SITE_BY_ARCHIVE_GROUP = {
    "gamefaqs": "gamefaqs",
    "bbs_text": "textfiles",
    "community_wiki": "datacrystal",
}
ARCHIVE_SOURCE_GROUP = {
    "gamefaqs": "gamefaqs",
    "textfiles": "bbs_text",
    "datacrystal": "community_wiki",
}

GAMEFAQ_LANGUAGE_RE = re.compile(
    r"(?i)(?:spanish|french|german|italian|japanese|portuguese|chinese|korean|russian|dutch)"
)
GAMEFAQ_GUIDE_RE = re.compile(r"(?i)\b(?:faq|guide|walkthrough|strategy\s+guide|manual|maps?)\b")
GAMEFAQ_HEADER_RE = re.compile(
    r"(?i)^\s*(?:author|written\s+by|faq\s+by|guide\s+by|contact|e-?mail|"
    r"web\s*site|website|url|version|last\s+(?:updated|modified)|updated|"
    r"copyright|gamefaqs|platform|system|submitted\s+by)\s*[:=\-]"
)
GAMEFAQ_PERSON_RE = re.compile(r"(?i)^\s*(?:by\s+|author\s+|submitted\s+by\s+)\S+")
GAMEFAQ_TABLE_RE = re.compile(r"^\s*(?:\|.*\||\+[-=+| ]{4,}\+?|[-_=]{6,})\s*$")
TEXTFILES_BLOCKED_PATH_RE = re.compile(
    r"(?i)(?:^|[/\\])(?:crack(?:ing)?|passwords?|phreak(?:ing)?|exploits?|"
    r"warez|virus(?:es)?|malware|keygen|shellcode)(?:[/\\]|$)"
)
TEXTFILES_BLOCKED_RE = re.compile(
    r"(?i)\b(?:password\s+crack(?:ing|er)?|crack(?:ing)?\s+(?:a\s+)?passwords?|"
    r"buffer\s+overflow\s+exploit|shellcode|credential\s+theft|malware\s+payload|"
    r"backdoor\s+installation|phreaking\s+instructions|keygen(?:erator)?)\b"
)
CODE_EXTENSIONS = {
    ".asm", ".bas", ".bin", ".c", ".cc", ".cpp", ".exe", ".h", ".hpp",
    ".hex", ".java", ".js", ".o", ".pas", ".php", ".pl", ".py", ".s",
    ".src", ".zip",
}
BINARY_EXTENSIONS = {
    ".7z", ".a", ".bmp", ".class", ".dll", ".doc", ".gif", ".gz", ".jpg",
    ".jpeg", ".mp3", ".pdf", ".png", ".rar", ".so", ".wav", ".zip",
}
UU_BEGIN_RE = re.compile(r"(?im)^begin\s+[0-7]{3}\s+[^\n]+$")
HEX_ADDRESS_RE = re.compile(r"(?i)(?:0x)?[0-9a-f]{4,}")
SOURCE_CODE_RE = re.compile(
    r"(?i)(?:^\s*#\s*include\b|^\s*(?:int|char|void|long|float|double)\s+\w+\s*\(|"
    r"^\s*(?:def|class|function)\s+\w+|^\s*(?:mov|jmp|call|push|pop|lda|sta)\s+|"
    r"\b(?:printf|scanf|malloc|return\s+0)\s*\()"
)
ENGLISH_WORDS = {
    "a", "about", "after", "all", "also", "an", "and", "are", "as", "at",
    "be", "been", "before", "but", "by", "can", "do", "for", "from", "had",
    "has", "have", "he", "her", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "may", "more", "most", "not", "of", "on", "one", "or", "our",
    "out", "said", "so", "some", "such", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "to", "two", "up", "was", "we",
    "were", "what", "when", "where", "which", "who", "will", "with", "would", "you",
    "your",
}


def _is_hex_dump_line(line: str) -> bool:
    """Recognize address plus hex-byte groups in one linear pass."""
    tokens = line.replace(":", " ").split()
    suffix_valid = True
    suffix_groups = 0
    for token in reversed(tokens):
        address = HEX_ADDRESS_RE.search(token)
        if address and address.end() == len(token) and suffix_valid and suffix_groups >= 3:
            return True
        if len(token) < 2 or any(ch not in "0123456789abcdefABCDEF" for ch in token):
            suffix_valid = False
        else:
            # Each contiguous hex run can be partitioned into 2–4 digit groups.
            suffix_groups += len(token) // 2
    return False


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _create_record(path: Path, row: dict[str, Any]) -> str:
    """Publish one JSON record atomically without replacing an existing record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(row, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if path.exists():
        prior = json.loads(path.read_text(encoding="utf-8"))
        return "existing_same" if prior.get("text") == row.get("text") else "conflict_preserved"
    tmp = path.with_name(path.name + f".{os.getpid()}.{time.time_ns()}.tmp")
    with tmp.open("xb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    except FileExistsError:
        prior = json.loads(path.read_text(encoding="utf-8"))
        return "existing_same" if prior.get("text") == row.get("text") else "conflict_preserved"
    finally:
        tmp.unlink(missing_ok=True)
    return "written"


def _load_processed(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("source_key"):
                rows[str(row["source_key"])] = row
    return rows


def _write_processed(path: Path, row: dict[str, Any]) -> None:
    append_jsonl(path, row)


def split_passages(text: str, minimum: int = MIN_PASSAGE_CHARS, maximum: int = MAX_PASSAGE_CHARS) -> list[str]:
    """Split at word boundaries, keeping every returned passage in range."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < minimum:
        return []
    result: list[str] = []
    while len(text) > maximum:
        cut = text.rfind(" ", 0, maximum + 1)
        if cut < minimum:
            cut = maximum
        # Keep the last passage large enough instead of leaving an unusable tail.
        if 0 < len(text) - cut < minimum:
            desired = len(text) - minimum
            earlier = text.rfind(" ", minimum, desired + 1)
            cut = earlier if earlier >= minimum else desired
        result.append(text[:cut].strip())
        text = text[cut:].strip()
    if len(text) >= minimum:
        result.append(text)
    elif result:
        # This branch is only reachable for a pathological run of one long token.
        result[-1] = (result[-1] + " " + text).strip()
    return [part for part in result if minimum <= len(part) <= maximum]


def _english_prose(text: str) -> bool:
    words = [w.casefold() for w in re.findall(r"[A-Za-z]+", text)]
    if len(words) < 40:
        return False
    hits = sum(word in ENGLISH_WORDS for word in words)
    return hits >= 8 and hits / len(words) >= 0.06


def _strip_ascii_art_and_tables(lines: Iterable[str]) -> tuple[str, int, int]:
    out: list[str] = []
    art = tables = 0
    for line in lines:
        stripped = line.strip()
        if not stripped:
            out.append("")
            continue
        if RS.ASCII_ART.search(stripped) or (len(stripped) >= 8 and sum(ch.isalpha() for ch in stripped) / len(stripped) < 0.28):
            art += 1
            continue
        if GAMEFAQ_TABLE_RE.match(stripped) or stripped.count("|") >= 2:
            tables += 1
            continue
        out.append(stripped)
    return "\n".join(out), art, tables


def clean_gamefaqs_full(raw: str) -> tuple[str, str | None, dict[str, int]]:
    """Keep guide prose while removing header contacts, ASCII art, and tables."""
    if RS.EXPLOIT.search(raw):
        return "", "exploit_or_malware_instruction_marker", {}
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = RS.EMAIL.sub(" ", text)
    text = RS.PHONE.sub(" ", text)
    lines = text.splitlines()
    cleaned: list[str] = []
    in_body = False
    headers = 0
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            cleaned.append("")
            if index >= 8:
                in_body = True
            continue
        if GAMEFAQ_TABLE_RE.match(stripped) or stripped.count("|") >= 2 or RS.ASCII_ART.search(stripped):
            cleaned.append(stripped)
            continue
        is_header = bool(GAMEFAQ_HEADER_RE.match(stripped) or GAMEFAQ_PERSON_RE.match(stripped))
        if not in_body and index < 100 and (is_header or not re.search(r"[.!?].{18,}", stripped)):
            headers += 1
            continue
        in_body = True
        cleaned.append(stripped)
    text, art, tables = _strip_ascii_art_and_tables(cleaned)
    text = re.sub(r"(?im)^\s*(?:author|written\s+by|contact|e-?mail|web\s*site|website|url)\s*[:=].*$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    counts = {"header_lines": headers, "ascii_art_lines": art, "table_lines": tables}
    if not _english_prose(text):
        return "", "not_english_guide_prose", counts
    return text, None, counts


def _textfile_code_or_blob(raw: str, path: str) -> tuple[str, str | None, dict[str, int]]:
    suffix = Path(path).suffix.casefold()
    if suffix in CODE_EXTENSIONS:
        return "", "source_code_or_binary_extension", {}
    if TEXTFILES_BLOCKED_PATH_RE.search(path):
        return "", "cracking_or_exploit_path", {}
    if TEXTFILES_BLOCKED_RE.search(raw) or RS.EXPLOIT.search(raw):
        return "", "cracking_or_exploit_content", {}
    if "\x00" in raw:
        return "", "binary_payload", {}
    if UU_BEGIN_RE.search(raw):
        return "", "uuencoded_blob", {"uuencoded_markers": 1}
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    output: list[str] = []
    art = code = hex_lines = 0
    for line in lines:
        stripped = line.strip()
        if not stripped:
            output.append("")
            continue
        letters = sum(ch.isalpha() for ch in stripped)
        if RS.ASCII_ART.search(stripped) or (len(stripped) >= 12 and letters / len(stripped) < 0.28):
            art += 1
            continue
        if _is_hex_dump_line(stripped) or (len(stripped) >= 40 and sum(ch in "0123456789abcdefABCDEF " for ch in stripped) / len(stripped) > 0.9):
            hex_lines += 1
            continue
        if SOURCE_CODE_RE.search(stripped):
            code += 1
            continue
        output.append(stripped)
    meaningful = max(1, len(lines) - art - code - hex_lines)
    if code / max(1, len(lines)) > 0.12:
        return "", "source_code_content", {"ascii_art_lines": art, "code_lines": code, "hex_lines": hex_lines}
    if hex_lines / max(1, len(lines)) > 0.2:
        return "", "hex_dump_blob", {"ascii_art_lines": art, "code_lines": code, "hex_lines": hex_lines}
    text = "\n".join(output)
    text = RS.EMAIL.sub(" ", text)
    text = RS.PHONE.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not _english_prose(text):
        return "", "not_english_prose", {"ascii_art_lines": art, "code_lines": code, "hex_lines": hex_lines}
    if len(text) < MIN_PASSAGE_CHARS:
        return "", "too_short_for_500_char_passage", {"ascii_art_lines": art, "code_lines": code, "hex_lines": hex_lines}
    return text, None, {"ascii_art_lines": art, "code_lines": code, "hex_lines": hex_lines, "meaningful_lines": meaningful}


def clean_datacrystal_wikitext(raw: str) -> tuple[str, str | None, dict[str, int]]:
    if re.match(r"(?is)^\s*#redirect\b", raw):
        return "", "redirect", {}
    text = RS.wikitext_to_text(raw)
    lines = []
    code_lines = hex_lines = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            lines.append("")
        elif _is_hex_dump_line(stripped) or SOURCE_CODE_RE.search(stripped):
            code_lines += int(bool(SOURCE_CODE_RE.search(stripped)))
            hex_lines += int(_is_hex_dump_line(stripped))
        else:
            lines.append(stripped)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    stats = {"code_lines": code_lines, "hex_lines": hex_lines}
    if not _english_prose(text):
        return "", "not_english_prose", stats
    return text, None, stats


def _write_source_doc(
    *,
    root: Path,
    site: str,
    source_key: str,
    page_id: str,
    title: str,
    source_text: str,
    normalized_text: str,
    origin_url: str,
    fetched_at: str,
    revision: str | int | None,
    revision_timestamp: str | None,
    license_name: str,
    rights_note: str,
    source_name: str,
    source_path: str,
    source_archive_item: str | None,
    source_member_path: str,
    cleanup: dict[str, int] | None = None,
    save_raw: bool = False,
    forced_reason: str | None = None,
) -> dict[str, Any]:
    directory = root / site
    processed_path = directory / "full_processed.jsonl"
    raw_name = RS.safe_name(page_id) + ".txt"
    if save_raw:
        RS.write_once(directory / "raw" / raw_name, source_text.encode("utf-8", "replace"))

    passages = split_passages(normalized_text)
    reasons: collections.Counter[str] = collections.Counter()
    kept = written = existing = 0
    chars = words = 0
    for index, passage in enumerate(passages, start=1):
        doc_id = f"{page_id}:p{index:04d}"
        row, stats = RS.policy_row(
            passage,
            doc_id=doc_id,
            source_group={
                "strategywiki": "retro_strategywiki",
                "gamefaqs": "retro_gamefaqs",
                "textfiles": "retro_textfiles",
                "datacrystal": "retro_datacrystal",
            }[site],
            origin_url=origin_url,
            fetched_at=fetched_at,
            revision=revision,
            revision_timestamp=revision_timestamp,
            license_name=license_name,
            rights_note=rights_note,
            title=title,
            source_name=source_name,
            source_path=source_path,
        )
        if row is None:
            for reason in stats["reasons"] or [stats["state"]]:
                reasons[str(reason)] += 1
            continue
        row["meta"].update({
            "source_archive_item": source_archive_item,
            "source_member_path": source_member_path,
            "passage_index": index,
            "passage_count": len(passages),
            "normalizer_version": "retro-scrape-full-v1",
        })
        record_path = directory / "records" / (RS.safe_name(doc_id) + ".json")
        status = _create_record(record_path, row)
        if status == "conflict_preserved":
            reasons["existing_record_conflict_preserved"] += 1
            continue
        kept += 1
        chars += len(row["text"])
        words += int(stats["words"])
        written += int(status == "written")
        existing += int(status == "existing_same")

    if forced_reason:
        reasons[forced_reason] += 1
    elif not passages and not reasons:
        reasons["below_500_char_minimum"] += 1
    states = sorted(reasons)
    state = "kept" if kept else (states[0] if len(states) == 1 else "excluded_or_policy_filtered")
    summary = {
        "source_key": source_key,
        "page_id": page_id,
        "title": title,
        "source_path": source_path,
        "source_archive_item": source_archive_item,
        "source_member_path": source_member_path,
        "state": state,
        "reasons": dict(reasons),
        "chars_source": len(normalized_text),
        "passages_attempted": len(passages),
        "passages_kept": kept,
        "records_written": written,
        "records_existing_same": existing,
        "chars_kept": chars,
        "words_kept": words,
        "cleanup": cleanup or {},
    }
    _write_processed(processed_path, summary)
    return summary


def _write_normalized_streaming(directory: Path) -> dict[str, Any]:
    records = sorted((directory / "records").glob("*.json"))
    tmp = directory / "normalized.jsonl.tmp"
    chars = 0
    count = 0
    with tmp.open("w", encoding="utf-8") as f:
        for path in records:
            row = json.loads(path.read_text(encoding="utf-8"))
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            chars += len(row.get("text", ""))
            count += 1
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(directory / "normalized.jsonl")
    processed = _load_processed(directory / "full_processed.jsonl")
    reasons: collections.Counter[str] = collections.Counter()
    source_chars = passages = kept = 0
    for row in processed.values():
        source_chars += int(row.get("chars_source", 0))
        passages += int(row.get("passages_attempted", 0))
        kept += int(row.get("passages_kept", 0))
        reasons.update(row.get("reasons", {}))
    return {
        "full_source_documents_processed": len(processed),
        "full_source_chars_normalized": source_chars,
        "full_passages_attempted": passages,
        "full_passages_kept": kept,
        "full_exclusion_reasons": dict(sorted(reasons.items())),
        "cumulative_g1_records": count,
        "cumulative_kept_chars": chars,
        "cumulative_token_estimate_chars_div_4_2": round(chars / 4.2),
        "token_estimate_method": "characters divided by 4.2; frozen tokenizer unavailable on Mac",
        "normalized_jsonl": str(directory / "normalized.jsonl"),
    }


def _archive_metadata(root: Path) -> list[dict[str, Any]]:
    manifest_cache: dict[str, dict[str, dict[str, Any]]] = {}
    output: list[dict[str, Any]] = []
    for row in RS.load_archive_files():
        group = str(row["source_group"])
        if group not in manifest_cache:
            manifest: dict[str, dict[str, Any]] = {}
            path = root / group / "mirror_manifest.jsonl"
            if path.exists():
                with path.open(encoding="utf-8") as f:
                    for line in f:
                        try:
                            item = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if item.get("file_name"):
                            manifest[str(item["file_name"])] = item
            manifest_cache[group] = manifest
        info = {**row, **manifest_cache[group].get(row["file_name"], {})}
        archive = root / group / "mirror" / str(row["file_name"])
        if not archive.is_file():
            raise FileNotFoundError(f"required IA mirror is missing: {archive}")
        size, sha1 = RS.file_sha1(archive)
        if size != int(row["size"]) or sha1 != str(row["sha1"]):
            raise ValueError(f"mirror integrity mismatch: {archive} size={size} sha1={sha1}")
        info.update({"path": str(archive), "bytes": size, "sha1_verified": sha1})
        info.setdefault("fetched_at", RS.file_mtime_utc(archive))
        output.append(info)
    return output


def _seven_zip_inventory(archive: Path) -> list[dict[str, Any]]:
    tool = shutil.which("7zz") or shutil.which("7z")
    if not tool:
        raise RuntimeError("7zz/7z is required for complete mirror extraction")
    proc = subprocess.Popen(
        [tool, "l", "-slt", str(archive)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
    )
    assert proc.stdout
    entries: list[dict[str, Any]] = []
    current: dict[str, str] = {}

    def flush() -> None:
        if current.get("Path") and current.get("Attributes") and not current["Attributes"].startswith("D"):
            try:
                size = int(current.get("Size", "0"))
            except ValueError:
                size = 0
            entries.append({"path": current["Path"], "size": size})

    for line in proc.stdout:
        line = line.rstrip("\r\n")
        if not line:
            flush()
            current = {}
        elif " = " in line:
            key, value = line.split(" = ", 1)
            current[key] = value
    flush()
    rc = proc.wait()
    if rc:
        error = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"7zz inventory failed ({rc}): {error[:500]}")
    return entries


def _safe_member_path(root: Path, member: str) -> Path:
    # The IA 7z manifests use forward slashes for directories; backslashes can
    # be literal characters in GameFAQs guide filenames and must be preserved.
    parts = PurePosixPath(member).parts
    if not parts or any(part in {"..", ""} for part in parts) or PurePosixPath(member).is_absolute():
        raise ValueError(f"unsafe archive member path: {member!r}")
    result = root.joinpath(*parts)
    if root.resolve() not in result.resolve().parents:
        raise ValueError(f"archive member escapes output directory: {member!r}")
    return result


def extract_mirror_archives(root: Path, sites: set[str]) -> dict[str, list[dict[str, Any]]]:
    archives = _archive_metadata(root)
    extracted: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    tool = shutil.which("7zz") or shutil.which("7z")
    if not tool:
        raise RuntimeError("7zz/7z is required for complete mirror extraction")
    for info in archives:
        site = SITE_BY_ARCHIVE_GROUP[str(info["source_group"])]
        if site not in sites:
            continue
        archive = Path(info["path"])
        destination = root / site / "extracted" / RS.safe_name(Path(str(info["file_name"])).stem)
        inventory = _seven_zip_inventory(archive)
        receipt = destination / ".extract_complete.json"
        if receipt.exists():
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            if saved.get("archive_sha1") != info["sha1_verified"]:
                raise FileExistsError(f"create-only extraction receipt belongs to another archive: {receipt}")
        else:
            destination.mkdir(parents=True, exist_ok=True)
            print(
                f"EXTRACT_START site={site} archive={info['file_name']} members={len(inventory)} "
                f"unpacked_bytes={sum(int(e['size']) for e in inventory)} threads=3",
                flush=True,
            )
            proc = subprocess.run(
                [tool, "x", "-mmt=3", "-aos", "-y", f"-o{destination}", str(archive)],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            if proc.returncode:
                raise RuntimeError(f"7zz extraction failed for {archive}: {proc.stderr[:500]!r}")
            missing: list[str] = []
            for entry in inventory:
                target = _safe_member_path(destination, str(entry["path"]))
                if not target.is_file() or target.stat().st_size != int(entry["size"]):
                    missing.append(str(entry["path"]))
                    if len(missing) >= 5:
                        break
            if missing:
                raise RuntimeError(f"extraction verification failed for {archive}; first members: {missing}")
            atomic_json(receipt, {
                "task_id": TASK_ID,
                "archive_item": info["identifier"],
                "archive_file": info["file_name"],
                "archive_sha1": info["sha1_verified"],
                "member_count": len(inventory),
                "unpacked_bytes": sum(int(e["size"]) for e in inventory),
                "finished_at": utc_now(),
                "tool": tool,
                "threads": 3,
                "overwrite_policy": "7zz -aos; existing members preserved",
            })
        info = {**info, "extracted_dir": str(destination), "member_count": len(inventory),
                "unpacked_bytes": sum(int(e["size"]) for e in inventory)}
        extracted[site].append(info)
        print(f"EXTRACT_DONE site={site} archive={info['file_name']} members={len(inventory)}", flush=True)
    return dict(extracted)


def _member_candidate(site: str, entry: Path, relative: str) -> tuple[bool, str | None]:
    suffix = entry.suffix.casefold()
    path_lower = relative.casefold()
    if site == "gamefaqs":
        if not suffix in {".txt", ".faq"}:
            return False, "non_guide_member_extension"
        if re.search(r"(?:forum|message|profile|user|board)", path_lower):
            return False, "forum_or_user_content"
        if GAMEFAQ_LANGUAGE_RE.search(path_lower):
            return False, "non_english_guide_path"
        if not GAMEFAQ_GUIDE_RE.search(entry.name):
            return False, "not_a_guide_file"
        return True, None
    if site == "textfiles":
        if suffix in CODE_EXTENSIONS or suffix in BINARY_EXTENSIONS:
            return False, "source_code_or_binary_extension"
        if suffix and suffix not in {".txt", ".asc", ".text", ".nfo", ".readme"}:
            return False, "non_text_extension"
        return True, None
    return False, "unsupported_archive_site"


def normalize_mirror_site(site: str, root: Path, archives: list[dict[str, Any]]) -> dict[str, Any]:
    directory = root / site
    processed_path = directory / "full_processed.jsonl"
    done = _load_processed(processed_path)
    exclusions: collections.Counter[str] = collections.Counter()
    candidates = scanned = new_docs = total_kept = 0
    summary_path = directory / "full_counts.json"

    if site in {"gamefaqs", "textfiles"}:
        for archive_info in archives:
            archive_root = Path(archive_info["extracted_dir"])
            files = sorted(path for path in archive_root.rglob("*") if path.is_file() and path.name != ".extract_complete.json")
            for path in files:
                scanned += 1
                relative = path.relative_to(archive_root).as_posix()
                candidate, reason = _member_candidate(site, path, relative)
                if not candidate:
                    exclusions[reason or "not_eligible"] += 1
                    continue
                candidates += 1
                source_key = f"{archive_info['identifier']}:{archive_info['file_name']}:{relative}"
                if source_key in done:
                    continue
                raw_bytes = path.read_bytes()
                raw_text = RS.decode_text(raw_bytes)
                if site == "gamefaqs":
                    cleaned, reason, cleanup = clean_gamefaqs_full(raw_text)
                else:
                    cleaned, reason, cleanup = _textfile_code_or_blob(raw_text, relative)
                if reason:
                    page = _write_source_doc(
                        root=root, site=site, source_key=source_key, page_id=site + ":" + hashlib.sha256(source_key.encode()).hexdigest()[:24],
                        title=path.stem, source_text=raw_text, normalized_text="", origin_url=str(archive_info.get("origin_url") or ""),
                        fetched_at=str(archive_info["fetched_at"]), revision=None, revision_timestamp=None,
                        license_name=("author-specific; no blanket training license identified" if site == "gamefaqs" else "unknown; rights vary by individual file"),
                        rights_note=str(archive_info.get("rights_note") or ""),
                        source_name=site + "_archive_mirror", source_path=relative,
                        source_archive_item=str(archive_info["identifier"]), source_member_path=relative,
                        cleanup=cleanup, forced_reason=reason,
                    )
                    exclusions[reason] += 1
                else:
                    page = _write_source_doc(
                        root=root, site=site, source_key=source_key, page_id=site + ":" + hashlib.sha256(source_key.encode()).hexdigest()[:24],
                        title=path.stem, source_text=raw_text, normalized_text=cleaned,
                        origin_url=("https://archive.org/details/" + quote(str(archive_info["identifier"]), safe="")) if site == "gamefaqs" else str(archive_info.get("origin_url") or ""),
                        fetched_at=str(archive_info["fetched_at"]), revision=None,
                        revision_timestamp=RS.guess_updated(raw_text) if site == "gamefaqs" else None,
                        license_name=("author-specific; no blanket training license identified" if site == "gamefaqs" else "unknown; rights vary by individual file"),
                        rights_note=str(archive_info.get("rights_note") or ""), source_name=site + "_archive_mirror",
                        source_path=relative, source_archive_item=str(archive_info["identifier"]), source_member_path=relative,
                        cleanup=cleanup,
                    )
                    exclusions.update(page["reasons"])
                done[source_key] = page
                new_docs += 1
                total_kept += int(page.get("passages_kept", 0))
                if new_docs % 500 == 0:
                    print(f"NORMALIZE_PROGRESS site={site} documents={new_docs} candidates={candidates} kept_passages={total_kept}", flush=True)
    elif site == "datacrystal":
        for archive_info in archives:
            archive_root = Path(archive_info["extracted_dir"])
            xml_files = sorted(path for path in archive_root.rglob("*") if path.is_file() and path.suffix.casefold() == ".xml")
            for xml_path in xml_files:
                member = xml_path.relative_to(archive_root).as_posix()
                for _, elem in ET.iterparse(str(xml_path), events=("end",)):
                    if elem.tag.rsplit("}", 1)[-1] != "page":
                        continue
                    children = list(elem)
                    title = next((c.text or "" for c in children if c.tag.rsplit("}", 1)[-1] == "title"), "")
                    ns = next((c.text or "0" for c in children if c.tag.rsplit("}", 1)[-1] == "ns"), "0")
                    page_id_value = next((c.text or "" for c in children if c.tag.rsplit("}", 1)[-1] == "id"), "")
                    if ns != "0" or not title:
                        elem.clear()
                        continue
                    revisions = [c for c in children if c.tag.rsplit("}", 1)[-1] == "revision"]
                    for revision_node in revisions:
                        rev_id = next((c.text or "" for c in revision_node if c.tag.rsplit("}", 1)[-1] == "id"), "")
                        timestamp = next((c.text or "" for c in revision_node if c.tag.rsplit("}", 1)[-1] == "timestamp"), None)
                        raw = next((c.text or "" for c in revision_node.iter() if c.tag.rsplit("}", 1)[-1] == "text"), "")
                        if not rev_id or not raw:
                            exclusions["empty_or_missing_revision"] += 1
                            continue
                        source_key = f"datacrystal:{page_id_value}:{rev_id}"
                        if source_key in done:
                            continue
                        candidates += 1
                        scanned += 1
                        cleaned, reason, cleanup = clean_datacrystal_wikitext(raw)
                        origin = "https://datacrystal.tcrf.net/wiki/" + quote(title.replace(" ", "_"), safe="()!,'")
                        page = _write_source_doc(
                            root=root, site=site, source_key=source_key, page_id=f"datacrystal:{page_id_value}:{rev_id}",
                            title=title, source_text=raw, normalized_text=cleaned if not reason else "",
                            origin_url=origin, fetched_at=str(archive_info["fetched_at"]), revision=rev_id,
                            revision_timestamp=timestamp,
                            license_name="GNU Free Documentation License 1.2 unless otherwise noted (Internet Archive dump metadata)",
                            rights_note=str(archive_info.get("rights_note") or "IA dump metadata reports GFDL 1.2 unless otherwise noted; preserve per-page exceptions."),
                            source_name="datacrystal_ia_dump", source_path=member,
                            source_archive_item=str(archive_info["identifier"]), source_member_path=member,
                            cleanup=cleanup, forced_reason=reason,
                        )
                        if reason:
                            exclusions[reason] += 1
                        else:
                            exclusions.update(page["reasons"])
                        done[source_key] = page
                        new_docs += 1
                        total_kept += int(page.get("passages_kept", 0))
                        if new_docs % 500 == 0:
                            print(f"NORMALIZE_PROGRESS site=datacrystal revisions={new_docs} kept_passages={total_kept}", flush=True)
                    elem.clear()
    counts = _write_normalized_streaming(directory)
    result = {
        "task_id": TASK_ID,
        "source": site,
        "started_or_resumed_at": utc_now(),
        "archive_files": [{k: v for k, v in row.items() if k not in {"path"}} for row in archives],
        "archive_member_files_scanned": scanned,
        "eligible_source_documents": candidates,
        "new_source_documents_processed_this_invocation": new_docs,
        "excluded_member_counts_this_invocation": dict(sorted(exclusions.items())),
        **counts,
        "finished_at": utc_now(),
    }
    atomic_json(summary_path, result)
    return result


def run_mirrors(root: Path, selected: set[str]) -> dict[str, Any]:
    if not selected or not selected <= {"gamefaqs", "textfiles", "datacrystal"}:
        raise ValueError("mirror selection must contain one or more of gamefaqs, textfiles, datacrystal")
    extracted = extract_mirror_archives(root, selected)
    results = {}
    for site in ("gamefaqs", "textfiles", "datacrystal"):
        if site in selected:
            results[site] = normalize_mirror_site(site, root, extracted[site])
    summary = {"task_id": TASK_ID, "schema": "t64-retro-full-mirrors-v1", "sites": results, "finished_at": utc_now()}
    atomic_json(root / "full_mirror_summary.json", summary)
    return summary


def _log_progress(path: Path, message: str) -> None:
    line = f"{utc_now()} {message}"
    append_jsonl(path.with_suffix(".jsonl"), {"time": utc_now(), "message": message})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
    print(line, flush=True)


def _wait_until_hourly_slot(root: Path, host: str, cap: int, rng: random.Random, log_path: Path) -> None:
    # RateLimiter persists both the cross-process lock and timestamp rows in
    # this file; read the same ledger or a capped run would retry forever.
    ledger = root / ".request_ledger.lock"
    now = time.time()
    events = []
    if ledger.exists():
        with ledger.open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(row.get("host", "")).lower() == host.lower():
                    stamp = float(row.get("ts", 0))
                    if now - stamp < 3600:
                        events.append(stamp)
    if len(events) < cap:
        return
    wait = max(0.0, min(events) + 3600 - now) + rng.uniform(4.0, 12.0)
    _log_progress(log_path, f"HOURLY_CAP_WAIT host={host} recent_requests={len(events)} wait_seconds={round(wait)}")
    time.sleep(wait)


def _request_with_cap(fetcher: RS.Fetcher, root: Path, url: str, rng: random.Random, log_path: Path) -> tuple[int, dict[str, str], bytes, str]:
    while True:
        try:
            return fetcher.request(url, max_bytes=MAX_API_RESPONSE_BYTES)
        except RS.StopSource as exc:
            if "hourly request cap reached" not in str(exc):
                raise
            _wait_until_hourly_slot(root, "strategywiki.org", STRATEGYWIKI_HOURLY_CAP, rng, log_path)


def _strategywiki_fetch_titles(root: Path, fetcher: RS.Fetcher, state: dict[str, Any], state_path: Path,
                               title_path: Path, rng: random.Random, progress_path: Path,
                               deadline: float | None) -> dict[str, Any]:
    config = RS.SOURCE_META["strategywiki"]
    seen: set[str] = set()
    if title_path.exists():
        with title_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    seen.add(str(json.loads(line)["title"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    continuation = state.get("enumeration_continue") or {}
    batch_index = int(state.get("enumeration_batches", 0))
    state["stage"] = "enumerating"
    while True:
        if deadline is not None and time.monotonic() >= deadline:
            state.update({"stage": "paused_chunk_boundary", "title_count": len(seen), "enumeration_batches": batch_index, "enumeration_continue": continuation})
            atomic_json(state_path, state)
            return state
        raw_path = root / "strategywiki" / "raw" / "full_enumeration" / f"batch-{batch_index:05d}.json"
        meta_path = raw_path.with_suffix(".meta.json")
        if raw_path.exists():
            body = raw_path.read_bytes()
            fetched_at = json.loads(meta_path.read_text(encoding="utf-8"))["fetched_at"] if meta_path.exists() else RS.file_mtime_utc(raw_path)
        else:
            params = {
                "action": "query", "format": "json", "formatversion": "2", "list": "allpages",
                "apnamespace": "0", "apfilterredir": "nonredirects", "aplimit": str(STRATEGYWIKI_ENUM_LIMIT),
            }
            params.update(continuation)
            url = config["api"] + "?" + urlencode(params)
            _wait_until_hourly_slot(root, "strategywiki.org", STRATEGYWIKI_HOURLY_CAP, rng, progress_path)
            status, headers, body, error = _request_with_cap(fetcher, root, url, rng, progress_path)
            if status in {403, 429}:
                state.update({"stage": "blocked", "http_status": status, "error": error, "blocked_at": utc_now(), "enumeration_batches": batch_index})
                atomic_json(state_path, state)
                return state
            if status != 200:
                state.update({"stage": "stopped_http_or_transport", "http_status": status, "error": error, "stopped_at": utc_now()})
                atomic_json(state_path, state)
                return state
            fetched_at = utc_now()
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            RS.write_once(raw_path, body)
            atomic_json(meta_path, {"url": url, "http_status": status, "fetched_at": fetched_at})
        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            state.update({"stage": "invalid_json", "error": str(exc), "enumeration_batches": batch_index})
            atomic_json(state_path, state)
            return state
        api_error = data.get("error")
        if api_error:
            if api_error.get("code") in {"maxlag", "readonly", "ratelimited"}:
                state.update({"stage": "stopped_api_backoff", "api_error": api_error, "enumeration_batches": batch_index})
                atomic_json(state_path, state)
                return state
            state.update({"stage": "api_error", "api_error": api_error, "enumeration_batches": batch_index})
            atomic_json(state_path, state)
            return state
        titles = data.get("query", {}).get("allpages", [])
        with title_path.open("a", encoding="utf-8") as f:
            for page in titles:
                title = str(page.get("title") or "")
                if title and title not in seen:
                    seen.add(title)
                    f.write(json.dumps({"title": title, "namespace": 0}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        continuation = data.get("continue") or {}
        batch_index += 1
        state.update({
            "enumeration_batches": batch_index,
            "title_count": len(seen),
            "enumeration_continue": continuation,
            "last_enumeration_at": fetched_at,
        })
        if not continuation:
            state.update({"stage": "exporting", "enumeration_continue": {}, "enumeration_finished_at": utc_now()})
            atomic_json(state_path, state)
            _log_progress(progress_path, f"TITLES_COMPLETE main_namespace_nonredirect_titles={len(seen)} enumeration_requests={batch_index}")
            return state
        if batch_index % 10 == 0:
            _log_progress(progress_path, f"ENUMERATION_PROGRESS requests={batch_index} titles={len(seen)}")
        atomic_json(state_path, state)


def _strategywiki_record_batch(root: Path, data: dict[str, Any], fetched_at: str, already: set[str]) -> dict[str, Any]:
    pages = data.get("query", {}).get("pages", [])
    summaries = []
    kept = chars = 0
    site = "strategywiki"
    config = RS.SOURCE_META[site]
    for page in pages:
        if page.get("missing") or page.get("ns", 0) != 0 or page.get("redirect"):
            continue
        revisions = page.get("revisions") or []
        if not revisions:
            continue
        rev = revisions[0]
        revision = rev.get("revid")
        timestamp = rev.get("timestamp")
        raw_text = rev.get("slots", {}).get("main", {}).get("content") or rev.get("*") or ""
        if not raw_text or re.match(r"(?is)^\s*#redirect\b", str(raw_text)):
            continue
        title = str(page.get("title") or "untitled")
        license_name = config["license"]
        if timestamp and str(timestamp) < "2024-10-01T00:00:00Z":
            license_name = "CC BY-SA 3.0 (revision before 2024-10-01T00:00:00Z)"
        text = RS.wikitext_to_text(str(raw_text))
        page_url = config["base"] + "/wiki/" + quote(title.replace(" ", "_"), safe="()!,'")
        source_key = f"strategywiki:{page.get('pageid')}:{revision}"
        if source_key in already:
            continue
        result = _write_source_doc(
            root=root, site=site, source_key=source_key, page_id=f"strategywiki:{page.get('pageid')}:{revision}",
            title=title, source_text=str(raw_text), normalized_text=text, origin_url=page_url,
            fetched_at=fetched_at, revision=revision, revision_timestamp=timestamp,
            license_name=license_name, rights_note=config["rights_note"], source_name=site,
            source_path=title, source_archive_item=None, source_member_path=title, save_raw=True,
        )
        summaries.append(result)
        already.add(source_key)
        kept += int(result.get("passages_kept", 0))
        chars += int(result.get("chars_kept", 0))
    return {"pages_received": len(pages), "pages_processed": len(summaries), "passages_kept": kept, "chars_kept": chars}


def run_strategywiki(root: Path, chunk_hours: float = STRATEGYWIKI_CHUNK_HOURS) -> dict[str, Any]:
    directory = root / "strategywiki"
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "full_state.json"
    title_path = directory / "full_titles.jsonl"
    progress_path = directory / "progress.log"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("task_id") != TASK_ID:
            raise FileExistsError(f"StrategyWiki state belongs to a different task: {state_path}")
    else:
        state = {
            "task_id": TASK_ID,
            "schema": "t64-strategywiki-full-state-v1",
            "stage": "enumerating",
            "created_at": utc_now(),
            "batch_size": STRATEGYWIKI_BATCH_SIZE,
            "namespace": 0,
            "redirects": "excluded by apfilterredir=nonredirects",
            "request_policy": {
                "max_connections": 1,
                "random_delay_seconds": [RS.DELAY_MIN_DEFAULT, RS.DELAY_MAX_DEFAULT],
                "long_pause_every_requests": RS.LONG_PAUSE_AFTER,
                "long_pause_seconds": [RS.LONG_PAUSE_MIN, RS.LONG_PAUSE_MAX],
                "per_host_hourly_cap": STRATEGYWIKI_HOURLY_CAP,
                "retry_after_honored": True,
                "proxy_or_fingerprint_rotation": False,
                "user_agent": RS.USER_AGENT,
            },
        }
        atomic_json(state_path, state)
    if state.get("stage") in {"complete", "blocked", "stopped_http_or_transport", "invalid_json", "api_error", "stopped_api_backoff"}:
        return state

    if state.get("stage") == "paused_chunk_boundary":
        state["stage"] = str(state.get("resume_stage") or "exporting")

    chunk_started = time.monotonic()
    deadline = chunk_started + chunk_hours * 3600 if chunk_hours > 0 else None
    chunk_num = int(state.get("chunks_completed", 0)) + 1
    state.update({"stage": "enumerating" if state.get("stage") == "enumerating" else "exporting", "current_chunk": chunk_num, "chunk_started_at": utc_now(), "chunk_hours": chunk_hours})
    atomic_json(state_path, state)
    rng = random.Random()
    limiter = RS.RateLimiter(root, cap=STRATEGYWIKI_HOURLY_CAP, delay_min=4.0, delay_max=12.0, rng=rng)
    fetcher = RS.Fetcher(root, limiter)
    _log_progress(progress_path, f"CHUNK_START chunk={chunk_num} max_hours={chunk_hours} stage={state['stage']}")

    if state.get("stage") == "enumerating":
        state = _strategywiki_fetch_titles(root, fetcher, state, state_path, title_path, rng, progress_path, deadline)
        if state.get("stage") == "paused_chunk_boundary":
            state["chunks_completed"] = chunk_num
            state["resume_stage"] = "enumerating"
            state["estimated_total_pages"] = 51652
            state["estimated_request_count"] = int(state.get("title_count", 51652) + STRATEGYWIKI_BATCH_SIZE - 1) // STRATEGYWIKI_BATCH_SIZE + int(state.get("enumeration_batches", 0))
            state["estimated_hours_at_30_requests_per_hour"] = round(state["estimated_request_count"] / STRATEGYWIKI_HOURLY_CAP, 2)
            atomic_json(state_path, state)
            return state
        if state.get("stage") != "exporting":
            return state

    titles: list[str] = []
    if title_path.exists():
        with title_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    titles.append(str(json.loads(line)["title"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    total_batches = (len(titles) + STRATEGYWIKI_BATCH_SIZE - 1) // STRATEGYWIKI_BATCH_SIZE
    next_batch = int(state.get("next_export_batch", 0))
    already = set(_load_processed(directory / "full_processed.jsonl"))
    config = RS.SOURCE_META["strategywiki"]
    while next_batch < total_batches:
        if deadline is not None and time.monotonic() >= deadline:
            state.update({"stage": "paused_chunk_boundary", "resume_stage": "exporting", "next_export_batch": next_batch, "total_export_batches": total_batches, "title_count": len(titles), "chunks_completed": chunk_num})
            state["estimated_request_count"] = total_batches + int(state.get("enumeration_batches", 0))
            state["estimated_hours_at_30_requests_per_hour"] = round(state["estimated_request_count"] / STRATEGYWIKI_HOURLY_CAP, 2)
            atomic_json(state_path, state)
            _log_progress(progress_path, f"CHUNK_PAUSED chunk={chunk_num} completed_batches={next_batch}/{total_batches}")
            return state
        batch = titles[next_batch * STRATEGYWIKI_BATCH_SIZE:(next_batch + 1) * STRATEGYWIKI_BATCH_SIZE]
        raw_path = directory / "raw" / "full_export" / f"batch-{next_batch:05d}.json"
        meta_path = raw_path.with_suffix(".meta.json")
        if raw_path.exists():
            body = raw_path.read_bytes()
            fetched_at = json.loads(meta_path.read_text(encoding="utf-8"))["fetched_at"] if meta_path.exists() else RS.file_mtime_utc(raw_path)
        else:
            params = {
                "action": "query", "format": "json", "formatversion": "2", "titles": "|".join(batch),
                "prop": "revisions", "rvslots": "main", "rvprop": "ids|timestamp|content", "maxlag": "5",
            }
            url = config["api"] + "?" + urlencode(params)
            _wait_until_hourly_slot(root, "strategywiki.org", STRATEGYWIKI_HOURLY_CAP, rng, progress_path)
            status, headers, body, error = _request_with_cap(fetcher, root, url, rng, progress_path)
            if status in {403, 429}:
                state.update({"stage": "blocked", "http_status": status, "error": error, "blocked_at": utc_now(), "next_export_batch": next_batch})
                atomic_json(state_path, state)
                return state
            if status != 200:
                state.update({"stage": "stopped_http_or_transport", "http_status": status, "error": error, "stopped_at": utc_now(), "next_export_batch": next_batch})
                atomic_json(state_path, state)
                return state
            fetched_at = utc_now()
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            RS.write_once(raw_path, body)
            atomic_json(meta_path, {"url": url, "http_status": status, "fetched_at": fetched_at, "requested_titles": len(batch)})
        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            state.update({"stage": "invalid_json", "error": str(exc), "next_export_batch": next_batch})
            atomic_json(state_path, state)
            return state
        api_error = data.get("error")
        if api_error:
            if api_error.get("code") in {"maxlag", "readonly", "ratelimited"}:
                state.update({"stage": "stopped_api_backoff", "api_error": api_error, "next_export_batch": next_batch})
                atomic_json(state_path, state)
                return state
            state.update({"stage": "api_error", "api_error": api_error, "next_export_batch": next_batch})
            atomic_json(state_path, state)
            return state
        batch_summary = _strategywiki_record_batch(root, data, fetched_at, already)
        next_batch += 1
        state.update({
            "stage": "exporting", "next_export_batch": next_batch, "total_export_batches": total_batches,
            "title_count": len(titles), "last_export_at": fetched_at,
            "processed_pages": int(state.get("processed_pages", 0)) + int(batch_summary["pages_processed"]),
            "kept_passages": int(state.get("kept_passages", 0)) + int(batch_summary["passages_kept"]),
            "kept_chars": int(state.get("kept_chars", 0)) + int(batch_summary["chars_kept"]),
        })
        atomic_json(state_path, state)
        if next_batch % 10 == 0 or next_batch == total_batches:
            _log_progress(progress_path, f"EXPORT_PROGRESS batches={next_batch}/{total_batches} pages_processed={state['processed_pages']} kept_passages={state['kept_passages']} kept_chars={state['kept_chars']}")

    state.update({"stage": "complete", "finished_at": utc_now(), "next_export_batch": total_batches, "total_export_batches": total_batches, "chunks_completed": chunk_num})
    state["estimated_request_count"] = total_batches + int(state.get("enumeration_batches", 0))
    state["estimated_hours_at_30_requests_per_hour"] = round(state["estimated_request_count"] / STRATEGYWIKI_HOURLY_CAP, 2)
    state["full_normalized_counts"] = _write_normalized_streaming(directory)
    atomic_json(state_path, state)
    _log_progress(progress_path, f"STRATEGYWIKI_COMPLETE titles={len(titles)} pages={state.get('processed_pages',0)} kept_passages={state.get('kept_passages',0)} chars={state.get('kept_chars',0)}")
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    mirrors = sub.add_parser("mirrors", help="fully extract and normalize existing IA mirrors")
    mirrors.add_argument("--sites", nargs="+", choices=("gamefaqs", "textfiles", "datacrystal"), default=("gamefaqs", "textfiles", "datacrystal"))
    strategy = sub.add_parser("strategywiki", help="resume the full namespace-zero StrategyWiki API export")
    strategy.add_argument("--chunk-hours", type=float, default=STRATEGYWIKI_CHUNK_HOURS)
    strategy.add_argument("--continuous", action="store_true", help="start a new persisted chunk whenever a 12-hour chunk ends")
    args = parser.parse_args()
    if args.command == "mirrors":
        result = run_mirrors(args.out_root, set(args.sites))
        print(json.dumps({"task_id": TASK_ID, "sites": {name: {"documents": data["full_source_documents_processed"], "passages": data["full_passages_kept"], "chars": data["cumulative_kept_chars"]} for name, data in result["sites"].items()}}, sort_keys=True), flush=True)
        return
    if args.command == "strategywiki":
        while True:
            result = run_strategywiki(args.out_root, args.chunk_hours)
            if result.get("stage") != "paused_chunk_boundary" or not args.continuous:
                print(json.dumps({"task_id": TASK_ID, "stage": result.get("stage"), "title_count": result.get("title_count"), "next_export_batch": result.get("next_export_batch"), "estimated_hours": result.get("estimated_hours_at_30_requests_per_hour")}, sort_keys=True), flush=True)
                break
            _log_progress(args.out_root / "strategywiki" / "progress.log", f"CHUNK_RESUME next_chunk={int(result.get('chunks_completed',0))+1}")


if __name__ == "__main__":
    main()
