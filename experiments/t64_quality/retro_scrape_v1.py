#!/usr/bin/env python3
"""Polite, resumable acquisition of retro reference pages and IA mirrors.

This is intentionally single-threaded and uses only the standard library plus
the repository's existing policy screen. Raw material and run state are written
only below OUT_ROOT; no source text is written into the repository.
"""
from __future__ import annotations

import argparse
import datetime as dt
import email.utils
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import random
import secrets
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import ProxyHandler, Request, build_opener
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import policy_screen_pretrain_v1 as PS  # noqa: E402
from retro_source_pipeline_v1 import clean_ocr  # noqa: E402

DEFAULT_OUT = Path(
    "/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/scrape"
)
TASK_TMP = Path("/Volumes/NVM/AI Agent Runtime/tmp/t64-data")
FETCH_LIST = HERE / "retro_fetch_list_v1.json"
TASK_ID = "20261020-105415-33b2"
USER_AGENT = "Tensor64 retro research fetcher/1.0 (+https://github.com/appleguy/Tensor64)"
OWNER_ROBOTS_DECISION = (
    "Owner selector decision 2026-10-20: scrape anyway for this private research project; "
    "robots restrictions are waived only for this task. No active HTTP blocks are bypassed."
)
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_ARCHIVE_MEMBER_BYTES = 2 * 1024 * 1024
REQUEST_TIMEOUT = 45
PER_SITE_CAP_DEFAULT = 30
DELAY_MIN_DEFAULT = 4.0
DELAY_MAX_DEFAULT = 12.0
LONG_PAUSE_AFTER = 4
LONG_PAUSE_MIN = 30.0
LONG_PAUSE_MAX = 90.0

REFUSAL = re.compile(
    r"\b(?:i(?:'m| am) sorry, but i (?:can(?:no|')t|am unable)|"
    r"i cannot (?:assist|help|fulfill|comply)|i can(?:'|no)t (?:assist|help) with)\b",
    re.I,
)
PERSONA = re.compile(
    r"\b(?:as an ai(?: language model)?|as a language model|i(?:'m| am) an ai\b|"
    r"my name is (?:claude|chatgpt|assistant)|openai|chatgpt|language model developed|"
    r"you are a helpful assistant|\[?(?:user|assistant)\]?:\s)",
    re.I,
)
EXPLOIT = re.compile(
    r"\b(?:shellcode|buffer overflow exploit|password cracking|steal credentials|"
    r"credential theft|malware payload|backdoor installation|phreaking instructions)\b",
    re.I,
)
EMAIL = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d .()/-]{8,}\d)(?!\w)")
ASCII_ART = re.compile(r"[|/\\_+*=#~^<>]{5,}")
WORD = re.compile(r"\w+", re.UNICODE)

STRATEGYWIKI_TITLES = [
    "Super Mario 64",
    "The Legend of Zelda: Ocarina of Time",
    "Mario Kart 64",
    "GoldenEye 007",
    "Paper Mario",
]
TCRF_TITLES = [
    "Super Mario 64",
    "The Legend of Zelda: Ocarina of Time",
    "Mario Kart 64",
    "GoldenEye 007",
    "Paper Mario",
]

SOURCE_META: dict[str, dict[str, Any]] = {
    "strategywiki": {
        "host": "strategywiki.org",
        "base": "https://strategywiki.org",
        "api": "https://strategywiki.org/w/api.php",
        "robots": "https://strategywiki.org/robots.txt",
        "titles": STRATEGYWIKI_TITLES,
        "source_group": "retro_strategywiki",
        "license": "CC BY-SA 4.0 (revisions before 2024-10-01T00:00:00Z: CC BY-SA 3.0)",
        "rights_note": "StrategyWiki contributor text; retain revision-specific attribution and share-alike license. Images omitted.",
    },
    "tcrf": {
        "host": "tcrf.net",
        "base": "https://tcrf.net",
        "api": "https://tcrf.net/w/api.php",
        "robots": "https://tcrf.net/robots.txt",
        "titles": TCRF_TITLES,
        "source_group": "retro_tcrf",
        "license": "unknown; no blanket reuse grant verified",
        "rights_note": "The Cutting Room Floor contributor text; rights unverified. Private-research source provenance only; no release authorization implied.",
    },
}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def safe_name(value: str, max_chars: int = 150) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._-")
    return (value or "page")[:max_chars]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


class StopSource(RuntimeError):
    pass


class RateLimiter:
    """Cross-process, per-host cap and one-in-flight guard persisted under OUT_ROOT."""

    def __init__(
        self,
        root: Path,
        *,
        cap: int = PER_SITE_CAP_DEFAULT,
        delay_min: float = DELAY_MIN_DEFAULT,
        delay_max: float = DELAY_MAX_DEFAULT,
        rng: random.Random | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.root = root
        self.cap = cap
        self.delay_min = delay_min
        self.delay_max = delay_max
        self.rng = rng or random.Random()
        self.sleep = sleep
        self.ledger = root / "request_ledger.jsonl"
        self.lockfile = root / ".request_ledger.lock"

    def slot(self, url: str):
        return _RequestSlot(self, url)


class _RequestSlot:
    def __init__(self, limiter: RateLimiter, url: str) -> None:
        self.limiter = limiter
        self.host = (urlparse(url).hostname or "unknown").lower()
        self.fh = None

    def __enter__(self):
        l = self.limiter
        l.root.mkdir(parents=True, exist_ok=True)
        self.fh = l.lockfile.open("a+")
        fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX)
        self.fh.seek(0)
        events = []
        for line in self.fh:
            try:
                event = json.loads(line)
                if event.get("host") == self.host:
                    events.append(event)
            except json.JSONDecodeError:
                continue
        now = time.time()
        recent = [e for e in events if now - float(e.get("ts", 0)) < 3600]
        if len(recent) >= l.cap:
            fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
            self.fh.close()
            self.fh = None
            raise StopSource(f"per-site hourly request cap reached for {self.host}: {l.cap}")
        previous = max((float(e["ts"]) for e in events), default=None)
        if previous is not None:
            gap = l.rng.uniform(l.delay_min, l.delay_max)
            due = previous + gap
            if len(events) and len(events) % LONG_PAUSE_AFTER == 0:
                due += l.rng.uniform(LONG_PAUSE_MIN, LONG_PAUSE_MAX)
            wait = due - time.time()
            if wait > 0:
                l.sleep(wait)
        stamp = time.time()
        self.fh.seek(0, os.SEEK_END)
        self.fh.write(json.dumps({"host": self.host, "ts": stamp}) + "\n")
        self.fh.flush()
        os.fsync(self.fh.fileno())
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.fh is not None:
            fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
            self.fh.close()
            self.fh = None
        return False


class Fetcher:
    def __init__(self, root: Path, limiter: RateLimiter, *, timeout: int = REQUEST_TIMEOUT):
        self.root = root
        self.limiter = limiter
        self.timeout = timeout
        self.request_log = root / "requests.jsonl"
        self.opener = build_opener(ProxyHandler({}))

    @staticmethod
    def _retry_after(headers: Any) -> float | None:
        value = headers.get("Retry-After") if headers else None
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            try:
                when = email.utils.parsedate_to_datetime(value)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=dt.timezone.utc)
                return max(0.0, (when - dt.datetime.now(dt.timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                return None

    def request(self, url: str, *, max_bytes: int = MAX_BODY_BYTES, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes, str]:
        retry_delay = 0.0
        last_error = ""
        attempts = 4
        for attempt in range(1, attempts + 1):
            if retry_delay:
                time.sleep(retry_delay)
            request_headers = {"User-Agent": USER_AGENT, "Accept": "*/*", "Connection": "close"}
            if headers:
                request_headers.update(headers)
            try:
                with self.limiter.slot(url):
                    started = utc_now()
                    req = Request(url, headers=request_headers, method="GET")
                    with self.opener.open(req, timeout=self.timeout) as response:
                        status = int(response.status)
                        response_headers = {k: v for k, v in response.headers.items()}
                        chunks = bytearray()
                        while True:
                            block = response.read(min(1024 * 1024, max_bytes + 1 - len(chunks)))
                            if not block:
                                break
                            chunks.extend(block)
                            if len(chunks) > max_bytes:
                                raise ValueError(f"response exceeds {max_bytes} bytes")
                        body = bytes(chunks)
                append_jsonl(self.request_log, {"url": url, "started_at": started, "finished_at": utc_now(), "status": status, "bytes": len(body)})
                return status, response_headers, body, ""
            except StopSource:
                raise
            except HTTPError as e:
                status = int(e.code)
                response_headers = {k: v for k, v in e.headers.items()} if e.headers else {}
                body = e.read(min(4096, max_bytes))
                last_error = f"HTTP {status}: {body[:200].decode('utf-8', 'replace').replace(chr(10), ' ')}"
                append_jsonl(self.request_log, {"url": url, "started_at": started, "finished_at": utc_now(), "status": status, "bytes": len(body), "error": last_error})
                if status == 403:
                    if attempt >= 2:
                        return status, response_headers, body, last_error
                    retry_delay = self.limiter.rng.uniform(self.limiter.delay_min, self.limiter.delay_max)
                    continue
                if status == 429 or 500 <= status <= 599:
                    if attempt >= attempts:
                        return status, response_headers, body, last_error
                    requested = self._retry_after(response_headers)
                    backoff = min(300.0, 2.0 ** (attempt - 1) + self.limiter.rng.uniform(0, 2))
                    retry_delay = max(requested or 0.0, backoff)
                    continue
                return status, response_headers, body, last_error
            except (TimeoutError, URLError, OSError) as e:
                last_error = f"{type(e).__name__}: {e}"
                append_jsonl(self.request_log, {"url": url, "started_at": started, "finished_at": utc_now(), "status": None, "bytes": 0, "error": last_error})
                if attempt >= attempts:
                    return 0, {}, b"", last_error
                retry_delay = min(300.0, 2.0 ** (attempt - 1) + self.limiter.rng.uniform(0, 2))
        return 0, {}, b"", last_error

    def download(self, url: str, target: Path, *, expected_size: int, expected_sha1: str) -> dict[str, Any]:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            size, sha = file_sha1(target)
            if size == expected_size and sha == expected_sha1:
                return {"path": str(target), "bytes": size, "sha1": sha, "reused": True, "fetched_at": file_mtime_utc(target)}
            raise FileExistsError(f"refusing to replace existing archive with mismatched integrity: {target}")
        part = target.with_name(target.name + ".part")
        start = part.stat().st_size if part.exists() else 0
        req_headers = {"Range": f"bytes={start}-"} if start else {}
        digest = hashlib.sha1()
        if start:
            with part.open("rb") as prefix:
                for chunk in iter(lambda: prefix.read(1024 * 1024), b""):
                    digest.update(chunk)
        status = 0
        error = ""
        for attempt in range(1, 5):
            if attempt > 1:
                time.sleep(self.limiter.rng.uniform(self.limiter.delay_min, self.limiter.delay_max))
            try:
                with self.limiter.slot(url):
                    started = utc_now()
                    req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*", "Connection": "close", **req_headers}, method="GET")
                    with self.opener.open(req, timeout=self.timeout) as response:
                        status = int(response.status)
                        headers = {k: v for k, v in response.headers.items()}
                        append_mode = status == 206 and start > 0
                        if status == 206:
                            content_range = headers.get("Content-Range", "")
                            if start and not content_range.startswith(f"bytes {start}-"):
                                raise ValueError(f"unexpected Content-Range while resuming {url}: {content_range}")
                        else:
                            start = 0
                            digest = hashlib.sha1()
                        mode = "ab" if append_mode else "wb"
                        received = 0
                        with part.open(mode) as f:
                            while True:
                                block = response.read(1024 * 1024)
                                if not block:
                                    break
                                received += len(block)
                                if part.stat().st_size + len(block) > expected_size:
                                    raise ValueError(f"archive response exceeds pinned size {expected_size}: {url}")
                                f.write(block)
                                digest.update(block)
                            f.flush()
                            os.fsync(f.fileno())
                append_jsonl(self.request_log, {"url": url, "started_at": started, "finished_at": utc_now(), "status": status, "bytes": received})
                break
            except StopSource:
                raise
            except HTTPError as e:
                status = int(e.code)
                headers = {k: v for k, v in e.headers.items()} if e.headers else {}
                snippet = e.read(4096).decode("utf-8", "replace").replace("\n", " ")
                error = f"HTTP {status}: {snippet[:200]}"
                append_jsonl(self.request_log, {"url": url, "started_at": started, "finished_at": utc_now(), "status": status, "bytes": len(snippet), "error": error})
                if status == 403:
                    if attempt >= 2:
                        raise StopSource(f"archive fetch stopped after persistent block: {url} -> {error}")
                    continue
                if status == 429 or 500 <= status <= 599:
                    if attempt >= 4:
                        raise StopSource(f"archive fetch stopped after retries: {url} -> {error}")
                    delay = self._retry_after(headers)
                    time.sleep(max(delay or 0.0, min(300.0, 2.0 ** (attempt - 1) + self.limiter.rng.uniform(0, 2))))
                    continue
                raise StopSource(f"archive fetch stopped: {url} -> {error}")
            except (TimeoutError, URLError, OSError) as e:
                error = f"{type(e).__name__}: {e}"
                append_jsonl(self.request_log, {"url": url, "started_at": started, "finished_at": utc_now(), "status": 0, "bytes": 0, "error": error})
                if attempt >= 4:
                    raise StopSource(f"archive fetch stopped after retries: {url} -> {error}")
                time.sleep(min(300.0, 2.0 ** (attempt - 1) + self.limiter.rng.uniform(0, 2)))
                start = part.stat().st_size if part.exists() else 0
                req_headers = {"Range": f"bytes={start}-"} if start else {}
                digest = hashlib.sha1()
                if start:
                    with part.open("rb") as prefix:
                        for chunk in iter(lambda: prefix.read(1024 * 1024), b""):
                            digest.update(chunk)
                continue
        if status not in (200, 206):
            raise StopSource(f"archive fetch stopped: {url} -> HTTP {status} {error}")
        size = part.stat().st_size
        sha = digest.hexdigest()
        if size != expected_size or sha != expected_sha1:
            raise ValueError(f"archive integrity mismatch for {url}: size={size}/{expected_size} sha1={sha}/{expected_sha1}")
        if target.exists():
            raise FileExistsError(f"refusing to replace archive created concurrently: {target}")
        part.rename(target)
        return {"path": str(target), "bytes": size, "sha1": sha, "reused": False, "fetched_at": utc_now(), "status": status}


def file_sha1(path: Path) -> tuple[int, str]:
    digest = hashlib.sha1()
    size = 0
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def file_mtime_utc(path: Path) -> str:
    return dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def init_output(root: Path, requested_seed: int | None = None) -> int:
    if root.exists():
        marker = root / ".retro_scrape_v1_owner.json"
        if not marker.is_file():
            raise FileExistsError(f"output directory exists without this task's ownership marker: {root}")
        data = json.loads(marker.read_text(encoding="utf-8"))
        if data.get("task_id") != TASK_ID:
            raise FileExistsError(f"output directory is owned by a different task: {root}")
        sample_seed = int(data["sample_seed"])
        if requested_seed is not None and requested_seed != sample_seed:
            raise ValueError(f"sample seed is pinned by the existing run: {sample_seed}")
        return sample_seed
    root.mkdir(parents=True, exist_ok=False)
    sample_seed = requested_seed if requested_seed is not None else secrets.randbits(32)
    marker = root / ".retro_scrape_v1_owner.json"
    with marker.open("x", encoding="utf-8") as f:
        json.dump({"task_id": TASK_ID, "created_at": utc_now(), "sample_seed": sample_seed, "purpose": "private retro source scrape output"}, f)
        f.write("\n")
    return sample_seed


def source_dir(root: Path, name: str) -> Path:
    p = root / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_robots(fetcher: Fetcher, root: Path, source: str, url: str) -> dict[str, Any]:
    state_path = source_dir(root, source) / "robots_state.json"
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    request_path = root / "requests.jsonl"
    prior = []
    if request_path.exists():
        with request_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("url") == url:
                    prior.append(event)
    if prior:
        last = prior[-1]
        status = last.get("status") or 0
        robots_file = source_dir(root, source) / "robots.txt"
        text = robots_file.read_text(encoding="utf-8", errors="replace") if robots_file.exists() else ""
        disallow = bool(re.search(r"(?im)^\s*Disallow\s*:\s*/\s*(?:#.*)?$", text))
        state = {
            "url": url,
            "checked_at": last.get("finished_at") or last.get("started_at"),
            "http_status": status,
            "bytes": last.get("bytes", 0),
            "error": last.get("error"),
            "ua_disallow_detected": disallow if status == 200 else None,
            "owner_decision": OWNER_ROBOTS_DECISION,
            "effective_decision": "owner waiver recorded; continue only if the content endpoint does not actively block",
            "resumed_from_request_log": True,
        }
        write_once(state_path, (json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        return state
    status, headers, body, error = fetcher.request(url, max_bytes=128 * 1024)
    state = {
        "url": url,
        "checked_at": utc_now(),
        "http_status": status,
        "bytes": len(body),
        "error": error or None,
        "owner_decision": OWNER_ROBOTS_DECISION,
        "ua_disallow_detected": None,
    }
    if status == 200:
        text = body.decode("utf-8", "replace")
        user_agent_group = False
        ua_disallow = False
        wildcard_group = False
        wildcard_disallow = False
        for line in text.splitlines():
            line = line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, value = [x.strip() for x in line.split(":", 1)]
            if key.casefold() == "user-agent":
                user_agent_group = value.casefold() in {"tensor64", "tensor64-retroresearch", "tensor64 retro research fetcher"}
                wildcard_group = value == "*"
            elif key.casefold() == "disallow" and value:
                ua_disallow |= user_agent_group
                wildcard_disallow |= wildcard_group
        state["ua_disallow_detected"] = bool(ua_disallow or wildcard_disallow)
        path = source_dir(root, source) / "robots.txt"
        write_once(path, body)
    state["effective_decision"] = "owner waiver recorded; continue only if the content endpoint does not actively block"
    write_once(state_path, (json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return state


def write_once(path: Path, data: bytes) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == data:
            return False
        raise FileExistsError(f"refusing to overwrite different existing output: {path}")
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(temp, path)
    except FileExistsError:
        if path.read_bytes() != data:
            raise
        return False
    finally:
        temp.unlink(missing_ok=True)
    return True


def wikitext_to_text(raw: str) -> str:
    text = html.unescape(raw)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"(?is)<(nowiki|pre|code|syntaxhighlight|source)[^>]*>.*?</\1>", " ", text)
    text = re.sub(r"(?is)<ref\b[^>]*/\s*>|<ref\b[^>]*>.*?</ref>", " ", text)
    text = re.sub(r"(?is)<(gallery|table|script|style|div)[^>]*>.*?</\1>", " ", text)
    # Drop MediaWiki tables and their rows before markup conversion.
    text = re.sub(r"(?ms)^\{\|.*?^\|\}\s*$", " ", text)
    for _ in range(6):
        reduced = re.sub(r"\{\{[^{}]*\}\}", " ", text)
        if reduced == text:
            break
        text = reduced
    text = re.sub(r"\[\[(?:File|Image):[^\]]*\]\]", " ", text, flags=re.I)
    text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[(?:https?://\S+)(?:\s+([^\]]+))?\]", r"\1", text)
    text = re.sub(r"(?m)^={2,6}\s*(.*?)\s*={2,6}\s*$", r"\1", text)
    text = re.sub(r"(?m)^\s*[*#;:]+\s*", "", text)
    text = re.sub(r"'{2,5}", "", text)
    text = re.sub(r"(?is)</?(?:br|p|div|li|ul|ol|h[1-6])\b[^>]*>", "\n", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"\[\[[^\]]*\]\]", " ", text)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def clean_textfiles(text: str) -> tuple[str, str | None]:
    if EXPLOIT.search(text):
        return "", "exploit_or_malware_instruction_marker"
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            out.append("")
            continue
        letters = sum(ch.isalpha() for ch in stripped)
        ascii_art = bool(ASCII_ART.search(stripped)) or letters / max(1, len(stripped)) < 0.28
        if ascii_art:
            continue
        if EMAIL.search(stripped) or PHONE.search(stripped):
            stripped = PHONE.sub(" ", EMAIL.sub(" ", stripped)).strip()
            if not stripped:
                continue
        out.append(stripped)
    value = "\n".join(out)
    alpha = sum(ch.isalpha() for ch in value)
    ascii_alpha = sum(ch.isascii() and ch.isalpha() for ch in value)
    if alpha < 50 or ascii_alpha / max(1, alpha) < 0.9:
        return "", "not_english_prose"
    return value, None


def clean_gamefaq(text: str) -> tuple[str, str | None]:
    # Archived guide-only payloads: remove contact/author metadata from normalized text.
    if EXPLOIT.search(text):
        return "", "exploit_or_malware_instruction_marker"
    text = EMAIL.sub(" ", text)
    text = PHONE.sub(" ", text)
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"(?i)^(?:author|written by|contact|e-?mail|web ?site|http://|https://)\s*[:=]", stripped):
            continue
        if ASCII_ART.search(stripped):
            continue
        lines.append(stripped)
    cleaned = "\n".join(lines)
    words = [w.casefold() for w in WORD.findall(cleaned)]
    english = {"the", "and", "you", "your", "this", "that", "with", "from", "have", "will", "when", "where", "what", "how", "are", "was", "for", "not", "can", "use", "press", "move", "game", "player"}
    alpha = sum(ch.isalpha() for ch in cleaned)
    ascii_alpha = sum(ch.isascii() and ch.isalpha() for ch in cleaned)
    if alpha < 50 or ascii_alpha / max(1, alpha) < 0.9 or sum(w in english for w in words) < max(2, len(words) // 100):
        return "", "not_english_prose"
    return cleaned, None


def policy_row(
    text: str,
    *,
    doc_id: str,
    source_group: str,
    origin_url: str,
    fetched_at: str,
    revision: str | int | None,
    revision_timestamp: str | None,
    license_name: str | None,
    rights_note: str,
    title: str,
    source_name: str,
    source_path: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    cleaned, cleanup = clean_ocr(text)
    words = WORD.findall(cleaned)
    reasons = PS.reasons(PS.features(cleaned))
    state = "kept"
    if reasons:
        state = "policy_excluded"
    elif len(words) < 5:
        reasons = ["too_short_for_signature"]
        state = "too_short_for_signature"
    elif REFUSAL.search(cleaned):
        reasons = ["refusal_marker"]
        state = "refusal_marker"
    alpha = sum(ch.isalpha() for ch in cleaned)
    if state == "kept" and (alpha < 40 or alpha / max(1, len(cleaned)) < 0.3):
        state = "not_english_prose"
        reasons = ["not_english_prose"]
    stats = {
        "state": state,
        "reasons": reasons,
        "chars": len(cleaned),
        "words": len(words),
        "persona_marker_flag": bool(PERSONA.search(cleaned)),
        "cleanup": cleanup,
    }
    if state != "kept":
        return None, stats
    meta = {
        "origin_url": origin_url,
        "fetched_at": fetched_at,
        "source_revision": str(revision) if revision is not None else None,
        "revision_timestamp": revision_timestamp,
        "license": license_name,
        "rights_note": rights_note,
        "title": title,
        "source_id": source_name,
        "source_path": source_path,
        "normalizer_version": "retro-scrape-v1",
        "policy_version": PS.RULE_VERSION,
        "persona_marker": bool(PERSONA.search(cleaned)),
    }
    return {
        "text": cleaned,
        "id": doc_id,
        "source_group": source_group,
        "meta": meta,
        "origin": origin_url,
        "rights_note": rights_note,
    }, stats


def record_page(
    directory: Path,
    *,
    raw_name: str,
    raw_text: str,
    record_args: dict[str, Any],
    normalized_text: str | None = None,
) -> dict[str, Any]:
    raw_path = directory / "raw" / raw_name
    raw_bytes = raw_text.encode("utf-8", "replace")
    write_once(raw_path, raw_bytes)
    row, stats = policy_row(raw_text if normalized_text is None else normalized_text, **record_args)
    if row:
        records_dir = directory / "records"
        records_dir.mkdir(parents=True, exist_ok=True)
        record_path = records_dir / (safe_name(str(row["id"])) + ".json")
        payload = (json.dumps(row, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
        if record_path.exists():
            prior_row = json.loads(record_path.read_text(encoding="utf-8"))
            if prior_row.get("text") != row.get("text"):
                stats["state"] = "existing_record_conflict_preserved"
                stats["reasons"] = ["same_source_revision_has_different_normalized_text; prior row preserved"]
                row = None
        else:
            write_once(record_path, payload)
    result = {
        "raw_path": str(raw_path),
        "raw_bytes": len(raw_bytes),
        "normalized_id": row["id"] if row else None,
        "state": stats["state"],
        "reasons": stats["reasons"],
        "chars": stats["chars"],
        "words": stats["words"],
        "persona_marker_flag": stats["persona_marker_flag"],
        "cleanup": stats["cleanup"],
    }
    page_log = directory / "pages.jsonl"
    already_logged = False
    if page_log.exists():
        with page_log.open(encoding="utf-8") as f:
            for line in f:
                try:
                    prior = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if prior.get("raw_path") == str(raw_path) or (
                    result["normalized_id"] and prior.get("normalized_id") == result["normalized_id"]
                ):
                    already_logged = True
                    break
    if not already_logged:
        append_jsonl(page_log, result)
    return result


def record_source_filter(directory: Path, *, raw_name: str, raw_text: str, reason: str) -> dict[str, Any]:
    raw_path = directory / "raw" / raw_name
    raw_bytes = raw_text.encode("utf-8", "replace")
    write_once(raw_path, raw_bytes)
    result = {
        "raw_path": str(raw_path),
        "raw_bytes": len(raw_bytes),
        "normalized_id": None,
        "state": "excluded_source_filter",
        "reasons": [reason],
        "chars": len(raw_text),
        "words": len(WORD.findall(raw_text)),
        "persona_marker_flag": bool(PERSONA.search(raw_text)),
        "cleanup": {},
    }
    page_log = directory / "pages.jsonl"
    already_logged = False
    if page_log.exists():
        with page_log.open(encoding="utf-8") as f:
            for line in f:
                try:
                    if json.loads(line).get("raw_path") == str(raw_path):
                        already_logged = True
                        break
                except json.JSONDecodeError:
                    continue
    if not already_logged:
        append_jsonl(page_log, result)
    return result


def write_normalized(directory: Path) -> dict[str, Any]:
    rows = []
    records_dir = directory / "records"
    if records_dir.exists():
        for path in sorted(records_dir.glob("*.json")):
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    temp = directory / "normalized.jsonl.tmp"
    with temp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temp.replace(directory / "normalized.jsonl")
    total_chars = sum(len(r["text"]) for r in rows)
    pages_log = directory / "pages.jsonl"
    if pages_log.exists():
        with pages_log.open(encoding="utf-8") as f:
            page_rows = []
            for line in f:
                try:
                    page_rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        pages_examined = len(page_rows)
        examined_chars = sum(int(row.get("chars", 0)) for row in page_rows)
    else:
        pages_examined = 0
        examined_chars = 0
    return {
        "pages_examined": pages_examined,
        "pages_kept": len(rows),
        "keep_rate": len(rows) / max(1, pages_examined),
        "examined_chars": examined_chars,
        "kept_chars": total_chars,
        "estimated_tokens_chars_div_4_2": round(total_chars / 4.2),
        "token_estimate_method": "chars/4.2; the frozen tokenizer runtime is not used by this scraper",
        "normalized_jsonl": str(directory / "normalized.jsonl"),
    }


def mediawiki_fetch(name: str, fetcher: Fetcher, root: Path, sample_n: int) -> dict[str, Any]:
    config = SOURCE_META[name]
    directory = source_dir(root, name)
    robots = get_robots(fetcher, root, name, config["robots"])
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "generator": "allpages",
        "gapnamespace": "0",
        "gapprefix": "Super Mario 64",
        "gapfrom": "Super Mario 64",
        "gaplimit": str(sample_n),
        "gapfilterredir": "nonredirects",
        "prop": "revisions",
        "rvprop": "ids|timestamp|content",
        "rvslots": "main",
    }
    url = config["api"] + "?" + urlencode(params)
    response_path = directory / "raw" / "mediawiki_api_response_content_v2.json"
    response_meta_path = directory / "raw" / "mediawiki_api_meta_content_v2.json"
    if response_path.exists():
        body = response_path.read_bytes()
        status, error = 200, ""
        response_meta = json.loads(response_meta_path.read_text(encoding="utf-8")) if response_meta_path.exists() else {}
        fetched_at = response_meta.get("fetched_at") or file_mtime_utc(response_path)
    else:
        prior = []
        request_path = root / "requests.jsonl"
        if request_path.exists():
            with request_path.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    parsed = urlparse(event.get("url", ""))
                    if parsed.hostname == config["host"] and parsed.path.endswith("/w/api.php"):
                        prior.append(event)
        prior_statuses = [event.get("status") for event in prior]
        if len(prior_statuses) >= 2 and prior_statuses[-2:] == [403, 403]:
            return {"source": name, "robots": robots, "state": "blocked_http_403_after_retry", "http_status": 403, "error": prior[-1].get("error"), "pages": [], "resumed_from_persisted_block": True}
        if len(prior_statuses) >= 4 and all(s == 429 or isinstance(s, int) and 500 <= s <= 599 for s in prior_statuses[-4:]):
            return {"source": name, "robots": robots, "state": "stopped_after_persisted_429_or_5xx", "http_status": prior_statuses[-1], "error": prior[-1].get("error"), "pages": [], "resumed_from_persisted_block": True}
        status, headers, body, error = fetcher.request(url)
        fetched_at = utc_now()
    state = "ok"
    if status == 403:
        state = "blocked_http_403_after_retry"
        return {"source": name, "robots": robots, "state": state, "http_status": status, "error": error, "pages": []}
    if status != 200:
        return {"source": name, "robots": robots, "state": "http_or_transport_failure", "http_status": status, "error": error, "pages": []}
    write_once(response_path, body)
    write_once(response_meta_path, (json.dumps({"url": url, "http_status": status, "fetched_at": fetched_at}, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    try:
        data = json.loads(body)
    except json.JSONDecodeError as e:
        return {"source": name, "robots": robots, "state": "invalid_json", "http_status": status, "error": str(e), "pages": []}
    pages = data.get("query", {}).get("pages", [])
    summaries = []
    page_results = []
    for page in pages:
        if page.get("missing"):
            summaries.append({"title": page.get("title"), "state": "missing_or_empty"})
            continue
        rev = (page.get("revisions") or [{}])[0]
        revision = rev.get("revid")
        timestamp = rev.get("timestamp")
        content = rev.get("slots", {}).get("main", {}).get("content") or rev.get("*") or ""
        if not content:
            summaries.append({"title": page.get("title"), "state": "missing_or_empty", "revision": revision})
            continue
        title = page.get("title") or "untitled"
        license_name = config["license"]
        if name == "strategywiki" and timestamp and timestamp < "2024-10-01T00:00:00Z":
            license_name = "CC BY-SA 3.0 (revision before 2024-10-01T00:00:00Z)"
        slug = safe_name(f"wikitext-{page.get('pageid','0')}-{revision or 'unknown'}-{title}") + ".txt"
        text = wikitext_to_text(str(content))
        page_url = config["base"] + "/wiki/" + quote(title.replace(" ", "_"), safe="()!,'")
        result = record_page(
            directory,
            raw_name=slug,
            raw_text=str(content),
            normalized_text=text,
            record_args={
                "doc_id": f"{name}:{page.get('pageid','unknown')}:{revision or 'unknown'}",
                "source_group": config["source_group"],
                "origin_url": page_url,
                "fetched_at": fetched_at,
                "revision": revision,
                "revision_timestamp": timestamp,
                "license_name": license_name,
                "rights_note": config["rights_note"],
                "title": title,
                "source_name": name,
            },
        )
        summaries.append({"title": title, "pageid": page.get("pageid"), "revision": revision, "revision_timestamp": timestamp, **result})
        page_results.append(result)
    return {
        "source": name,
        "robots": robots,
        "state": state,
        "http_status": status,
        "requested_api_url": url,
            "pages": summaries,
        "counts": write_normalized(directory),
    }


def load_archive_files() -> list[dict[str, Any]]:
    return json.loads(FETCH_LIST.read_text(encoding="utf-8"))["deferred_files"]


def ia_file_url(item_id: str, filename: str) -> str:
    return f"https://archive.org/download/{quote(item_id, safe='')}/{quote(filename, safe='')}"


def download_mirror_archives(fetcher: Fetcher, root: Path, source: str) -> list[dict[str, Any]]:
    rows = [r for r in load_archive_files() if r.get("source_group") == source]
    output = []
    for row in rows:
        directory = source_dir(root, source)
        target = directory / "mirror" / row["file_name"]
        url = ia_file_url(row["identifier"], row["file_name"])
        info = fetcher.download(url, target, expected_size=int(row["size"]), expected_sha1=row["sha1"])
        info.update({
            "identifier": row["identifier"],
            "file_name": row["file_name"],
            "origin_url": row["origin_url"],
            "download_url": url,
            "sha1_expected": row["sha1"],
            "md5_expected": row.get("md5"),
            "rights_note": row.get("rights_note"),
            "source_group": row.get("source_group"),
        })
        output.append(info)
        append_jsonl(directory / "mirror_manifest.jsonl", info)
        print(f"MIRROR_READY source={source} file={row['file_name']} bytes={info['bytes']} sha1={info['sha1']}", flush=True)
    return output


def seven_zip_entries(archive: Path) -> list[dict[str, Any]]:
    tool = shutil.which("7zz") or shutil.which("7z")
    if not tool:
        raise RuntimeError("7zz/7z unavailable; mirror archive fetched but not extracted")
    proc = subprocess.Popen([tool, "l", "-slt", str(archive)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    entries: list[dict[str, Any]] = []
    current: dict[str, str] = {}
    assert proc.stdout
    for line in proc.stdout:
        line = line.rstrip("\r\n")
        if not line:
            if "Path" in current and "Attributes" in current:
                try:
                    size = int(current.get("Size", "0"))
                except ValueError:
                    size = 0
                if not current.get("Attributes", "").startswith("D") and size > 0:
                    entries.append({"path": current["Path"], "size": size})
            current = {}
            continue
        if " = " in line:
            key, value = line.split(" = ", 1)
            current[key] = value
    if "Path" in current and "Attributes" in current and not current.get("Attributes", "").startswith("D"):
        try:
            size = int(current.get("Size", "0"))
        except ValueError:
            size = 0
        entries.append({"path": current["Path"], "size": size})
    rc = proc.wait()
    if rc != 0:
        stderr = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"7zz list failed ({rc}): {stderr[:500]}")
    return entries


def reservoir_sample(entries: Iterable[dict[str, Any]], n: int, rng: random.Random, predicate: Callable[[dict[str, Any]], bool]) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    seen = 0
    for entry in entries:
        if not predicate(entry):
            continue
        seen += 1
        if len(chosen) < n:
            chosen.append(entry)
        else:
            j = rng.randrange(seen)
            if j < n:
                chosen[j] = entry
    return chosen


def extract_7z_member(archive: Path, member: str, max_bytes: int = MAX_ARCHIVE_MEMBER_BYTES) -> bytes:
    tool = shutil.which("7zz") or shutil.which("7z")
    if not tool:
        raise RuntimeError("7zz/7z unavailable")
    proc = subprocess.Popen([tool, "x", "-so", "-mmt=2", str(archive), member], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout
    out = bytearray()
    while len(out) <= max_bytes:
        chunk = proc.stdout.read(min(64 * 1024, max_bytes + 1 - len(out)))
        if not chunk:
            break
        out.extend(chunk)
    if len(out) > max_bytes:
        proc.terminate()
        proc.wait(timeout=5)
        raise ValueError(f"7z member exceeds sample limit: {member}")
    rc = proc.wait()
    if rc != 0:
        stderr = proc.stderr.read() if proc.stderr else b""
        raise RuntimeError(f"7zz extraction failed ({rc}): {stderr[:500]!r}")
    return bytes(out)


def extract_7z_members(archive: Path, members: list[str], max_bytes: int = MAX_ARCHIVE_MEMBER_BYTES) -> dict[str, bytes]:
    """Extract a small selected set in one pass, important for solid 7z archives."""
    if not members:
        return {}
    tool = shutil.which("7zz") or shutil.which("7z")
    if not tool:
        raise RuntimeError("7zz/7z unavailable")
    TASK_TMP.mkdir(parents=True, exist_ok=True)
    extracted: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory(prefix="retro-7z-", dir=TASK_TMP) as temp_name:
        temp = Path(temp_name)
        cmd = [tool, "x", "-mmt=2", "-y", f"-o{temp}", str(archive), *members]
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            raise RuntimeError(f"7zz selected extraction failed ({proc.returncode}): {proc.stderr[:500]!r}")
        for member in members:
            path = temp / member
            if not path.is_file():
                raise FileNotFoundError(f"7zz did not extract selected member: {member}")
            if path.stat().st_size > max_bytes:
                raise ValueError(f"selected 7z member exceeds sample limit: {member}")
            extracted[member] = path.read_bytes()
    return extracted


def decode_text(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", "replace")


def guess_updated(text: str) -> str | None:
    match = re.search(r"(?im)^\s*(?:last\s+updated|last\s+modified|updated)\s*[:=]\s*(.{3,60})$", text)
    return match.group(1).strip() if match else None


def gamefaqs_candidate(entry: dict[str, Any]) -> bool:
    path = entry["path"]
    segments = path.casefold().split("/")
    return (
        any(part in {"n64", "nintendo 64"} for part in segments)
        and bool(re.search(r"\b(?:faq|guide|walkthrough|strategy guide|manual)\b", Path(path).name, re.I))
        and path.casefold().endswith((".txt", ".faq"))
        and not re.search(r"spanish|french|german|italian|japanese|portuguese|chinese|korean|russian|dutch", path, re.I)
        and not re.search(r"(?:forum|message|profile|user)", path, re.I)
        and 0 < int(entry["size"]) <= MAX_ARCHIVE_MEMBER_BYTES
    )


def textfiles_candidate(entry: dict[str, Any]) -> bool:
    path = entry["path"]
    segments = path.casefold().split("/")
    return (
        bool({"computers", "games", "internet"} & set(segments))
        and path.casefold().endswith((".txt", ".asc"))
        and not re.search(r"(?:hack|exploit|phreak|virus|crack|warez|password)", path, re.I)
        and 0 < int(entry["size"]) <= MAX_ARCHIVE_MEMBER_BYTES
    )


def sample_gamefaqs(root: Path, archives: list[dict[str, Any]], n: int, rng: random.Random) -> dict[str, Any]:
    directory = source_dir(root, "gamefaqs")
    candidates: list[dict[str, Any]] = []
    for row in archives:
        archive = Path(row["path"])
        is_faq_archive = "title" in archive.name.casefold() or "system" in archive.name.casefold()
        entries = seven_zip_entries(archive)
        chosen = reservoir_sample(
            entries,
            max(1, n),
            rng,
            gamefaqs_candidate,
        )
        if is_faq_archive:
            candidates.extend({**e, "archive": str(archive), "archive_info": row} for e in chosen)
    # Keep a source-wide bounded sample across the archive pair.
    candidates.sort(key=lambda x: hashlib.sha256(x["path"].encode()).hexdigest())
    sampled = candidates[:n]
    extracted: dict[str, bytes] = {}
    by_archive: dict[str, list[str]] = {}
    for e in sampled:
        by_archive.setdefault(e["archive"], []).append(e["path"])
    for archive_path, members in by_archive.items():
        extracted.update(extract_7z_members(Path(archive_path), members))
    results = []
    for e in sampled:
        raw = decode_text(extracted[e["path"]])
        text, reason = clean_gamefaq(raw)
        raw_name = safe_name(Path(e["path"]).stem + "-" + hashlib.sha1(e["path"].encode()).hexdigest()[:8]) + ".txt"
        if reason:
            rec = record_source_filter(directory, raw_name=raw_name, raw_text=raw, reason=reason)
            results.append({"path": e["path"], **rec})
            continue
        archived = e["archive_info"]
        revision_hint = guess_updated(raw)
        rec = record_page(
            directory,
            raw_name=raw_name,
            raw_text=raw,
            normalized_text=text,
            record_args={
                "doc_id": f"gamefaqs:{hashlib.sha1(e['path'].encode()).hexdigest()[:24]}",
                "source_group": "retro_gamefaqs",
                "origin_url": archived["download_url"],
                "fetched_at": archived["fetched_at"],
                "revision": None,
                "revision_timestamp": revision_hint,
                "license_name": "author-specific; no blanket training license identified",
                "rights_note": "Author-owned guide text obtained from the Internet Archive mirror; no blanket reuse license identified; private research only.",
                "title": Path(e["path"]).stem,
                "source_name": "gamefaqs_archive_mirror",
                "source_path": e["path"],
            },
        )
        results.append({"path": e["path"], **rec})
    return {"source": "gamefaqs", "state": "sampled_archive_mirror", "robots": {"url": "https://gamefaqs.gamespot.com/robots.txt", "http_status": "403 in earlier 2026-10-20 source audit", "decision": "direct site skipped; IA mirror only", "owner_decision": OWNER_ROBOTS_DECISION}, "archive_files": archives, "sampled_guides": results, "counts": write_normalized(directory)}


def sample_textfiles(root: Path, archives: list[dict[str, Any]], n: int, rng: random.Random) -> dict[str, Any]:
    directory = source_dir(root, "textfiles")
    archive = Path(archives[0]["path"])
    entries = seven_zip_entries(archive)
    chosen = reservoir_sample(
        entries,
        n,
        rng,
        textfiles_candidate,
    )
    extracted = extract_7z_members(archive, [e["path"] for e in chosen])
    results = []
    for e in chosen:
        raw = decode_text(extracted[e["path"]])
        text, reason = clean_textfiles(raw)
        relative = e["path"].split("textfiles.com/", 1)[-1].lstrip("/")
        raw_name = safe_name(Path(relative).stem + "-" + hashlib.sha1(relative.encode()).hexdigest()[:8]) + ".txt"
        if reason:
            rec = record_source_filter(directory, raw_name=raw_name, raw_text=raw, reason=reason)
            results.append({"path": e["path"], **rec})
            continue
        origin = "https://textfiles.com/" + quote(relative, safe="/._-()")
        rec = record_page(
            directory,
            raw_name=raw_name,
            raw_text=raw,
            normalized_text=text,
            record_args={
                "doc_id": f"textfiles:{hashlib.sha1(relative.encode()).hexdigest()[:24]}",
                "source_group": "retro_textfiles",
                "origin_url": origin,
                "fetched_at": archives[0]["fetched_at"],
                "revision": None,
                "revision_timestamp": None,
                "license_name": "unknown; rights vary by individual file",
                "rights_note": "Internet Archive copy of Textfiles.com; no corpus-wide license identified. English prose only; ASCII art, code-like lines, personal contacts, and exploit-topic files filtered.",
                "title": Path(relative).stem,
                "source_name": "textfiles_archive_mirror",
                "source_path": relative,
            },
        )
        results.append({"path": relative, **rec})
    return {"source": "textfiles", "state": "sampled_archive_mirror", "robots": {"url": "https://textfiles.com/robots.txt", "http_status": "timeout in earlier 2026-10-20 source audit", "decision": "direct site skipped; IA mirror only", "owner_decision": OWNER_ROBOTS_DECISION}, "archive_files": archives, "sampled_files": results, "counts": write_normalized(directory)}


def parse_dump_stream(proc: subprocess.Popen[bytes], output_dir: Path, n: int, rng: random.Random, fetched_at: str, rights_note: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    assert proc.stdout
    results = []
    summaries = []
    pages_seen = 0
    root: ET.Element | None = None
    context = ET.iterparse(proc.stdout, events=("end",))
    try:
        for event, elem in context:
            if root is None:
                root = context.root
            if elem.tag.rsplit("}", 1)[-1] != "page":
                continue
            pages_seen += 1
            title = next((x.text or "" for x in elem if x.tag.rsplit("}", 1)[-1] == "title"), "")
            ns = next((x.text or "" for x in elem if x.tag.rsplit("}", 1)[-1] == "ns"), "0")
            if ns != "0" or not title:
                elem.clear()
                continue
            rev = next((x for x in elem if x.tag.rsplit("}", 1)[-1] == "revision"), None)
            if rev is None:
                elem.clear()
                continue
            revid = next((x.text for x in rev if x.tag.rsplit("}", 1)[-1] == "id"), None)
            timestamp = next((x.text for x in rev if x.tag.rsplit("}", 1)[-1] == "timestamp"), None)
            raw_wikitext = next((x.text or "" for x in rev.iter() if x.tag.rsplit("}", 1)[-1] == "text"), "")
            if raw_wikitext and len(raw_wikitext.encode("utf-8", "replace")) <= MAX_ARCHIVE_MEMBER_BYTES:
                # Deterministic reservoir selection over namespace-zero pages.
                if len(results) < n:
                    chosen = True
                    results.append({"title": title, "revid": revid, "timestamp": timestamp, "raw": raw_wikitext})
                else:
                    j = rng.randrange(pages_seen)
                    chosen = j < n
                    if chosen:
                        results[j] = {"title": title, "revid": revid, "timestamp": timestamp, "raw": raw_wikitext}
            elem.clear()
            if root is not None:
                root.clear()
        rc = proc.wait()
        if rc != 0:
            stderr = proc.stderr.read() if proc.stderr else b""
            raise RuntimeError(f"7z XML extraction failed ({rc}): {stderr[:500]!r}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)
    for page in results:
        title = page["title"]
        text = wikitext_to_text(page["raw"])
        slug = safe_name(title + "-" + str(page.get("revid") or "unknown")) + ".txt"
        origin = "https://datacrystal.tcrf.net/wiki/" + quote(title.replace(" ", "_"), safe="()!,'")
        result = record_page(
            output_dir,
            raw_name=slug,
            raw_text=page["raw"],
            normalized_text=text,
            record_args={
                "doc_id": f"datacrystal:{page.get('revid') or hashlib.sha1(title.encode()).hexdigest()[:16]}",
                "source_group": "retro_datacrystal",
                "origin_url": origin,
                "fetched_at": fetched_at,
                "revision": page.get("revid"),
                "revision_timestamp": page.get("timestamp"),
                "license_name": "GNU Free Documentation License 1.2 unless otherwise noted (IA item metadata)",
                "rights_note": rights_note,
                "title": title,
                "source_name": "datacrystal_ia_dump",
            },
        )
        summaries.append({"title": title, "revision": page.get("revid"), "revision_timestamp": page.get("timestamp"), **result})
    return results, summaries


def sample_datacrystal(root: Path, archives: list[dict[str, Any]], n: int, rng: random.Random) -> dict[str, Any]:
    directory = source_dir(root, "datacrystal")
    current = next((r for r in archives if "wikidump" in r["file_name"]), None)
    if not current:
        return {"source": "datacrystal", "state": "current_dump_missing", "archive_files": archives, "pages": []}
    tool = shutil.which("7zz") or shutil.which("7z")
    if not tool:
        return {"source": "datacrystal", "state": "7zz_missing_archive_retained", "archive_files": archives, "pages": []}
    entries = seven_zip_entries(Path(current["path"]))
    xml_entry = next((e for e in entries if e["path"].casefold().endswith(".xml")), None)
    if not xml_entry:
        return {"source": "datacrystal", "state": "xml_member_missing", "archive_files": archives, "pages": []}
    proc = subprocess.Popen([tool, "x", "-so", "-mmt=2", current["path"], xml_entry["path"]], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    rights = "IA dump metadata reports GNU FDL 1.2 unless otherwise noted; per-page exceptions are unresolved."
    selected, summaries = parse_dump_stream(proc, directory, n, rng, current["fetched_at"], rights)
    return {"source": "datacrystal", "state": "sampled_current_dump", "robots": {"url": "https://datacrystal.tcrf.net/robots.txt", "http_status": "403 in earlier 2026-10-20 source audit", "decision": "direct site skipped; IA dump only", "owner_decision": OWNER_ROBOTS_DECISION}, "archive_files": archives, "dump_pages_seen": "streamed namespace-zero XML dump; sample selected by reservoir", "pages": summaries, "counts": write_normalized(directory)}


def summarize_source_dirs(root: Path) -> dict[str, Any]:
    out = {}
    for name in ("strategywiki", "tcrf", "gamefaqs", "textfiles", "datacrystal"):
        d = root / name
        if not d.exists():
            continue
        out[name] = write_normalized(d)
    return out


def summarize_current_sample(source_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for name, result in source_results.items():
        rows = result.get("sampled_guides") or result.get("sampled_files") or result.get("pages") or []
        rows = [row for row in rows if isinstance(row, dict)]
        examined_chars = sum(int(row.get("chars", 0)) for row in rows)
        kept_rows = [row for row in rows if row.get("state") == "kept"]
        kept_chars = sum(int(row.get("chars", 0)) for row in kept_rows)
        summary[name] = {
            "pages_examined": len(rows),
            "pages_kept": len(kept_rows),
            "keep_rate": len(kept_rows) / max(1, len(rows)),
            "examined_chars": examined_chars,
            "kept_chars": kept_chars,
            "estimated_tokens_chars_div_4_2": round(kept_chars / 4.2),
            "token_estimate_method": "chars/4.2; frozen tokenizer runtime unavailable on Mac",
        }
    return summary


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.per_site_cap < 1 or args.sample_per_source < 1:
        raise ValueError("cap and sample count must be positive")
    sample_seed = init_output(args.out_root, args.seed)
    def sample_rng(name: str) -> random.Random:
        digest = hashlib.sha256(f"{sample_seed}:{name}".encode()).digest()
        return random.Random(int.from_bytes(digest[:8], "big"))

    delay_rng = random.Random()
    limiter = RateLimiter(
        args.out_root,
        cap=args.per_site_cap,
        delay_min=args.delay_min,
        delay_max=args.delay_max,
        rng=delay_rng,
    )
    fetcher = Fetcher(args.out_root, limiter)
    result: dict[str, Any] = {
        "schema": "t64-retro-scrape-run-v1",
        "task_id": TASK_ID,
        "started_at": utc_now(),
        "sample_seed": sample_seed,
        "host_policy": {"threads": 1, "max_rss_gb": 8, "nice": 10, "taskpolicy_class": "utility"},
        "request_policy": {
            "user_agent": USER_AGENT,
            "max_inflight_per_host": 1,
            "random_delay_seconds": [args.delay_min, args.delay_max],
            "long_pause_every_requests": LONG_PAUSE_AFTER,
            "long_pause_seconds": [LONG_PAUSE_MIN, LONG_PAUSE_MAX],
            "per_site_cap_per_hour": args.per_site_cap,
            "backoff": "exponential for 429/5xx and transport errors; Retry-After honored; one delayed retry for HTTP 403 then stop",
            "proxy_or_fingerprint_rotation": False,
        },
        "owner_robots_decision": OWNER_ROBOTS_DECISION,
        "source_results": {},
    }
    # Direct MediaWiki sources are one batched API call per site after robots capture.
    for name in ("strategywiki", "tcrf"):
        if name in args.sources:
            try:
                result["source_results"][name] = mediawiki_fetch(name, fetcher, args.out_root, args.sample_per_source)
            except StopSource as e:
                result["source_results"][name] = {"source": name, "state": "hourly_cap_stop", "error": str(e)}
            print(f"SOURCE_DONE source={name} state={result['source_results'][name].get('state')}", flush=True)
    # Public archive mirrors replace blocked GameFAQs/Textfiles/Data Crystal site requests.
    for name, source_group, sampler in (
        ("gamefaqs", "gamefaqs", sample_gamefaqs),
        ("textfiles", "bbs_text", sample_textfiles),
        ("datacrystal", "community_wiki", sample_datacrystal),
    ):
        if name not in args.sources:
            continue
        try:
            archives = download_mirror_archives(fetcher, args.out_root, source_group)
            if name == "gamefaqs":
                sampled = sampler(args.out_root, archives, args.sample_per_source, sample_rng(name))
            elif name == "textfiles":
                sampled = sampler(args.out_root, archives, args.sample_per_source, sample_rng(name))
            else:
                sampled = sampler(args.out_root, archives, args.sample_per_source, sample_rng(name))
            result["source_results"][name] = sampled
        except (StopSource, RuntimeError, ValueError, FileExistsError) as e:
            result["source_results"][name] = {"source": name, "state": "stopped_or_failed", "error": f"{type(e).__name__}: {e}"}
        print(f"SOURCE_DONE source={name} state={result['source_results'][name].get('state')}", flush=True)
    result["source_counts"] = summarize_source_dirs(args.out_root)
    result["sample_counts"] = summarize_current_sample(result["source_results"])
    request_events = []
    request_path = args.out_root / "requests.jsonl"
    if request_path.exists():
        with request_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    request_events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    for name, source_result in result["source_results"].items():
        if name in SOURCE_META:
            hosts = {SOURCE_META[name]["host"]}
            urls = {SOURCE_META[name]["robots"], SOURCE_META[name]["api"]}
        else:
            hosts = {"archive.org"}
            group = {"gamefaqs": "gamefaqs", "textfiles": "bbs_text", "datacrystal": "community_wiki"}[name]
            archive_rows = [r for r in load_archive_files() if r.get("source_group") == group]
            urls = {ia_file_url(r["identifier"], r["file_name"]) for r in archive_rows}
        source_result["total_requests"] = sum(
            1 for event in request_events
            if (urlparse(event.get("url", "")).hostname or "").lower() in hosts
            and (not urls or event.get("url") in urls or any(event.get("url", "").startswith(str(u)) for u in urls if u))
        )
    result["finished_at"] = utc_now()
    result["request_count"] = len(request_events)
    summary_path = args.out_root / "run_summary.json"
    tmp = summary_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(summary_path)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--sample-per-source", type=int, default=8)
    ap.add_argument("--per-site-cap", type=int, default=PER_SITE_CAP_DEFAULT)
    ap.add_argument("--delay-min", type=float, default=DELAY_MIN_DEFAULT)
    ap.add_argument("--delay-max", type=float, default=DELAY_MAX_DEFAULT)
    ap.add_argument("--seed", type=int, default=None, help="optional repeatable sample seed; request delays remain randomized")
    ap.add_argument("--sources", nargs="+", choices=("strategywiki", "tcrf", "gamefaqs", "textfiles", "datacrystal"), default=("strategywiki", "tcrf", "gamefaqs", "textfiles", "datacrystal"))
    args = ap.parse_args()
    if args.delay_min < 4 or args.delay_max < args.delay_min:
        raise SystemExit("delay range must start at 4 seconds or later")
    result = run(args)
    print(json.dumps({"finished_at": result["finished_at"], "request_count": result["request_count"], "source_counts": result["source_counts"], "states": {k: v.get("state") for k, v in result["source_results"].items()}}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
