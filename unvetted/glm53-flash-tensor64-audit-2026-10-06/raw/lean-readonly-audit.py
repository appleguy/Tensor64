#!/usr/bin/env python3
"""Lean direct OpenAI-compatible read-only audit runner for local models."""

from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = HERE / "qwen-audit-profile" / "audit-protocol-compact.md"
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TOOL_OUTPUT_CHARS = 48_000
MAX_WEB_OUTPUT_CHARS = 24_000
FIRECRAWL_MCP_URL = "https://mcp.firecrawl.dev/v2/mcp"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file under the audit repository root by repo-relative path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer", "minimum": 1, "description": "1-based starting line"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 1000, "description": "maximum lines"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Regex-search text files under the audit root. Returns repo-relative path, line number, and matching line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "description": "optional repo-relative file or directory"},
                    "glob": {"type": "string", "description": "optional filename/path glob filter"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 200},
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "List paths under the audit root matching a repo-relative glob.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 500},
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_history",
            "description": "Read-only Git archaeology inside the audit repository. Supports bounded log/show/diff/blame queries; mutation and arbitrary Git arguments are not exposed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {"type": "string", "enum": ["log", "show", "diff", "blame"]},
                    "revision": {"type": "string", "maxLength": 120},
                    "path": {"type": "string", "description": "optional repo-relative path"},
                    "max_lines": {"type": "integer", "minimum": 1, "maximum": 1000},
                },
                "required": ["operation"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "symbol_search",
            "description": "Find exact identifier references under the audit root and classify likely definitions versus references.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "maxLength": 200},
                    "path": {"type": "string", "description": "optional repo-relative file or directory"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 300},
                },
                "required": ["symbol"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_data",
            "description": "Inspect a repository-local JSON, JSONL, or CSV result file without executing code. Returns shape/schema, sample rows, and basic numeric summaries.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_rows": {"type": "integer", "minimum": 1, "maximum": 100},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
 ]

WEB_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the public web. Send only a concise public-information query; never include repository contents, local paths, secrets, or private data.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "maxLength": 500},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                    "category": {"type": "string", "enum": ["developer", "research"]},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch one public HTTP(S) webpage from the open Internet. Never use it for local/private-network URLs or to upload local data.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "maxLength": 2048}},
                "required": ["url"],
                "additionalProperties": False,
            },
        },
    },
]


class AuditError(RuntimeError):
    pass


def firecrawl_call(name: str, arguments: dict, timeout: float = 30.0) -> str:
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }
    req = urllib.request.Request(
        FIRECRAWL_MCP_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError) as exc:
        raise AuditError(f"web MCP request failed: {exc}") from exc

    candidates = []
    for line in body.splitlines():
        if line.startswith("data:"):
            candidates.append(line[5:].strip())
    if not candidates and body.lstrip().startswith("{"):
        candidates.append(body.strip())
    for raw in candidates:
        try:
            envelope = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if envelope.get("error"):
            raise AuditError(f"web MCP error: {envelope['error']}")
        result = envelope.get("result") or {}
        content = result.get("content") or []
        texts = [item.get("text", "") for item in content if item.get("type") == "text"]
        if texts:
            return "\n".join(texts)
        if result:
            return json.dumps(result, ensure_ascii=False)
    raise AuditError("web MCP returned no parseable result")


class ReadOnlyTools:
    def __init__(self, root: Path, web_enabled: bool = False):
        self.root = root.resolve()
        self.web_enabled = web_enabled

    def resolve(self, value: str) -> Path:
        if not isinstance(value, str) or not value:
            raise AuditError("path must be a non-empty string")
        candidate = Path(value)
        if candidate.is_absolute():
            raise AuditError("absolute paths are forbidden; use repo-relative paths")
        resolved = (self.root / candidate).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise AuditError("path escapes audit repository root") from exc
        return resolved

    @staticmethod
    def _text(path: Path) -> str | None:
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                return None
            data = path.read_bytes()
        except (OSError, ValueError):
            return None
        if b"\0" in data[:8192]:
            return None
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            return None

    def read_file(self, args: dict) -> str:
        path = self.resolve(args["path"])
        if not path.is_file():
            raise AuditError(f"not a regular file: {args['path']}")
        text = self._text(path)
        if text is None:
            raise AuditError("file is binary, non-UTF-8, unreadable, or too large")
        lines = text.splitlines()
        offset = int(args.get("offset", 1))
        limit = min(int(args.get("limit", 400)), 1000)
        if offset < 1 or limit < 1:
            raise AuditError("offset and limit must be positive")
        selected = lines[offset - 1 : offset - 1 + limit]
        end = offset + len(selected) - 1
        body = "\n".join(f"{i}: {line}" for i, line in enumerate(selected, offset))
        return f"{args['path']} lines {offset}-{max(offset-1, end)} of {len(lines)}\n{body}"

    def glob(self, args: dict) -> str:
        pattern = args["pattern"]
        if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            raise AuditError("glob pattern must stay within audit root")
        limit = min(int(args.get("max_results", 200)), 500)
        out = []
        for path in sorted(self.root.glob(pattern)):
            try:
                rel = path.resolve().relative_to(self.root)
            except ValueError:
                continue
            suffix = "/" if path.is_dir() else ""
            out.append(rel.as_posix() + suffix)
            if len(out) >= limit:
                break
        return "\n".join(out) if out else "(no matches)"

    def grep_search(self, args: dict) -> str:
        try:
            regex = re.compile(args["pattern"])
        except re.error as exc:
            raise AuditError(f"invalid regex: {exc}") from exc
        base_arg = args.get("path", ".")
        base = self.resolve(base_arg)
        if not base.exists():
            raise AuditError(f"path does not exist: {base_arg}")
        glob_filter = args.get("glob")
        limit = min(int(args.get("max_results", 80)), 200)
        files = [base] if base.is_file() else base.rglob("*")
        out = []
        for path in files:
            if not path.is_file():
                continue
            try:
                rel = path.resolve().relative_to(self.root).as_posix()
            except ValueError:
                continue
            if glob_filter and not (fnmatch.fnmatch(rel, glob_filter) or fnmatch.fnmatch(path.name, glob_filter)):
                continue
            text = self._text(path)
            if text is None:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    out.append(f"{rel}:{lineno}:{line}")
                    if len(out) >= limit:
                        return "\n".join(out)
        return "\n".join(out) if out else "(no matches)"

    def symbol_search(self, args: dict) -> str:
        symbol = args["symbol"]
        if not isinstance(symbol, str) or not symbol.strip() or len(symbol) > 200:
            raise AuditError("symbol must be a non-empty identifier-like string")
        symbol = symbol.strip()
        if "\n" in symbol or "\r" in symbol:
            raise AuditError("symbol must be one line")
        base_arg = args.get("path", ".")
        base = self.resolve(base_arg)
        if not base.exists():
            raise AuditError(f"path does not exist: {base_arg}")
        limit = min(max(int(args.get("max_results", 120)), 1), 300)
        token = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(symbol)}(?![A-Za-z0-9_])")
        definition_hint = re.compile(
            rf"\b(?:def|class|struct|enum|union|typedef|fn|function|static|extern|const|#define)\b[^\n]*"
            rf"(?<![A-Za-z0-9_]){re.escape(symbol)}(?![A-Za-z0-9_])|"
            rf"^\s*{re.escape(symbol)}\s*\("
        )
        files = [base] if base.is_file() else base.rglob("*")
        out = []
        for file_path in files:
            if not file_path.is_file():
                continue
            try:
                rel = file_path.resolve().relative_to(self.root).as_posix()
            except ValueError:
                continue
            text = self._text(file_path)
            if text is None:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                if not token.search(line):
                    continue
                kind = "likely-definition" if definition_hint.search(line) else "reference"
                out.append(f"{kind}\t{rel}:{lineno}:{line}")
                if len(out) >= limit:
                    return "\n".join(out)
        return "\n".join(out) if out else "(no symbol matches)"

    @staticmethod
    def _numeric_summary(rows: list[dict]) -> dict:
        values: dict[str, list[float]] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            for key, value in row.items():
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, float)):
                    values.setdefault(str(key), []).append(float(value))
                elif isinstance(value, str):
                    try:
                        number = float(value)
                    except ValueError:
                        continue
                    values.setdefault(str(key), []).append(number)
        out = {}
        for key, nums in sorted(values.items()):
            if not nums:
                continue
            out[key] = {
                "count": len(nums),
                "min": min(nums),
                "max": max(nums),
                "mean": sum(nums) / len(nums),
            }
        return out

    def inspect_data(self, args: dict) -> str:
        path = self.resolve(args["path"])
        if not path.is_file():
            raise AuditError(f"not a regular file: {args['path']}")
        if path.suffix.lower() not in {".json", ".jsonl", ".csv"}:
            raise AuditError("inspect_data supports only .json, .jsonl, and .csv")
        if path.stat().st_size > 16 * 1024 * 1024:
            raise AuditError("data file exceeds 16 MiB inspection limit")
        max_rows = min(max(int(args.get("max_rows", 20)), 1), 100)
        rows: list[dict] = []
        total_rows = 0
        top_level: dict[str, object] = {}

        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                columns = reader.fieldnames or []
                for row in reader:
                    total_rows += 1
                    if len(rows) < max_rows:
                        rows.append(dict(row))
            top_level["columns"] = columns
        elif path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as handle:
                for lineno, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise AuditError(f"invalid JSONL at line {lineno}: {exc}") from exc
                    total_rows += 1
                    if len(rows) < max_rows:
                        rows.append(item if isinstance(item, dict) else {"value": item})
        else:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise AuditError(f"invalid JSON: {exc}") from exc
            if isinstance(payload, list):
                total_rows = len(payload)
                rows = [
                    item if isinstance(item, dict) else {"value": item}
                    for item in payload[:max_rows]
                ]
            elif isinstance(payload, dict):
                top_level["keys"] = sorted(map(str, payload.keys()))[:200]
                list_value = next(
                    (value for value in payload.values()
                     if isinstance(value, list) and value and isinstance(value[0], dict)),
                    None,
                )
                if list_value is not None:
                    total_rows = len(list_value)
                    rows = list_value[:max_rows]
                else:
                    total_rows = 1
                    rows = [payload]
            else:
                total_rows = 1
                rows = [{"value": payload}]

        result = {
            "path": args["path"],
            "bytes": path.stat().st_size,
            "rows": total_rows,
            **top_level,
            "sample": rows,
            "numeric_summary_of_sample": self._numeric_summary(rows),
        }
        return json.dumps(result, ensure_ascii=False, indent=2)

    @staticmethod
    def _guard_revision(value: str | None) -> str:
        revision = (value or "HEAD").strip()
        if not re.fullmatch(r"[A-Za-z0-9._/~^:+-]{1,120}", revision) or revision.startswith("-"):
            raise AuditError("invalid Git revision")
        return revision

    def git_history(self, args: dict) -> str:
        if not (self.root / ".git").exists():
            raise AuditError("Git history is unavailable: audit root is not a full checkout")
        operation = args["operation"]
        limit = min(max(int(args.get("max_lines", 300)), 1), 1000)
        revision = self._guard_revision(args.get("revision"))
        rel_path = None
        if args.get("path"):
            resolved = self.resolve(args["path"])
            if not resolved.exists():
                raise AuditError(f"path does not exist: {args['path']}")
            rel_path = resolved.relative_to(self.root).as_posix()

        if operation == "log":
            cmd = ["git", "log", "--no-decorate", "--date=iso-strict",
                   "--format=%h %ad %an %s", "-n", "100"]
            if rel_path:
                cmd += ["--", rel_path]
        elif operation == "show":
            cmd = ["git", "show", "--no-ext-diff", "--format=fuller", revision]
            if rel_path:
                cmd += ["--", rel_path]
        elif operation == "diff":
            cmd = ["git", "diff", "--no-ext-diff", revision]
            if rel_path:
                cmd += ["--", rel_path]
        elif operation == "blame":
            if not rel_path:
                raise AuditError("git blame requires a repo-relative path")
            cmd = ["git", "blame", "--date=short", revision, "--", rel_path]
        else:
            raise AuditError("unsupported Git operation")

        try:
            cp = subprocess.run(
                cmd, cwd=self.root, text=True, capture_output=True,
                timeout=20, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AuditError(f"read-only Git query failed: {exc}") from exc
        if cp.returncode:
            raise AuditError(f"Git query failed: {cp.stderr.strip()[:1000]}")
        lines = cp.stdout.splitlines()
        body = "\n".join(lines[:limit])
        if len(lines) > limit:
            body += f"\n...[Git output truncated after {limit} lines]"
        return body or "(no Git output)"

    @staticmethod
    def _guard_public_query(query: str) -> str:
        if not isinstance(query, str) or not query.strip():
            raise AuditError("web query must be a non-empty string")
        query = query.strip()
        if len(query) > 500 or "\n" in query or "\r" in query:
            raise AuditError("web query must be a single line of at most 500 characters")
        forbidden = ("/Volumes/", "/Users/", "/home/", "\\Users\\", "C:\\", "E:\\")
        if any(token in query for token in forbidden):
            raise AuditError("web query appears to contain a local path")
        return query

    @staticmethod
    def _guard_public_url(value: str) -> str:
        if not isinstance(value, str) or len(value) > 2048:
            raise AuditError("web URL must be a string of at most 2048 characters")
        parsed = urllib.parse.urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise AuditError("web URL must be public HTTP(S)")
        host = parsed.hostname.lower().rstrip(".")
        if host == "localhost" or host.endswith(".local"):
            raise AuditError("local/private-network URLs are forbidden")
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None
        if ip and (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved):
            raise AuditError("local/private-network URLs are forbidden")
        return value

    def web_search(self, args: dict) -> str:
        if not self.web_enabled:
            raise AuditError("web research is disabled")
        query = self._guard_public_query(args["query"])
        limit = min(max(int(args.get("limit", 5)), 1), 10)
        category = args.get("category")
        fc_args = {
            "query": query,
            "limit": limit,
            "sources": ["web"],
            "domainTools": False,
            "highlights": True,
        }
        if category:
            if category not in {"developer", "research"}:
                raise AuditError("invalid web-search category")
            fc_args["categories"] = [category]
        result = firecrawl_call("firecrawl_search", fc_args)
        return result[:MAX_WEB_OUTPUT_CHARS] + (
            "\n...[web output truncated]" if len(result) > MAX_WEB_OUTPUT_CHARS else ""
        )

    def web_fetch(self, args: dict) -> str:
        if not self.web_enabled:
            raise AuditError("web research is disabled")
        url = self._guard_public_url(args["url"])
        result = firecrawl_call(
            "firecrawl_scrape",
            {
                "url": url,
                "formats": ["markdown"],
                "onlyMainContent": True,
                "removeBase64Images": True,
            },
        )
        return result[:MAX_WEB_OUTPUT_CHARS] + (
            "\n...[web output truncated]" if len(result) > MAX_WEB_OUTPUT_CHARS else ""
        )

    def call(self, name: str, args: dict) -> str:
        allowed = {"read_file", "grep_search", "glob", "git_history", "symbol_search", "inspect_data"}
        if self.web_enabled:
            allowed |= {"web_search", "web_fetch"}
        if name not in allowed:
            raise AuditError(f"tool not allowed: {name}")
        result = getattr(self, name)(args)
        limit = MAX_WEB_OUTPUT_CHARS if name.startswith("web_") else MAX_TOOL_OUTPUT_CHARS
        if len(result) > limit:
            result = result[:limit] + "\n...[tool output truncated]"
        return result


def emit(kind: str, **fields) -> None:
    print(json.dumps({"type": kind, **fields}, ensure_ascii=False), flush=True)


def completion(base_url: str, api_key: str, payload: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise AuditError(f"HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise AuditError(f"completion request failed: {exc}") from exc


def build_system(protocol: str, root: Path, web_enabled: bool) -> str:
    scope = (
        "FULL CHECKOUT INDICATOR: a .git entry is present at the audit root. "
        "Repository-local absence claims still require search evidence."
        if (root / ".git").exists()
        else
        "POTENTIALLY INCOMPLETE SNAPSHOT: no .git entry is present at the audit root. "
        "Missing files, callers, tests, CI, guards, or configuration may have been intentionally omitted."
    )
    web = (
        "WEB RESEARCH ENABLED. The read-only web_search and web_fetch tools may be used for public "
        "Internet research. Never send repository contents, local paths, secrets, credentials, "
        "private data, or copied source text to a web tool. Web evidence is supplementary to direct "
        "repository evidence; clearly distinguish the two."
        if web_enabled
        else "WEB RESEARCH DISABLED by the launcher. Do not attempt network research."
    )
    return f"{protocol}\n\n# Launcher capability policy\n\n{web}\n{scope}"


def build_seed_context(tools: ReadOnlyTools, paths: list[str]) -> str:
    if not paths:
        return ""
    parts = ["# Seeded repository source"]
    for path in paths:
        body = tools.read_file({"path": path, "offset": 1, "limit": 1000})
        parts.append(f"## {path}\n{body}")
    return "\n\n".join(parts)


def build_seed_metadata(tools: ReadOnlyTools, paths: list[str]) -> list[dict[str, object]]:
    metadata: list[dict[str, object]] = []
    for path in paths:
        resolved = tools.resolve(path)
        if not resolved.is_file():
            raise AuditError(f"not a regular file: {path}")
        data = resolved.read_bytes()
        metadata.append({
            "path": path,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    return metadata


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--prompt-file", type=Path, required=True)
    ap.add_argument("--base-url", default=os.getenv("LEAN_AUDIT_BASE_URL", "http://127.0.0.1:8090/v1"))
    ap.add_argument("--api-key", default=os.getenv("LEAN_AUDIT_API_KEY", "local"))
    ap.add_argument("--model", default=os.getenv("LEAN_AUDIT_MODEL", "glm-5.3-flash-colibri"))
    ap.add_argument("--protocol-file", type=Path, default=DEFAULT_PROTOCOL)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--max-tool-calls", type=int, default=20)
    ap.add_argument("--max-wall-seconds", type=float, default=600)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh"], default="high")
    ap.add_argument("--first-tool", choices=["read_file", "grep_search", "glob", "git_history", "symbol_search", "inspect_data"],
                    help="force this read-only tool on the first model turn; later turns use auto")
    ap.add_argument("--seed-file", action="append", default=[],
                    help="repo-relative source file to embed in the initial user message; repeatable")
    ap.add_argument("--no-tools", action="store_true",
                    help="omit function schemas entirely; useful for a closed seeded review")
    ap.add_argument("--cache-slot", type=int, default=0)
    ap.add_argument("--web", action="store_true")
    args = ap.parse_args()

    root = args.repo.resolve()
    if not root.is_dir():
        raise SystemExit(f"audit repo is not a directory: {root}")
    if not args.prompt_file.is_file():
        raise SystemExit(f"prompt file missing: {args.prompt_file}")
    if not args.protocol_file.is_file():
        raise SystemExit(f"protocol file missing: {args.protocol_file}")
    if args.max_turns < 1 or args.max_tool_calls < 0 or args.max_wall_seconds <= 0:
        raise SystemExit("invalid limits")
    if args.no_tools and args.first_tool:
        raise SystemExit("--no-tools cannot be combined with --first-tool")

    protocol = args.protocol_file.read_text(encoding="utf-8")
    task = args.prompt_file.read_text(encoding="utf-8")
    tools = ReadOnlyTools(root, web_enabled=args.web)
    seed_context = build_seed_context(tools, args.seed_file)
    seed_metadata = build_seed_metadata(tools, args.seed_file)
    user_content = task if not seed_context else f"{task}\n\n{seed_context}"
    messages = [
        {"role": "system", "content": build_system(protocol, root, args.web)},
        {"role": "user", "content": user_content},
    ]
    started = time.monotonic()
    tool_calls = 0
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    active_tools = [] if args.no_tools else ["read_file", "grep_search", "glob", "git_history", "symbol_search", "inspect_data"] + (["web_search", "web_fetch"] if args.web else [])
    emit("session_start", model=args.model, repo=str(root), tools=active_tools,
         seeded_files=args.seed_file, seed_metadata=seed_metadata,
         limits={"turns": args.max_turns, "tool_calls": args.max_tool_calls, "wall_seconds": args.max_wall_seconds},
         reasoning_effort=args.reasoning_effort)

    try:
        for turn in range(1, args.max_turns + 1):
            remaining = args.max_wall_seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise AuditError("wall-time limit exceeded")
            payload = {
                "model": args.model,
                "messages": messages,
                "stream": False,
                "max_tokens": args.max_tokens,
                "reasoning_effort": args.reasoning_effort,
                "enable_thinking": True,
                "cache_slot": args.cache_slot,
            }
            if not args.no_tools:
                payload["tools"] = TOOLS + (WEB_TOOLS if args.web else [])
                payload["tool_choice"] = (
                    {"type": "function", "function": {"name": args.first_tool}}
                    if turn == 1 and args.first_tool else "auto"
                )
            emit("request", turn=turn, message_count=len(messages))
            response = completion(args.base_url, args.api_key, payload, remaining)
            for key in usage:
                usage[key] += int((response.get("usage") or {}).get(key, 0) or 0)
            choices = response.get("choices") or []
            if not choices:
                raise AuditError("completion response had no choices")
            message = choices[0].get("message") or {}
            content = message.get("content") or ""
            reasoning = message.get("reasoning_content")
            calls = message.get("tool_calls") or []
            emit("assistant", turn=turn, content=content, reasoning=reasoning, tool_calls=calls,
                 finish_reason=choices[0].get("finish_reason"), usage=response.get("usage"))
            assistant_message = {"role": "assistant", "content": content}
            if reasoning:
                assistant_message["reasoning_content"] = reasoning
            if calls:
                assistant_message["tool_calls"] = calls
            messages.append(assistant_message)

            if not calls:
                emit("result", status="success", turns=turn, tool_calls=tool_calls,
                     wall_seconds=round(time.monotonic() - started, 3), usage=usage, content=content)
                return 0

            for call in calls:
                tool_calls += 1
                if tool_calls > args.max_tool_calls:
                    raise AuditError("tool-call limit exceeded")
                call_id = call.get("id") or f"call_{turn}_{tool_calls}"
                fn = call.get("function") or {}
                name = fn.get("name")
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if not isinstance(parsed, dict):
                        raise ValueError("arguments are not an object")
                    result = tools.call(name, parsed)
                    ok = True
                except Exception as exc:
                    result = f"TOOL_ERROR: {exc}"
                    ok = False
                emit("tool", turn=turn, call_id=call_id, name=name, arguments=raw_args, ok=ok, result=result)
                messages.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": result})

        raise AuditError("turn limit exceeded")
    except AuditError as exc:
        emit("result", status="error", error=str(exc), turns=min(args.max_turns, len([m for m in messages if m["role"] == "assistant"])),
             tool_calls=tool_calls, wall_seconds=round(time.monotonic() - started, 3), usage=usage)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
