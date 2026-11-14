#!/usr/bin/env python3
"""Host decoder for the compact console records of the production sustained ROM (benchmarks/n64/t64_rec.h, b-7bk.5.10).

The ROM sends `R,<id:4 hex>[,<field>]...` instead of a formatted T64BENCH line. The format text is found in the staged
source (every `w7_log("...")` literal), keyed by the same 16-bit id the compiler folds from its first 32 characters, so
decode_payload() returns the text a debug build would have written. Plain lines pass through unchanged.
"""
import re
import struct
import sys
from pathlib import Path

ID_CHARS = 32
SPEC = re.compile(r'%([-+ #0]*)(\d+)?(?:\.(\d+))?(hh|h|ll|l|z|j|t|L)?([diouxXcsfFeEgG%])')
CALL = re.compile(r'\b(?:w7_log|T64_LOG)\(\s*((?:"(?:[^"\\\n]|\\.)*"\s*)+)')
LIT = re.compile(r'"((?:[^"\\\n]|\\.)*)"')
ESC = {'n': '\n', 't': '\t', 'r': '\r', '\\': '\\', '"': '"', "'": "'", 'a': '\a', 'b': '\b', 'f': '\f', 'v': '\v'}


def c_unescape(body: str) -> str:
    out, i = [], 0
    while i < len(body):
        c = body[i]
        if c != '\\':
            out.append(c); i += 1; continue
        i += 1
        c = body[i]
        if c in ESC:
            out.append(ESC[c]); i += 1
        elif c == 'x':
            m = re.match(r'[0-9a-fA-F]+', body[i + 1:])
            out.append(chr(int(m.group(), 16) & 0xff)); i += 1 + len(m.group())
        elif c in '01234567':
            m = re.match(r'[0-7]{1,3}', body[i:])
            out.append(chr(int(m.group(), 8))); i += len(m.group())
        else:
            raise ValueError(f'unsupported C escape \\{c}')
    return ''.join(out)


def format_id(fmt: str) -> int:
    """Same fold as T64_ID: djb2-xor over the first 32 chars (NUL padded), 32-bit, folded to 16 bits."""
    data = fmt.encode('latin-1')[:ID_CHARS].ljust(ID_CHARS, b'\0')
    h = 5381
    for b in data:
        h = ((h * 33) & 0xffffffff) ^ b
    return (h ^ (h >> 16)) & 0xffff


def is_plain(fmt: str) -> bool:
    return fmt[:1] in ('E', 'S')


def formats_from_text(text: str) -> list[str]:
    out = []
    for m in CALL.finditer(text):
        out.append(c_unescape(''.join(LIT.findall(m.group(1)))))
    return out


def formats_from_tree_text(text: str) -> dict[int, str]:
    table: dict[int, str] = {}
    for fmt in formats_from_text(text):
        if is_plain(fmt):
            continue
        rid = format_id(fmt)
        if table.setdefault(rid, fmt) != fmt:
            raise ValueError(f'compact id {rid:04x} collides: {table[rid]!r} vs {fmt!r}')
    return table


def formats_from_tree(root) -> dict[int, str]:
    """id -> format for every compact-eligible log literal under root (staged source). Colliding ids are an error."""
    table: dict[int, str] = {}
    for path in sorted(Path(root).rglob('*')):
        if path.suffix not in ('.c', '.h') or not path.is_file():
            continue
        for fmt in formats_from_text(path.read_text(errors='replace')):
            if is_plain(fmt):
                continue
            rid = format_id(fmt)
            if table.setdefault(rid, fmt) != fmt:
                raise ValueError(f'compact id {rid:04x} collides: {table[rid]!r} vs {fmt!r}')
    return table


def _render(fmt: str, fields: list[str]) -> str:
    it = iter(fields)

    def one(m):
        flags, width, prec, length, conv = m.groups()
        if conv == '%':
            return '%'
        try:
            raw = next(it)
        except StopIteration:
            raise ValueError(f'too few fields for {fmt!r}') from None
        spec = '%' + flags + (width or '') + ('.' + prec if prec is not None else '')
        if conv == 's':
            return (spec + 's') % bytes.fromhex(raw).decode('latin-1')
        v = int(raw, 16)
        if conv in 'fFeEgG':
            return (spec + conv) % struct.unpack('>d', v.to_bytes(8, 'big'))[0]
        bits = 64 if length in ('ll', 'j', 'z', 't') else 32
        v &= (1 << bits) - 1
        if conv in 'di':
            if v >> (bits - 1):
                v -= 1 << bits
            return (spec + 'd') % v
        return (spec + ('d' if conv == 'u' else conv)) % v

    out = SPEC.sub(one, fmt)
    if next(it, None) is not None:
        raise ValueError(f'too many fields for {fmt!r}')
    return out


def decode_line(line: str, table: dict[int, str]) -> str:
    """Decode one `R,...` record (no trailing newline) into the formatted text, or return the line unchanged."""
    if not line.startswith('R,'):
        return line
    head, _, rest = line[2:].partition(',')
    if not re.fullmatch(r'[0-9a-f]{4}', head):
        return line
    fmt = table.get(int(head, 16))
    if fmt is None:
        raise ValueError(f'compact record id {head} has no format in the staged source')
    fields = rest.split(',') if ',' in line[2:] else []
    return _render(fmt, fields).rstrip('\n')


def decode_payload(payload: str, table: dict[int, str]) -> str:
    """Decode every compact record in a telemetry payload; formatted formats may span several lines (embedded \\n)."""
    out = []
    for line in payload.split('\n')[:-1] if payload.endswith('\n') else payload.split('\n'):
        out.append(decode_line(line, table))
    return '\n'.join(out) + ('\n' if payload.endswith('\n') else '')


def compiled_sources(build) -> list[Path]:
    """Source/header files the ROM was compiled from, read from the gcc .d files under <build>/build/obj (empty if none)."""
    src = (Path(build) / 'source').resolve()
    files: set[Path] = set()
    for d in sorted((Path(build) / 'build' / 'obj').glob('*.d')):
        for tok in d.read_text(errors='replace').replace('\\\n', ' ').split():
            if tok.endswith(':') or not tok.endswith(('.c', '.h')):
                continue
            path = Path(tok).resolve()
            if src in path.parents and path.is_file():
                files.add(path)
    return sorted(files)


def load_table(build) -> dict[int, str]:
    """Format table for a build directory: log literals of the files that were compiled (staged source holds unused
    variants whose formats may share an id); falls back to the whole staged tree when no .d files exist."""
    src = Path(build) / 'source'
    if not src.is_dir():
        raise FileNotFoundError(f'no staged source at {src}')
    files = compiled_sources(build)
    if not files:
        return formats_from_tree(src)
    table: dict[int, str] = {}
    for path in files:
        for rid, fmt in formats_from_tree_text(path.read_text(errors='replace')).items():
            if table.setdefault(rid, fmt) != fmt:
                raise ValueError(f'compact id {rid:04x} collides: {table[rid]!r} vs {fmt!r}')
    return table


def decode_for_build(payload: str, build) -> str:
    """Decode a payload only if it holds compact records; plain (debug) payloads are returned untouched."""
    if not re.search(r'^R,[0-9a-f]{4}(,|$)', payload, re.M):
        return payload
    return decode_payload(payload, load_table(build))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: t64_compact_log.py BUILD_DIR TELEMETRY_TEXT  (prints the decoded payload)')
    sys.stdout.write(decode_for_build(Path(sys.argv[2]).read_text(), sys.argv[1]))
