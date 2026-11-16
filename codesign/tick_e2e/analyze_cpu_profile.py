#!/usr/bin/env python3
"""Map a T64_CPU_PROFILE PC histogram TSV to ELF function symbols.

Reads a TSV emitted by ares (`T64_CPU_PROFILE=<path>`), resolves each sampled
MIPS PC against an ELF symbol table (`mips64-elf-nm -n --defined-only -S`),
and reports per-function cycles, share, and milliseconds at 93.75 MHz CPU clock
(note: CP0 Count ticks at 46.875 MHz, half the 93.75 MHz pipeline clock).
"""
from __future__ import annotations

import argparse
import bisect
import collections
import dataclasses
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable

DEFAULT_NM = "/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-nm"
DEFAULT_CLOCK_HZ = 93_750_000
TEXT_TYPES = {"t", "T", "w", "W"}
BOUNDARY_NAMES = {"__text_start", "__text_end", "_etext", "__intvectors_end"}
NM_RE = re.compile(
    r"^([0-9a-fA-F]+)(?:\s+([0-9a-fA-F]+))?\s+([A-Za-z])\s+(\S+)$"
)


@dataclasses.dataclass(frozen=True)
class ElfSymbol:
    addr: int
    size: int | None
    sym_type: str
    name: str


@dataclasses.dataclass(frozen=True)
class CpuProfile:
    total_cpu_cycles: int
    sample_period_cycles: int
    total_samples: int
    clock_hz: int
    rows: list[tuple[int, int, int]]


def parse_cpu_profile(path: Path) -> CpuProfile:
    """Parse a T64_CPU_PROFILE TSV file."""
    meta: dict[str, int] = {}
    rows: list[tuple[int, int, int]] = []
    saw_header = False
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                parts = line[1:].strip().split("\t")
                if len(parts) == 2:
                    meta[parts[0].strip()] = int(parts[1].strip())
                continue
            if not saw_header and line.startswith("pc\t"):
                saw_header = True
                continue
            cols = line.split("\t")
            if len(cols) < 2:
                continue
            pc = int(cols[0], 16)
            samples = int(cols[1])
            est_cycles = (
                int(cols[2])
                if len(cols) >= 3
                else samples * meta.get("sample_period_cycles", 1009)
            )
            rows.append((pc, samples, est_cycles))
    total_samples = meta.get("total_samples", sum(r[1] for r in rows))
    sample_period = meta.get("sample_period_cycles", 1009)
    total_cycles = meta.get("total_cpu_cycles", total_samples * sample_period)
    clock_hz = meta.get("clock_hz", DEFAULT_CLOCK_HZ)
    return CpuProfile(
        total_cpu_cycles=total_cycles,
        sample_period_cycles=sample_period,
        total_samples=total_samples,
        clock_hz=clock_hz,
        rows=rows,
    )


def parse_nm_output(lines: Iterable[str]) -> tuple[list[ElfSymbol], int | None]:
    """Parse `nm -n --defined-only -S` lines into sorted text symbols and text_end."""
    raw_syms: list[ElfSymbol] = []
    text_end: int | None = None
    for line in lines:
        m = NM_RE.match(line.strip())
        if not m:
            continue
        addr_s, size_s, sym_type, name = m.groups()
        if sym_type not in TEXT_TYPES:
            continue
        addr = int(addr_s, 16) & 0xFFFFFFFF
        size = int(size_s, 16) if size_s is not None else None
        if name in {"__text_end", "_etext"}:
            text_end = addr if text_end is None else max(text_end, addr)
        raw_syms.append(ElfSymbol(addr=addr, size=size, sym_type=sym_type, name=name))

    # Drop boundary markers when real code symbols exist; keep unique addresses
    # preferring sized symbols and non-boundary names.
    by_addr: dict[int, ElfSymbol] = {}
    for sym in raw_syms:
        if sym.name in BOUNDARY_NAMES or (sym.name.endswith("_end") and sym.size is None):
            continue
        prev = by_addr.get(sym.addr)
        if prev is None:
            by_addr[sym.addr] = sym
            continue
        prev_score = (prev.size is not None, not prev.name.startswith("_"))
        new_score = (sym.size is not None, not sym.name.startswith("_"))
        if new_score > prev_score:
            by_addr[sym.addr] = sym

    syms = sorted(by_addr.values(), key=lambda s: s.addr)
    return syms, text_end


def load_elf_symbols(elf_path: Path, nm_bin: str = DEFAULT_NM) -> tuple[list[ElfSymbol], int | None]:
    """Invoke `nm -n --defined-only -S` on `elf_path` and parse text symbols."""
    nm = nm_bin if os.path.exists(nm_bin) else "mips64-elf-nm"
    out = subprocess.check_output(
        [nm, "-n", "--defined-only", "-S", str(elf_path)],
        text=True,
    )
    return parse_nm_output(out.splitlines())


class SymbolResolver:
    """Resolve 64-bit or 32-bit N64 CPU PCs against parsed ELF text symbols."""

    def __init__(self, syms: list[ElfSymbol], text_end: int | None) -> None:
        self.syms = syms
        self.addrs = [s.addr for s in syms]
        self.text_start = self.addrs[0] if self.addrs else 0
        self.text_end = text_end

    def resolve(self, pc: int) -> tuple[str, int | None]:
        """Return (symbol_name, symbol_addr_or_None) for a sampled PC."""
        pc32 = pc & 0xFFFFFFFF
        if 0xBFC0_0000 <= pc32 < 0xBFC0_0800:
            return ("<pif_boot_rom>", None)
        if 0xA400_0000 <= pc32 < 0xA400_1000:
            return ("<ipl3_dmem_boot>", None)
        if 0xA400_1000 <= pc32 < 0xA400_2000:
            return ("<rsp_imem_alias>", None)

        lookup = pc32
        if 0xA000_0000 <= pc32 < 0xC000_0000:
            lookup = 0x8000_0000 | (pc32 & 0x1FFF_FFFF)

        if not self.addrs or lookup < self.text_start:
            return ("<before_text>", None)
        if self.text_end is not None and lookup >= self.text_end:
            return ("<after_text>", None)

        idx = bisect.bisect_right(self.addrs, lookup) - 1
        if idx < 0:
            return ("<unmapped>", None)
        sym = self.syms[idx]
        if sym.size is not None and sym.size > 0 and lookup >= sym.addr + sym.size:
            return (f"<gap_after:{sym.name}>", None)
        return (sym.name, sym.addr)


def aggregate_profile(
    profile: CpuProfile,
    resolver: SymbolResolver,
    tokens: float | None = None,
) -> dict:
    """Aggregate sampled PCs into a per-function summary dictionary."""
    counts: collections.Counter[tuple[str, int | None]] = collections.Counter()
    cycles_by_fn: collections.Counter[tuple[str, int | None]] = collections.Counter()
    for pc, samples, est_cycles in profile.rows:
        key = resolver.resolve(pc)
        counts[key] += samples
        cycles_by_fn[key] += est_cycles

    denom_samples = profile.total_samples or sum(counts.values())
    clock_hz = profile.clock_hz or DEFAULT_CLOCK_HZ
    # Scale sampled cycles to total_cpu_cycles when both are present, while also
    # preserving raw est_cycles = samples * sample_period_cycles.
    est_total_cycles = denom_samples * profile.sample_period_cycles
    scale = (
        profile.total_cpu_cycles / est_total_cycles
        if est_total_cycles > 0 and profile.total_cpu_cycles > 0
        else 1.0
    )

    entries = []
    for (name, addr), samples in sorted(
        counts.items(), key=lambda kv: (-kv[1], kv[0][0])
    ):
        raw_cycles = cycles_by_fn[(name, addr)]
        scaled_cycles = raw_cycles * scale
        share = (samples / denom_samples) if denom_samples else 0.0
        ms = scaled_cycles / clock_hz * 1000.0
        row = {
            "function": name,
            "addr": f"0x{addr:08x}" if addr is not None else "-",
            "samples": samples,
            "est_cycles": raw_cycles,
            "cycles": round(scaled_cycles),
            "share": share,
            "ms": ms,
        }
        if tokens and tokens > 0:
            row["cycles_per_token"] = scaled_cycles / tokens
            row["ms_per_token"] = ms / tokens
        entries.append(row)

    total_ms = (
        profile.total_cpu_cycles / clock_hz * 1000.0
        if profile.total_cpu_cycles > 0
        else sum(e["ms"] for e in entries)
    )
    return {
        "total_cpu_cycles": profile.total_cpu_cycles,
        "sample_period_cycles": profile.sample_period_cycles,
        "total_samples": denom_samples,
        "clock_hz": clock_hz,
        "total_ms": total_ms,
        "tokens": tokens,
        "ms_per_token": (total_ms / tokens) if tokens and tokens > 0 else None,
        "functions": entries,
    }


def format_report(summary: dict, top: int = 40, markdown: bool = False) -> str:
    """Format an aggregated CPU profile summary as text or Markdown."""
    lines = [
        f"CPU clock: {summary['clock_hz']:,} Hz | "
        f"Total CPU cycles: {summary['total_cpu_cycles']:,} "
        f"({summary['total_ms']:.3f} ms) | "
        f"Samples: {summary['total_samples']:,} "
        f"(period={summary['sample_period_cycles']} cycles)"
    ]
    if summary.get("tokens"):
        lines.append(
            f"Normalized over {summary['tokens']:g} tokens: "
            f"{summary['ms_per_token']:.3f} ms/token"
        )
    lines.append("")

    has_tok = summary.get("tokens") is not None and summary["tokens"] > 0
    if markdown:
        hdr = "| Function | Addr | Samples | Cycles | Share | ms |"
        sep = "|---|---|---:|---:|---:|---:|"
        if has_tok:
            hdr += " ms/tok |"
            sep += "---:|"
        lines.extend([hdr, sep])
        for row in summary["functions"][:top]:
            base = (
                f"| `{row['function']}` | `{row['addr']}` | {row['samples']:,} | "
                f"{row['cycles']:,} | {row['share']*100:.2f}% | {row['ms']:.3f} |"
            )
            if has_tok:
                base += f" {row['ms_per_token']:.3f} |"
            lines.append(base)
    else:
        hdr = f"{'Function':36s} {'Addr':10s} {'Samples':>9s} {'Cycles':>14s} {'Share':>7s} {'ms':>10s}"
        if has_tok:
            hdr += f" {'ms/tok':>9s}"
        lines.append(hdr)
        for row in summary["functions"][:top]:
            base = (
                f"{row['function'][:36]:36s} {row['addr']:10s} {row['samples']:9,} "
                f"{row['cycles']:14,} {row['share']*100:6.2f}% {row['ms']:10.3f}"
            )
            if has_tok:
                base += f" {row['ms_per_token']:9.3f}"
            lines.append(base)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile_tsv", type=Path, help="T64_CPU_PROFILE TSV output")
    ap.add_argument("--elf", required=True, type=Path, help="Guest ELF with symbols")
    ap.add_argument("--nm", default=DEFAULT_NM, help="Path to mips64-elf-nm")
    ap.add_argument("--top", type=int, default=40, help="Show top N functions")
    ap.add_argument("--tokens", type=float, default=None, help="Divide totals by N steps/tokens")
    ap.add_argument("--md", action="store_true", help="Output Markdown table")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON summary path")
    args = ap.parse_args(argv)

    profile = parse_cpu_profile(args.profile_tsv)
    syms, text_end = load_elf_symbols(args.elf, nm_bin=args.nm)
    resolver = SymbolResolver(syms, text_end)
    summary = aggregate_profile(profile, resolver, tokens=args.tokens)
    if args.json is not None:
        args.json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(format_report(summary, top=args.top, markdown=args.md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
