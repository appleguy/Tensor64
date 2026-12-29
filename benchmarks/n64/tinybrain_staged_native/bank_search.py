"""Find analytical linker layouts inside explicitly supplied static windows."""

from dataclasses import dataclass
from itertools import product
from typing import Protocol


Span = tuple[int, int]


class Geometry(Protocol):
    base: int
    banks: int
    bank_bytes: int


@dataclass(frozen=True)
class Symbol:
    name: str
    span: Span
    section: str


@dataclass(frozen=True)
class Block:
    name: str
    source: Span
    windows: tuple[Span, ...]
    # Preserve internal offsets and alignment when translating the whole block.
    shift_alignment: int


@dataclass(frozen=True)
class Landing:
    symbol: str
    owner: str
    size: int
    alignment: int
    guard_before: int = 0
    guard_after: int = 0
    banks: frozenset[int] | None = None


@dataclass(frozen=True)
class Layout:
    blocks: dict[str, Span]
    symbols: tuple[Symbol, ...]
    landings: tuple[Span, ...]
    banks: tuple[int, ...]


def read_nm(text):
    """Keep sized symbols, including duplicate local names and nested aliases."""
    symbols = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 4:
            address, size, section, name = fields
            start, extent = int(address, 16), int(size, 16)
            if extent:
                symbols.append(Symbol(name, (start, start + extent), section))
    return tuple(symbols)


def symbol_span(symbols, name):
    matches = [symbol.span for symbol in symbols if symbol.name == name]
    if len(matches) != 1:
        raise ValueError(f"expected one sized symbol named {name}")
    return matches[0]


def _contains(outer, inner):
    return outer[0] <= inner[0] < inner[1] <= outer[1]


def _overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def _translate(span, displacement):
    return span[0] + displacement, span[1] + displacement


def _single_bank(geometry, span):
    bank = (span[0] - geometry.base) // geometry.bank_bytes
    if (0 <= bank < geometry.banks and span[0] < span[1] <=
            geometry.base + (bank + 1) * geometry.bank_bytes):
        return bank
    return None


def _starts(block, fixed):
    lo, hi = block.source
    for start, end in block.windows:
        first = start + (lo - start) % block.shift_alignment
        for candidate in range(first, end - (hi - lo) + 1, block.shift_alignment):
            span = _translate(block.source, candidate - lo)
            if not any(_overlap(span, occupied) for occupied in fixed):
                yield candidate


def find_layout(symbols, blocks, landings, geometry, *, static, reserved=(),
                separate=None):
    """Return the smallest sum of block displacements among declared placements.

    ``static`` is a caller-approved half-open relocation bound. All sized
    symbols outside the listed blocks stay at linked addresses. A block moves
    all its BSS members, contained aliases and internal gaps together. With
    ``separate`` set, the two landings must occupy different (True) or equal
    (False) banks. None permits either. A None result means this finite set of
    linker constraints is infeasible. It does not authorize any window.
    """
    symbols, blocks, landings = tuple(symbols), tuple(blocks), tuple(landings)
    if geometry.banks <= 0 or geometry.bank_bytes <= 0:
        raise ValueError("invalid bank geometry")
    ram = (geometry.base, geometry.base + geometry.banks * geometry.bank_bytes)
    if not _contains(ram, static) or separate is not None and len(landings) != 2:
        raise ValueError("invalid static bound or bank comparison")
    if len({block.name for block in blocks}) != len(blocks):
        raise ValueError("duplicate block name")
    for index, block in enumerate(blocks):
        if (block.shift_alignment <= 0 or not _contains(static, block.source)
                or any(not _contains(static, span) for span in block.windows)
                or any(_overlap(block.source, b.source) for b in blocks[:index])):
            raise ValueError(f"invalid relocation block {block.name}")

    def membership(symbol):
        for index, block in enumerate(blocks):
            if _overlap(block.source, symbol.span):
                if symbol.section not in "bB" or not _contains(block.source, symbol.span):
                    raise ValueError(f"block {block.name} cuts or moves non-BSS symbol {symbol.name}")
                return index
        return None

    memberships = tuple(membership(symbol) for symbol in symbols)
    fixed = tuple(symbol.span for symbol, member in zip(symbols, memberships)
                  if member is None) + tuple(reserved)
    if any(lo >= hi for lo, hi in fixed):
        raise ValueError("invalid fixed span")
    for landing in landings:
        if min(landing.size, landing.alignment) <= 0 or min(landing.guard_before, landing.guard_after) < 0:
            raise ValueError(f"invalid landing requirements for {landing.symbol}")
        symbol_span(symbols, landing.symbol)
        symbol_span(symbols, landing.owner)

    best = None
    for starts in product(*[tuple(sorted(set(_starts(block, fixed)))) for block in blocks]):
        shifts = tuple(start - block.source[0] for start, block in zip(starts, blocks))
        score = sum(map(abs, shifts)), starts
        if best is not None and score >= best[0]:
            continue
        places = tuple(_translate(block.source, shift) for block, shift in zip(blocks, shifts))
        if any(_overlap(span, other) for index, span in enumerate(places) for other in places[:index]):
            continue
        moved = tuple(Symbol(symbol.name, _translate(symbol.span, shifts[index]), symbol.section)
                      if index is not None else symbol for symbol, index in zip(symbols, memberships))
        placement = _landing_spans(moved, landings, geometry, tuple(reserved))
        if placement is None:
            continue
        payloads, banks = placement
        if separate is not None and (banks[0] != banks[1]) != separate:
            continue
        best = score, Layout({block.name: span for block, span in zip(blocks, places)}, moved, payloads, banks)
    return best[1] if best else None


def _landing_spans(symbols, landings, geometry, reserved):
    payloads, banks, guarded = [], [], []
    for landing in landings:
        start, symbol_end = symbol_span(symbols, landing.symbol)
        end = start + landing.size
        owner = symbol_span(symbols, landing.owner)
        span = start - landing.guard_before, end + landing.guard_after
        bank = _single_bank(geometry, owner)
        if (start % landing.alignment or end > symbol_end or not _contains(owner, span)
                or bank is None or landing.banks is not None and bank not in landing.banks
                or any(_overlap(span, other) for other in guarded + list(reserved))
                or any(_overlap(owner, symbol.span) for symbol in symbols
                       if symbol.name not in (landing.owner, landing.symbol))):
            return None
        payloads.append((start, end))
        banks.append(bank)
        guarded.append(span)
    return tuple(payloads), tuple(banks)
