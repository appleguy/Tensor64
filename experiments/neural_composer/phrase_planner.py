"""Seeded, deterministic hierarchical bar/phrase planner for four-voice T64S scores.

A section plan of two-bar phrases (A / A' / B / B' / C / C' / A / A') selects
variants from a small motif bank, with transposition, inversion, rhythmic
augmentation and sequencing applied per phrase. Each bar gets a chord hint;
the four voices are lead (P1), counter-line (P2), bass on chord roots (TR) and
a symbolic percussion lane (NO). Rights-clean: no external samples or corpus.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from .score import save, validate

STEPS_PER_BAR = 48
STEPS_PER_EIGHTH = 6
STEPS_PER_PHRASE = 2 * STEPS_PER_BAR
MAX_BARS = 300  # 4-byte T64S length limit in score.py (24 Hz * 600 s)
SCALE = (0, 2, 4, 5, 7, 9, 11)  # C major
CHORDS = (
    (0, 2, 4),   # I
    (5, 0, 2),   # vi
    (3, 5, 0),   # IV
    (4, 6, 1),   # V
)
# Symbolic lane-3 codes. They are deliberately outside the pitched register so
# a percussion hit can never be confused with a melody note.
PERCUSSION_CODES = (1, 2, 3)
PERCUSSION_PATTERN = ((0, 1), (12, 2), (24, 1), (36, 3))

MOTIF_A = (0, 2, 4, 2, 3, 4, 2, 0, 2, 4, 5, 4, 3, 2, 1, None)
MOTIF_B = (4, 2, 0, 2, 4, 6, 4, 2, 0, 2, 3, 2, 0, None, None, None)
MOTIF_C = (7, 6, 4, 6, 7, 9, 7, 4, 2, 4, 6, 4, 2, 0, None, None)
# Section plan in two-bar phrases. Phrase 6 reprises phrase 0 exactly so the
# tonic section returns at the boundary between the B/C middle and the close.
SECTION_PLAN = ("A", "A'", "B", "B'", "C", "C'", "A", "A'")


def _pitch(scale_degree: int, tonic: int = 60) -> int:
    octave, degree = divmod(scale_degree, len(SCALE))
    return tonic + SCALE[degree] + 12 * octave


def chord_for_bar(bar: int) -> tuple[int, int, int]:
    """Scale-degree chord hint (root, third, fifth) for a zero-based bar."""
    return CHORDS[bar % len(CHORDS)]


def section_plan(bars: int) -> tuple[str, ...]:
    """Phrase letters covering `bars` bars, tiling the eight-phrase section."""
    phrases = (bars + 1) // 2
    plan = list(SECTION_PLAN)
    while len(plan) < phrases:
        plan.extend(SECTION_PLAN)
    return tuple(plan[:phrases])


def _apply(motif, kind: str, amount: int = 0):
    if kind == "identity":
        return motif
    if kind == "transpose":
        return tuple(None if note is None else note + amount for note in motif)
    if kind == "invert":
        return tuple(None if note is None else 6 - note for note in motif)
    if kind == "augment":  # rhythmic augmentation: every onset lasts twice as long
        stretched = tuple(x for note in motif for x in (note, note))
        return stretched[:len(motif)]
    if kind == "sequence":  # keep the head, answer the tail higher
        half = len(motif) // 2
        return motif[:half] + tuple(
            None if note is None else note + amount for note in motif[half:])
    raise ValueError(f"unknown transformation: {kind}")


def _cadence(motif, degree: int):
    return motif[:-1] + (degree,)


def _variant(letter: str, rng: random.Random):
    """Return a 16-eighth motif for a section letter; A is the exact reprise."""
    if letter == "A":
        return MOTIF_A
    if letter == "A'":
        return _cadence(_apply(MOTIF_A, "transpose", 1), 0)
    if letter == "B":
        kind, amount = rng.choice(
            (("identity", 0), ("invert", 0), ("sequence", 2)))
        return _apply(MOTIF_B, kind, amount)
    if letter == "B'":
        kind, amount = rng.choice(
            (("transpose", 1), ("invert", 0), ("augment", 0)))
        return _cadence(_apply(MOTIF_B, kind, amount), 0)
    if letter == "C":
        kind, amount = rng.choice(
            (("identity", 0), ("invert", 0), ("transpose", -2)))
        return _apply(MOTIF_C, kind, amount)
    if letter == "C'":
        kind, amount = rng.choice(
            (("sequence", 3), ("invert", 0), ("transpose", 2)))
        return _cadence(_apply(MOTIF_C, kind, amount), 2)
    raise ValueError(f"unknown section letter: {letter}")


def _write(rows, start: int, frames: int, voice: int, value: int) -> None:
    end = min(start + frames, len(rows))
    for frame in range(start, end):
        rows[frame][voice] = value


def build_score(seed: int = 0, bars: int = 16) -> list[tuple[int, int, int, int]]:
    """Build a seeded, deterministic four-voice score of `bars` bars."""
    if not 1 <= bars <= MAX_BARS:
        raise ValueError("bars must be between 1 and 300")
    rng = random.Random(seed)
    plan = section_plan(bars)
    rows = [[0, 0, 0, 0] for _ in range(bars * STEPS_PER_BAR)]

    # Lead: section plan -> seeded motif variant -> one-eighth articulation gaps.
    for index, letter in enumerate(plan):
        phrase_start = index * STEPS_PER_PHRASE
        for step, degree in enumerate(_variant(letter, rng)):
            if degree is None:
                continue
            start = phrase_start + step * STEPS_PER_EIGHTH
            if start >= len(rows):
                break
            _write(rows, start, STEPS_PER_EIGHTH - 1, 0,
                   _pitch(degree, tonic=60))

    for bar in range(bars):
        start = bar * STEPS_PER_BAR
        root, third, fifth = chord_for_bar(bar)
        # Bass (TR): two chord-root pulses per bar.
        bass = _pitch(root, tonic=36)
        _write(rows, start, 18, 2, bass)
        _write(rows, start + 24, 18, 2, bass)
        # Counter-line (P2): arpeggiated chord tones on eighth-note offbeats.
        for beat in range(4):
            degree = third if beat % 2 == 0 else fifth
            _write(rows, start + beat * STEPS_PER_EIGHTH,
                   STEPS_PER_EIGHTH - 1, 1, _pitch(degree, tonic=60))
        # Percussion (NO): symbolic downbeat/backbeat codes, never pitched.
        for offset, code in PERCUSSION_PATTERN:
            _write(rows, start + offset, 2, 3, code)

    result = [tuple(row) for row in rows]
    validate(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bars", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True,
                        help="output T64S score path")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, build_score(seed=args.seed, bars=args.bars))
    print(f"wrote deterministic {args.bars}-bar rights-clean T64S score: "
          f"{args.out}")


if __name__ == "__main__":
    main()
