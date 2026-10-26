"""Deterministic, rights-clean phrase planner for four-voice T64S scores.

This CPU-only prototype explores a small motif bank and section plan. It is
separate from the established S0 audio fixture until it has been auditioned.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .score import save, validate

STEPS_PER_BAR = 48
STEPS_PER_EIGHTH = 6
STEPS_PER_PHRASE = 2 * STEPS_PER_BAR
SCALE = (0, 2, 4, 5, 7, 9, 11)  # C major
CHORDS = (
    (0, 2, 4),   # I
    (5, 0, 2),   # vi
    (3, 5, 0),   # IV
    (4, 6, 1),   # V
)
MOTIF = (0, 2, 4, 2, 3, 4, 2, 0, 2, 4, 5, 4, 3, 2, 1, None)
# A / A' / B / B' / C / C' / A / A'
SECTION_PLAN = (0, 1, 2, 3, 4, 5, 0, 1)


def _pitch(scale_degree: int, tonic: int = 60) -> int:
    octave, degree = divmod(scale_degree, len(SCALE))
    return tonic + SCALE[degree] + 12 * octave


def _motif_variant(variant: int) -> tuple[int | None, ...]:
    if variant == 0:
        return MOTIF
    if variant == 1:  # answer the theme a scale step higher, with a new cadence
        return tuple(None if note is None else note + 1 for note in MOTIF[:-1]) + (0,)
    if variant == 2:  # invert the opening contour around scale degree three
        return tuple(None if note is None else 6 - note for note in MOTIF)
    if variant == 3:
        return tuple(None if note is None else 7 - note for note in MOTIF[:-1]) + (2,)
    if variant == 4:  # lower-register bridge
        return tuple(None if note is None else note - 2 for note in MOTIF)
    if variant == 5:
        return tuple(None if note is None else 5 - note for note in MOTIF[:-1]) + (0,)
    raise ValueError(f"unknown motif variant: {variant}")


def build_score() -> list[tuple[int, int, int, int]]:
    """Build a 16-bar C-major score with an A/A'/B/C plan and A reprise."""
    rows = [[0, 0, 0, 0] for _ in range(16 * STEPS_PER_BAR)]
    for phrase, variant in enumerate(SECTION_PLAN):
        phrase_start = phrase * STEPS_PER_PHRASE
        for index, degree in enumerate(_motif_variant(variant)):
            if degree is None:
                continue
            start = phrase_start + index * STEPS_PER_EIGHTH
            pitch = _pitch(degree)
            # A one-frame articulation gap makes the eighth-note pulse clear.
            for frame in range(start, start + STEPS_PER_EIGHTH - 1):
                rows[frame][0] = pitch

    for bar in range(16):
        start = bar * STEPS_PER_BAR
        root, third, fifth = CHORDS[bar % len(CHORDS)]
        bass = _pitch(root, tonic=36)
        harmony_a = _pitch(third, tonic=60)
        harmony_b = _pitch(fifth, tonic=60)
        # Two separated bass pulses and two half-bar chord tones.
        for frame in range(start, start + 18):
            rows[frame][1] = bass
        for frame in range(start + 24, start + 42):
            rows[frame][1] = bass
        for frame in range(start, start + 20):
            rows[frame][2] = harmony_a
        for frame in range(start + 24, start + 44):
            rows[frame][2] = harmony_b
        # Distinct downbeat/backbeat noise codes; no external samples are used.
        for offset, code in ((0, 40), (12, 46), (24, 40), (36, 46)):
            rows[start + offset][3] = code
            rows[start + offset + 1][3] = code

    result = [tuple(row) for row in rows]
    validate(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_score", type=Path, help="output T64S score path")
    args = parser.parse_args()
    args.out_score.parent.mkdir(parents=True, exist_ok=True)
    save(args.out_score, build_score())
    print(f"wrote deterministic 16-bar rights-clean T64S score: {args.out_score}")


if __name__ == "__main__":
    main()
