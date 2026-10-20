"""Deterministic, sample-synthesized host reference renderer (stdlib only).

Distinct from the N64 mixer and not a claim of hardware/codec fidelity.
"""
from __future__ import annotations
import math
from pathlib import Path
import struct
import wave
from .score import RATE, validate

FREQ = [0.0] + [440.0 * 2 ** ((n - 69) / 12) for n in range(1, 128)]


def render_wav(rows, filename: Path, *, seconds=16.0, sample_rate=32000):
    validate(rows)
    if not 8000 <= sample_rate <= 48000 or not 0 < seconds <= 600:
        raise ValueError("invalid audio settings")
    nsamples = min(round(len(rows) * sample_rate / RATE), round(seconds * sample_rate))
    if nsamples <= 0:
        raise ValueError("no samples")
    filename = Path(filename)
    phase = [0.0] * 4
    prev = [0] * 4
    attack = [0] * 4
    noise = 0xACE1
    a = 0.21
    with wave.open(str(filename), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        out = bytearray()
        for i in range(nsamples):
            row = rows[(i * RATE) // sample_rate]
            l = r = 0.0
            for v, pitch in enumerate(row):
                if pitch != prev[v]:
                    phase[v] = 0.0
                    attack[v] = 0
                    prev[v] = pitch
                if pitch == 0:
                    continue
                freq = FREQ[pitch]
                phase[v] = (phase[v] + freq / sample_rate) % 1.0
                attack[v] += 1
                env = min(1.0, attack[v] / (sample_rate * 0.003))
                if v == 0:
                    s = 1.0 if phase[v] < 0.25 else -1.0
                elif v == 1:
                    s = 1.0 if phase[v] < 0.5 else -1.0
                elif v == 2:
                    s = 1.0 - 4.0 * abs(phase[v] - 0.5)
                else:
                    feedback = (noise ^ (noise >> 1)) & 1
                    noise = (noise >> 1) | (feedback << 15)
                    s = 1.0 if noise & 1 else -1.0
                vl, vr = ((0.8, 0.35), (0.35, 0.8), (0.65, 0.65), (0.48, 0.48))[v]
                l += s * env * vl
                r += s * env * vr
            out.extend(struct.pack("<hh", max(-32767, min(32767, int(l * a * 32767))),
                                   max(-32767, min(32767, int(r * a * 32767)))))
            if len(out) >= 16384:
                wav.writeframesraw(out)
                out.clear()
        if out:
            wav.writeframesraw(out)
    return nsamples
