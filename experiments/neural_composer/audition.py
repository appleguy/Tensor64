"""Deterministic planner audition over seeds and bar lengths.

Scoring uses phrase_metrics only.  The composite is the equal-weight mean of
population z-scores of six reference-free scalars, computed separately for
each bar cohort.  Every component is oriented so higher is better, therefore
coherence and novelty both count without either one dominating.  Pitch
accuracy and change timing need a held-out reference and are not part of this
planner-only audition.

The host renderer (audio.py) is a fixed four-voice synth; SYNTH_VOICES
layering exists only in the N64 ROM build, so the audition records one WAV per
selected seed at the native four voices rather than duplicating 4/16 labels.
"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from . import phrase_metrics, phrase_planner
from .audio import render_wav
from .score import RATE, save

METRIC_NAMES = (
    "pitch_class_entropy_bits",
    "onset_slot_entropy_bits",
    "multi_voice_agreement",
    "motif_recurrence",
    "novelty",
    "coherence",
)
COMPOSITE_NOTE = (
    "equal-weight mean of per-bars population z-scores; all six components "
    "oriented higher-is-better, so novelty and coherence both count"
)
PITCHED = phrase_metrics.PITCHED_VOICES


def _components(rows):
    evaluation = phrase_metrics.evaluate(rows)
    description = phrase_metrics.describe(rows)
    rhythmic = evaluation["rhythmic_diversity"]["voices"]
    novelty_coherence = evaluation["novelty_vs_coherence"]
    agreement = evaluation["multi_voice_agreement"]["agreement"]
    motif = evaluation["motif_reuse"]["overall"]["recurrence_rate"]
    return {
        "pitch_class_entropy_bits": statistics.fmean(
            voice["pitch_class_entropy_bits"] for voice in description["voices"]
            if voice["voice"] in PITCHED),
        "onset_slot_entropy_bits": statistics.fmean(
            voice["mean_onset_slot_entropy_bits"] for voice in rhythmic),
        "multi_voice_agreement": agreement if agreement is not None else 0.0,
        "motif_recurrence": motif if motif is not None else 0.0,
        "novelty": novelty_coherence["novelty"],
        "coherence": novelty_coherence["coherence"],
    }


def _zscore(values):
    mean = statistics.fmean(values)
    spread = statistics.pstdev(values)
    if spread == 0.0:
        return [0.0 for _ in values]
    return [(value - mean) / spread for value in values]


def run_audition(seeds=None, bars=(16, 32), out_dir=None, render_wavs=False):
    seeds = list(range(64)) if seeds is None else list(seeds)
    bars = list(bars)
    records = []
    for bar_count in bars:
        cohort = []
        for seed in seeds:
            rows = phrase_planner.build_score(seed=seed, bars=bar_count)
            cohort.append({"seed": seed, "bars": bar_count,
                           "components": _components(rows)})
        zs = {name: _zscore([r["components"][name] for r in cohort])
              for name in METRIC_NAMES}
        for index, record in enumerate(cohort):
            record["composite"] = statistics.fmean(
                zs[name][index] for name in METRIC_NAMES)
        records.extend(cohort)

    ranking = {}
    for bar_count in bars:
        ordered = sorted(
            (r for r in records if r["bars"] == bar_count),
            key=lambda r: (-r["composite"], r["seed"]))
        for rank, record in enumerate(ordered, 1):
            record["rank"] = rank
        ranking[str(bar_count)] = [r["seed"] for r in ordered]

    payload = {
        "metric_names": list(METRIC_NAMES),
        "composite": COMPOSITE_NOTE,
        "seeds": seeds,
        "bars": bars,
        "ranking": ranking,
        "results": sorted(records, key=lambda r: (r["bars"], r["seed"])),
        "host_synth_layering": "fixed four voices; SYNTH_VOICES is ROM-only",
        "wavs": [],
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if render_wavs and 32 in bars:
            ordered32 = [r for r in records if r["bars"] == 32]
            ordered32.sort(key=lambda r: (-r["composite"], r["seed"]))
            picks = [(f"top{rank}", r) for rank, r in enumerate(ordered32[:3], 1)]
            picks.append(("bottom1", ordered32[-1]))
            for label, record in picks:
                rows = phrase_planner.build_score(seed=record["seed"], bars=32)
                name = f"{label}_s{record['seed']:02d}_b32.wav"
                render_wav(rows, out_dir / name,
                           seconds=len(rows) / RATE)
                payload["wavs"].append(name)
        (out_dir / "audition.json").write_text(
            json.dumps(payload, sort_keys=True, indent=2) + "\n")
        lines = [
            "# Neural Composer planner audition",
            "",
            f"Composite: {COMPOSITE_NOTE}.",
            "Host synth: fixed four voices (no SYNTH_VOICES layering).",
            "",
            "| Rank | Seed | Bars | Composite | "
            + " | ".join(METRIC_NAMES) + " |",
            "| ---: | ---: | ---: | ---: | "
            + " | ".join("---:" for _ in METRIC_NAMES) + " |",
        ]
        for record in sorted(records, key=lambda r: (r["bars"], r["rank"])):
            values = " | ".join(
                f"{record['components'][name]:.6f}" for name in METRIC_NAMES)
            lines.append(
                f"| {record['rank']} | {record['seed']} | {record['bars']} | "
                f"{record['composite']:.6f} | {values} |")
        (out_dir / "ranking.md").write_text("\n".join(lines) + "\n")
    return payload


def _parse_seeds(text):
    seeds = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-", 1)
            seeds.extend(range(int(first), int(last) + 1))
        else:
            seeds.append(int(part))
    return seeds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0-63")
    parser.add_argument("--bars", default="16,32")
    parser.add_argument("--out", type=Path,
                        help="output directory; default is a stamped private dir")
    parser.add_argument("--no-wav", action="store_true")
    args = parser.parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.out or Path(
        f"/Volumes/NVM/Tensor64-Private/working/nc-audition-{stamp}")
    payload = run_audition(
        seeds=_parse_seeds(args.seeds),
        bars=[int(b) for b in args.bars.split(",")],
        out_dir=out_dir, render_wavs=not args.no_wav)
    top = payload["ranking"][str(max(payload["bars"]))][:3]
    print(f"{out_dir} top3={top} wavs={len(payload['wavs'])}")
    return payload


if __name__ == "__main__":
    main()
