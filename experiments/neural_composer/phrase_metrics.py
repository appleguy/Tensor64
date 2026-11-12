"""Rights-private descriptive 8/16-bar symbolic music diagnostics.

No music quality score is synthesized from these statistics. Scores are
plain descriptive summaries against a held-out reference clip and do not
stand in for listening preference or copyrighted source clearance.
"""
from __future__ import annotations
import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from .score import validate

STEPS_PER_BAR = 48
PITCHED_VOICES = (0, 1, 2)  # NO is a symbolic percussion code.
CONSONANT_INTERVAL_CLASSES = (0, 3, 4, 5)


def _is_onset(rows, t, voice):
    pitch = rows[t][voice]
    return pitch > 0 and (t == 0 or rows[t - 1][voice] != pitch)


def _entropy(counts):
    total = sum(counts)
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counts if c)


def _bar_onset_patterns(rows, voice):
    bars = (len(rows) + STEPS_PER_BAR - 1) // STEPS_PER_BAR
    patterns = []
    for bar in range(bars):
        start = bar * STEPS_PER_BAR
        patterns.append(tuple(
            1 if start + i < len(rows) and _is_onset(rows, start + i, voice)
            else 0
            for i in range(STEPS_PER_BAR)))
    return patterns


def describe(rows):
    validate(rows)
    n=len(rows)
    if n<48:
        raise ValueError("need at least one 120-bpm bar at 24Hz")
    voices=[]
    for v in range(4):
        pitches=[r[v] for r in rows]
        events=[pitches[t] for t in range(n) if t==0 or pitches[t]!=pitches[t-1]]
        nonzero=[x for x in events if x>0]
        intervals=[abs(b-a) for a,b in zip(nonzero,nonzero[1:])]
        onsets=[t for t in range(1,n) if pitches[t]!=pitches[t-1] and pitches[t]>0]
        # At 120 BPM a bar is 48 x 24-Hz score frames.
        bar_counts=[sum(a<=t<min(n,a+48) for t in onsets)
                    for a in range(0,n,48)]
        pitch_classes=[p%12 for p in nonzero]
        histogram=[pitch_classes.count(k) for k in range(12)]
        total=sum(histogram)
        entropy=-sum((k/total)*math.log2(k/total)
                     for k in histogram if k>0) if total else 0.0
        repeat_by_bar={}
        # Compare 1-bar onset signatures at exact 2/4-bar shifts.
        for shift in (2,4):
            if n >= 48*(shift+1):
                changes=[int(t>0 and pitches[t]!=pitches[t-1])
                         for t in range(n)]
                matches=0
                compared=0
                for t in range(shift*48,n):
                    compared+=1
                    matches+=(changes[t]==changes[t-shift*48])
                # Rate is dominated by silence/holds; also report
                # change-on-change recall with meaningful denominator.
                reference_changes=sum(changes[t-shift*48]
                                      for t in range(shift*48,n))
                coincident=sum(changes[t] and changes[t-shift*48]
                               for t in range(shift*48,n))
                repeat_by_bar[str(shift)]={
                    "onset_agreement":matches/compared,
                    "onset_repeat_recall":coincident/reference_changes
                                          if reference_changes else None
                }
        voices.append({
            "voice":v,
            "active_frame_fraction":sum(p>0 for p in pitches)/n,
            "changed_note_events":len(nonzero),
            "events_per_bar":len(nonzero)/(n/48),
            "max_note_gap_semitones":max(intervals,default=0),
            "mean_note_gap_semitones":sum(intervals)/len(intervals)
                                        if intervals else 0.0,
            "pitch_class_entropy_bits":entropy,
            "bar_onset_counts":bar_counts,
            "onset_recurrence":repeat_by_bar,
        })
    return {
        "frames":n,
        "voices":voices,
        "cohort_assumption":"120 BPM / 24 Hz, 48 score frames per bar",
        "claim_limit":"Descriptive only; not a listener preference rating",
    }


def pitch_accuracy_on_changes(reference, candidate):
    """Pitch accuracy at reference note changes; holds are not counted."""
    validate(reference)
    validate(candidate)
    if len(reference) != len(candidate):
        raise ValueError("reference and candidate must have equal length")
    voices = []
    total_correct = total_considered = 0
    for voice in PITCHED_VOICES:
        correct = considered = 0
        for t in range(len(reference)):
            if _is_onset(reference, t, voice):
                considered += 1
                correct += candidate[t][voice] == reference[t][voice]
        voices.append({
            "voice": voice,
            "considered_changes": considered,
            "correct": correct,
            "accuracy": correct / considered if considered else None,
        })
        total_correct += correct
        total_considered += considered
    return {
        "conditioned_on": "reference note changes (holds ignored)",
        "voices": voices,
        "considered_changes": total_considered,
        "correct": total_correct,
        "overall_accuracy": (total_correct / total_considered
                             if total_considered else None),
    }


def _match_onsets(reference_onsets, candidate_onsets, tolerance):
    used = set()
    errors = []
    for ref in reference_onsets:
        best = None
        for index, cand in enumerate(candidate_onsets):
            if index in used:
                continue
            distance = abs(cand - ref)
            if distance <= tolerance and (best is None or distance < best[0]):
                best = (distance, index)
        if best is not None:
            used.add(best[1])
            errors.append(best[0])
    precision = (len(used) / len(candidate_onsets)
                 if candidate_onsets else None)
    recall = (len(used) / len(reference_onsets)
              if reference_onsets else None)
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None
          and precision + recall else None)
    return {
        "matched": len(used),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_abs_error_steps": (sum(errors) / len(errors)
                                 if errors else None),
    }, len(used), len(candidate_onsets), len(reference_onsets), errors


def change_timing_calibration(reference, candidate, tolerance=2):
    """Match note onsets within `tolerance` score frames and report errors."""
    validate(reference)
    validate(candidate)
    if len(reference) != len(candidate):
        raise ValueError("reference and candidate must have equal length")
    voices = []
    totals = {"matched": 0, "candidates": 0, "references": 0}
    all_errors = []
    for voice in PITCHED_VOICES:
        ref_onsets = [t for t in range(len(reference))
                      if _is_onset(reference, t, voice)]
        cand_onsets = [t for t in range(len(candidate))
                       if _is_onset(candidate, t, voice)]
        result, matched, cand_count, ref_count, errors = _match_onsets(
            ref_onsets, cand_onsets, tolerance)
        result["voice"] = voice
        result["reference_onsets"] = ref_count
        result["candidate_onsets"] = cand_count
        voices.append(result)
        totals["matched"] += matched
        totals["candidates"] += cand_count
        totals["references"] += ref_count
        all_errors.extend(errors)
    matched = totals["matched"]
    precision = matched / totals["candidates"] if totals["candidates"] else None
    recall = matched / totals["references"] if totals["references"] else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None
          and precision + recall else None)
    return {
        "tolerance_steps": tolerance,
        "voices": voices,
        "matched": matched,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_abs_error_steps": (sum(all_errors) / len(all_errors)
                                 if all_errors else None),
    }


def rhythmic_diversity(rows):
    """Onset-pattern diversity per bar for every voice."""
    validate(rows)
    voices = []
    for voice in range(4):
        patterns = _bar_onset_patterns(rows, voice)
        counts = Counter(patterns)
        slot_entropy = []
        for slot in range(STEPS_PER_BAR):
            p = sum(pattern[slot] for pattern in patterns) / len(patterns)
            if p in (0.0, 1.0):
                slot_entropy.append(0.0)
            else:
                slot_entropy.append(-(p * math.log2(p)
                                      + (1 - p) * math.log2(1 - p)))
        voices.append({
            "voice": voice,
            "bars": len(patterns),
            "distinct_bar_patterns": len(counts),
            "bar_pattern_entropy_bits": _entropy(counts.values()),
            "mean_onset_slot_entropy_bits": (
                sum(slot_entropy) / len(slot_entropy)),
        })
    return {"bars": (len(rows) + STEPS_PER_BAR - 1) // STEPS_PER_BAR,
            "voices": voices}


def multi_voice_agreement(rows, hint=None):
    """Consonance of simultaneous pitched notes and optional scale/chord hint."""
    validate(rows)
    hint_pcs = sorted({int(x) % 12 for x in hint}) if hint is not None else None
    frames_all = frames_compared = pairs = consonant = 0
    notes_in_hint = notes_checked = 0
    for row in rows:
        notes = [row[v] for v in PITCHED_VOICES if row[v] > 0]
        frames_all += 1
        if len(notes) < 2:
            continue
        frames_compared += 1
        for a, b in itertools.combinations(notes, 2):
            interval = abs(a - b) % 12
            interval = min(interval, 12 - interval)
            pairs += 1
            consonant += interval in CONSONANT_INTERVAL_CLASSES
        if hint_pcs is not None:
            for note in notes:
                notes_checked += 1
                notes_in_hint += note % 12 in hint_pcs
    return {
        "frames": frames_all,
        "frames_with_two_or_more_pitched_voices": frames_compared,
        "pairs": pairs,
        "consonant_pairs": consonant,
        "agreement": consonant / pairs if pairs else None,
        "consonant_interval_classes": list(CONSONANT_INTERVAL_CLASSES),
        "hint": hint_pcs,
        "hint_pitch_class_fraction": (notes_in_hint / notes_checked
                                      if notes_checked else None),
    }


def _bar_note_tokens(rows, voice):
    bars = (len(rows) + STEPS_PER_BAR - 1) // STEPS_PER_BAR
    tokens = []
    for bar in range(bars):
        start = bar * STEPS_PER_BAR
        end = min(start + STEPS_PER_BAR, len(rows))
        tokens.append([(rows[t][voice], t - start)
                       for t in range(start, end)
                       if _is_onset(rows, t, voice)])
    return tokens


def long_horizon_motif_reuse(rows, n=3):
    """Repeated or transposed n-gram recurrence across distinct bars."""
    if n < 1:
        raise ValueError("n must be positive")
    validate(rows)
    voices = []
    overall_total = overall_reused = 0
    overall_seen = {}
    for voice in PITCHED_VOICES:
        by_bar = _bar_note_tokens(rows, voice)
        seen = {}
        total = 0
        for bar, tokens in enumerate(by_bar):
            for index in range(len(tokens) - n + 1):
                seq = tokens[index:index + n]
                base_pitch, base_onset = seq[0]
                key = tuple((pitch - base_pitch, onset - base_onset)
                            for pitch, onset in seq)
                seen.setdefault(key, set()).add(bar)
                total += 1
        reused = sum(1 for bars in seen.values() if len(bars) >= 2)
        voices.append({
            "voice": voice,
            "n": n,
            "ngrams": total,
            "distinct_ngrams": len(seen),
            "reused_ngrams": reused,
            "recurrence_rate": reused / len(seen) if seen else None,
        })
        overall_total += total
        overall_reused += reused
        for key, bars in seen.items():
            overall_seen.setdefault((voice, key), set()).update(bars)
    return {
        "n": n,
        "voices": voices,
        "overall": {
            "ngrams": overall_total,
            "distinct_ngrams": len(overall_seen),
            "reused_ngrams": overall_reused,
            "recurrence_rate": (overall_reused / len(overall_seen)
                                if overall_seen else None),
        },
    }


def _pitch_class_histogram(rows):
    counts = [0] * 12
    total = 0
    for row in rows:
        for voice in PITCHED_VOICES:
            if row[voice] > 0:
                counts[row[voice] % 12] += 1
                total += 1
    return [c / total for c in counts] if total else [0.0] * 12


def novelty_vs_coherence(rows, prompt=None, n=3):
    """Distance to a prompt versus internal bar/motif self-similarity."""
    validate(rows)
    if prompt is None:
        prompt = rows[:STEPS_PER_BAR]
    else:
        validate(prompt)
    candidate_hist = _pitch_class_histogram(rows)
    prompt_hist = _pitch_class_histogram(prompt)
    distance = 0.5 * sum(abs(a - b)
                         for a, b in zip(candidate_hist, prompt_hist))
    bars = (len(rows) + STEPS_PER_BAR - 1) // STEPS_PER_BAR
    patterns = []
    for bar in range(bars):
        pattern = []
        for voice in range(4):
            for slot in range(STEPS_PER_BAR):
                t = bar * STEPS_PER_BAR + slot
                pattern.append(1 if t < len(rows) and _is_onset(rows, t, voice)
                               else 0)
        patterns.append(tuple(pattern))
    counts = Counter(patterns)
    recurring_bars = sum(c for c in counts.values() if c >= 2)
    bar_recurrence = recurring_bars / bars if bars else 0.0
    motif_rate = long_horizon_motif_reuse(rows, n)["overall"]["recurrence_rate"]
    coherence = (bar_recurrence if motif_rate is None
                 else 0.5 * (bar_recurrence + motif_rate))
    return {
        "prompt_frames": len(prompt),
        "prompt_distance": distance,
        "novelty": distance,
        "bar_pattern_recurrence": bar_recurrence,
        "motif_recurrence": motif_rate,
        "self_similarity": coherence,
        "coherence": coherence,
        "novelty_x_coherence": distance * coherence,
    }


def evaluate(rows, reference=None, prompt=None, hint=None):
    result = {
        "frames": len(rows),
        "bars": (len(rows) + STEPS_PER_BAR - 1) // STEPS_PER_BAR,
        "claim_limit": "Descriptive only; not a listener preference rating",
        "pitch_accuracy": (pitch_accuracy_on_changes(reference, rows)
                           if reference is not None else None),
        "change_timing": (change_timing_calibration(reference, rows)
                          if reference is not None else None),
        "rhythmic_diversity": rhythmic_diversity(rows),
        "multi_voice_agreement": multi_voice_agreement(rows, hint),
        "motif_reuse": long_horizon_motif_reuse(rows),
        "novelty_vs_coherence": novelty_vs_coherence(rows, prompt),
    }
    return result


def compare_private(playlist:Path,validation_rows,model_score_paths):
    from .score import load
    import json
    result={"heldout_reference":describe(validation_rows[:768]),"generated":{}}
    for name,path in model_score_paths.items():
        result["generated"][name]=describe(load(path))
    playlist.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--reference", type=Path,
                        help="optional reference T64S for accuracy/timing")
    parser.add_argument("--prompt", type=Path,
                        help="optional prompt T64S for novelty distance")
    parser.add_argument("--hint", default=None,
                        help="comma-separated pitch classes 0-11")
    args = parser.parse_args(argv)
    from .score import load
    rows = load(args.score)
    reference = load(args.reference) if args.reference else None
    prompt = load(args.prompt) if args.prompt else None
    hint = ([int(x) % 12 for x in args.hint.split(",")]
            if args.hint else None)
    result = evaluate(rows, reference=reference, prompt=prompt, hint=hint)
    if args.json:
        print(json.dumps(result, sort_keys=True, indent=2))
    else:
        print(f"frames={result['frames']} bars={result['bars']} "
              f"agreement={result['multi_voice_agreement']['agreement']} "
              f"motif_recurrence={result['motif_reuse']['overall']['recurrence_rate']}")


if __name__ == "__main__":
    main()
