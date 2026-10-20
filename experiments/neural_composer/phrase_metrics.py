"""Rights-private descriptive 8/16-bar symbolic music diagnostics.

No music quality score is synthesized from these statistics. Scores are
plain descriptive summaries against a held-out reference clip and do not
stand in for listening preference or copyrighted source clearance.
"""
from __future__ import annotations
import math
from pathlib import Path
from .score import validate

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

def compare_private(playlist:Path,validation_rows,model_score_paths):
    from .score import load
    import json
    result={"heldout_reference":describe(validation_rows[:768]),"generated":{}}
    for name,path in model_score_paths.items():
        result["generated"][name]=describe(load(path))
    playlist.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    return result
