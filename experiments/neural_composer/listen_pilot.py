"""Matched private audio listening kit, no copyrighted bytes in Git.

Sample identities A/B/C are deterministic SHA-order aliases, not a claim of
human preference or physical N64 audio quality.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from . import baseline,event_baseline,neural_events,audio,score
from .cohort import _first,_windows


def diagnostics(rows):
    changes=0
    for old,new in zip(rows,rows[1:]):
        changes+=sum(int(a!=b) for a,b in zip(old,new))
    # Two-bar (at 120 BPM) exact repetition is a coarse diagnostic.
    phrase=96
    repeats=sum(rows[i:i+phrase]==rows[i+phrase:i+2*phrase]
                for i in range(0,len(rows)-2*phrase+1,phrase))
    pitches=len({note for row in rows for note in row if note})
    return {
        "frames":len(rows),"note_changes":changes,
        "change_fraction":changes/(4*max(1,len(rows)-1)),
        "distinct_nonzero_pitches":pitches,
        "exact_adjacent_2bar_repeats":repeats,
    }


def produce(manifest:Path,output:Path,*,steps=192,seed=1996,train_steps=192):
    output.mkdir(parents=True,exist_ok=True)
    train=_first(manifest,"train",32,49)
    valid=_first(manifest,"valid",16,49)
    # The same sample seed and validation selection for all three arms.
    prompt=valid[0][1][:48]
    base=baseline.fit(rows for _,rows in train)
    counts=event_baseline.fit(rows for _,rows in train)
    neural,neural_result=neural_events.train(
        train,list(_windows(valid,48,seed+1)),
        hidden=64,steps=train_steps,seed=seed)
    import torch
    torch.save({
        "schema":"t64composer-event-gru64-v1",
        "state_dict":neural.state_dict(),
        "training_seed":seed,"train_steps":train_steps
    },output/"event_gru64_private.pt")
    generations={
        "markov2":baseline.sample(base,prompt,steps,seed),
        "hold_change":event_baseline.sample(counts,prompt,steps=steps,seed=seed),
        "event_gru64":neural_events.generate(neural,prompt,steps=steps,seed=seed),
    }
    arms=sorted(generations,key=lambda x:hashlib.sha256((x+str(seed)).encode()).digest())
    report={
        "schema":"t64composer-blind-listening-kit-v1",
        "evidence_class":"HOST_AUDITION_UNRATED",
        "rights":"research-only-unverified: do not share song-derived outputs",
        "context_frames":len(prompt),
        "continuation_frames":steps,
        "seed":seed,"training_steps":train_steps,
        "model_validation":neural_result,
        "arms":{},
    }
    for i,arm in enumerate(arms):
        alias=chr(ord("A")+i)
        rows=generations[arm]
        score.save(output/f"{alias}.t64s",rows)
        audio.render_wav(rows,output/f"{alias}.wav",
                         seconds=steps/24, sample_rate=32000)
        report["arms"][alias]={
            "model":arm,
            "score_sha256":hashlib.sha256((output/f"{alias}.t64s").read_bytes()).hexdigest(),
            "wav_sha256":hashlib.sha256((output/f"{alias}.wav").read_bytes()).hexdigest(),
            **diagnostics(rows),
        }
    (output/"private_manifest.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    (output/"BLIND_RATING.txt").write_text(
        "Research-only listening, do not distribute files.\n"
        "Listen to A.wav B.wav C.wav without opening private_manifest.json.\n"
        "For each, rate 1-5: melody, structure, game-soundtrack feel, variation.\n"
        "Also record obvious glitches, monotonous repeats, and silent sections.\n"
        "No subjective preference is collected by this script.\n")
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--frames",type=int,default=192)
    p.add_argument("--train-steps",type=int,default=192)
    args=p.parse_args()
    report=produce(args.manifest,args.output,steps=args.frames,
                   train_steps=args.train_steps)
    print(json.dumps({
        "evidence_class":report["evidence_class"],
        "aliases":{a:{k:v for k,v in arm.items() if k!="model"}
                   for a,arm in report["arms"].items()},
        "blinded_rating_instructions":str(args.output/"BLIND_RATING.txt"),
    },sort_keys=True,indent=2))


if __name__=="__main__":
    main()
