"""CPU-only, rights-private 8/16-bar conditional music pilot.

Produces split-pinned full-window NLL and blind long-form audio. Never
starts CUDA/MPS or touches the GPU training queue. The tempo assumption
is only for presentation: 24 score frames/s, 120 BPM -> 48 frames/bar.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import random
from . import baseline, event_baseline, neural_events, audio, score
from .cohort import _first, _windows, _markov_eval
from .listen_pilot import diagnostics
from .phrase_metrics import compare_private

def long_windows(items, frames, seed, count=8):
    rng=random.Random(seed)
    valid=[(ident,rows) for ident,rows in items if len(rows)>frames]
    if not valid:
        raise ValueError("no eligible long-form validation songs")
    for _ in range(count):
        ident,rows=rng.choice(valid)
        offset=rng.randrange(len(rows)-frames)
        yield ident,rows[offset:offset+frames+1]

def run(manifest:Path,output:Path,*,seed=1996,training_steps=(192,768),voices=4):
    output.mkdir(parents=True,exist_ok=True)
    train=_first(manifest,"train",32,769)
    valid=_first(manifest,"valid",16,769)
    short=list(_windows(valid,48,seed+1))
    eight=list(long_windows(valid,384,seed+2))
    sixteen=list(long_windows(valid,768,seed+3))
    windows={"2s":short,"8bars":eight,"16bars":sixteen}
    count_model=event_baseline.fit(rows for _,rows in train)
    markov=baseline.fit(rows for _,rows in train)
    report={
        "schema":"t64composer-long-form-v1",
        "data_rights":"research-only-unverified; private audio and weights",
        "evidence_class":"HOST_TRAIN_EVAL_AND_SYNTH_UNRATED",
        "frame_rate":24,
        "presentation_tempo_bpm":120,
        "train_songs":len(train),
        "valid_songs":len(valid),
        "voice_count":voices,
        "seed":seed,
        "window_hashes":{},
        "evaluations":{},
        "blind_audition":{}
    }
    for label,win in windows.items():
        report["window_hashes"][label]=hashlib.sha256(
            b"".join(bytes(x for row in rows for x in row) for _,rows in win)
        ).hexdigest()
        report["evaluations"][label]={
            "markov2":_markov_eval(markov,win),
            "hold_change":event_baseline.evaluate_windows(count_model,win),
        }
    neural_final=None
    for steps in training_steps:
        net,metrics=neural_events.train(train,short,hidden=64,steps=steps,seed=seed)
        report["evaluations"]["2s"][f"event_gru64_{steps}steps"]=metrics
        report["evaluations"]["8bars"][f"event_gru64_{steps}steps"]=neural_events.evaluate(net,eight)
        report["evaluations"]["16bars"][f"event_gru64_{steps}steps"]=neural_events.evaluate(net,sixteen)
        if steps==training_steps[-1]:
            neural_final=net
    context=valid[0][1][:48]
    generations={
        "markov2":baseline.sample(markov,context,768,seed),
        "hold_change":event_baseline.sample(count_model,context,steps=768,seed=seed),
        "event_gru64":neural_events.generate(neural_final,context,steps=768,seed=seed),
    }
    names=sorted(generations,key=lambda x:hashlib.sha256((str(seed)+x).encode()).digest())
    for i,name in enumerate(names):
        letter="ABC"[i]
        rows=generations[name]
        p=output/f"{letter}.wav"
        audio.render_wav(rows,p,seconds=32,sample_rate=32000)
        score.save(output/f"{letter}.t64s",rows)
        report["blind_audition"][letter]={
            "model":name,
            "wav_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
            **diagnostics(rows),
        }
    compare_private(
        output/"phrase_diagnostics_private.json", valid[0][1],
        {alias:output/f"{alias}.t64s" for alias in report["blind_audition"]})
    (output/"private_manifest.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    (output/"BLIND_RATING.txt").write_text(
        "Private NES-MDB research derivatives, do not distribute.\n"
        "Listen to A/B/C in randomized order before reading private_manifest.json.\n"
        "Rate melody, voice independence, harmonic coherence, rhythmic variation,\n"
        "section identity, and nostalgia separately (1-5 each).\n"
        "Also note obvious harsh tones/silence and timestamp each transition.\n"
        "No listener responses are collected automatically.\n"
    )
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--steps",type=int,nargs="+",default=[192,768])
    args=p.parse_args()
    report=run(args.manifest,args.out,training_steps=tuple(args.steps))
    print(json.dumps(report["evaluations"],indent=2,sort_keys=True))
