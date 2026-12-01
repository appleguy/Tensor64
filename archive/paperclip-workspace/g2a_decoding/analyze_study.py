#!/usr/bin/env python3
"""Frozen prompt-bootstrap analysis. Requires complete blind rubric grades.

Severe repetition: repeated-token-4gram fraction >= 0.5, matching SCO-339.
Distinct-2: mean per-continuation unique-token-bigram fraction (short rows=0).
Lengths and repetition omit EOS/pad. EOS rate uses the actual termination flag.
10,000 prompt bootstrap resamples, seed 868; percentile 95% intervals.
Coherence/repetition counts are means multiplied by 20; all cells stay separate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path('/Volumes/NVM/Tensor64-Private/g2a_decoding')
RUBRIC_SHA = '807795bdbbc6542f246095fd231d55bb1cbde98a045b1029e4bbee6879ae9412'
DETERMINISTIC = ['greedy', 'rep1.1', 'rep1.3', 'norep3', 'norep4', 'rep1.1_norep3']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p, value): p.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')

def repetition(ids, n):
    grams = [tuple(ids[i:i+n]) for i in range(len(ids)-n+1)]
    return (1-len(set(grams))/len(grams)) if grams else 0.0

def metrics(row):
    ids = [t for t in row['token_ids'] if t not in (0, 1)]
    grams = [tuple(ids[i:i+2]) for i in range(len(ids)-1)]
    rep4 = repetition(ids, 4)
    return {'coherence':row['grade']['coherent'], 'repetition':int(rep4 >= 0.5),
            'distinct_2':len(set(grams))/len(grams) if grams else 0.0,
            'mean_length':len(ids), 'eos_hit_rate':int(row['ended_eos']), 'rep4_fraction':rep4}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--recommend', required=True, choices=DETERMINISTIC)
    args = p.parse_args()
    start = time.time()
    generation = json.loads((OUT/'generation-receipt.json').read_text())
    if generation['state'] != 'generation_complete_needs_blind_grades': raise ValueError('generation incomplete')
    panel_path = OUT/'blind-panel.json'
    panel = json.loads(panel_path.read_text())['samples']
    grades_path = OUT/'blind-grades.json'
    grades = json.loads(grades_path.read_text())
    if grades.get('blind_panel_sha256') != sha(panel_path) or grades.get('rubric_sha256') != RUBRIC_SHA or grades.get('blinded') is not True:
        raise ValueError('blind grading provenance')
    grade_rows = grades['rows']
    by_id = {r['id']:r for r in grade_rows}
    if len(grade_rows) != 960 or len(by_id) != 960 or set(by_id) != {r['id'] for r in panel}:
        raise ValueError('missing or duplicate grades')
    for r in grade_rows:
        for criterion in ('coherent','on_topic','factual','persona_safe'):
            if r.get(criterion) not in (0, 1, None): raise ValueError('grade range')
        if r.get('coherent') not in (0, 1) or not r.get('reason'): raise ValueError('unscored coherence')
    # This is the first point at which labels are joined back to blind grades.
    key = json.loads((OUT/'blind-key.json').read_text())
    if set(key) != set(by_id): raise ValueError('blind key identities')
    panel_by_id = {r['id']:r for r in panel}
    blind_ids = {(m['checkpoint'],m['arm'],m['format'],m['prompt_id']): i for i,m in key.items()}
    if len(blind_ids) != 960: raise ValueError('duplicate blind mapping')
    joined = {(m['checkpoint'],m['arm'],m['format'],m['prompt_id']): by_id[i] for i,m in key.items()}
    rows = []
    hashes = {}
    cell_compute_seconds = 0.0
    legacy_cell_seconds = 0.0
    cell_generator_shas = set()
    for item in generation['completed_checkpoints']:
        path = Path(item['path'])
        if sha(path) != item['sha256']: raise ValueError('generation output changed')
        hashes[item['tag']] = item['sha256']
        ck = json.loads(path.read_text())
        cell_compute_seconds += sum(ck['cell_wall_seconds'])
        for binding, seconds in zip(ck['cell_bindings'].values(), ck['cell_wall_seconds']):
            cell_generator_shas.add(binding['script'])
            if binding['script'] != generation['generator_sha256']:
                legacy_cell_seconds += seconds
        for r in ck['results']:
            identity = (item['tag'],r['arm'],r['format'],r['prompt_id'])
            g = joined[identity]
            shown = panel_by_id[blind_ids[identity]]
            if (shown['prompt'],shown['text']) != (r['prompt'],r['text']):
                raise ValueError('blind display/output mismatch')
            row = {'checkpoint':item['tag'], **r, 'rubric':'rubric_v1_blind_final', 'grade':g}
            row['metrics'] = metrics(row)
            rows.append(row)
    rng = np.random.default_rng(868)
    bootstrap_indices = rng.integers(0, 20, size=(10000,20))
    summary = []
    for ck in ('CE','KD','A2'):
        for fmt in ('raw','chat'):
            for arm in ('greedy','rep1.1','rep1.3','norep3','norep4','t0.7_p0.9','t0.9_p0.9','rep1.1_norep3'):
                cell = sorted([r for r in rows if (r['checkpoint'],r['format'],r['arm']) == (ck,fmt,arm)], key=lambda r:r['prompt_id'])
                if len(cell) != 20 or len({r['prompt_id'] for r in cell}) != 20: raise ValueError('cell identities')
                item = {'checkpoint':ck,'format':fmt,'arm':arm,'n':20}
                for metric in ('coherence','repetition','distinct_2','mean_length','eos_hit_rate'):
                    values = np.array([r['metrics'][metric] for r in cell], dtype=float)
                    scale = 20 if metric in ('coherence','repetition') else 1
                    lo, hi = np.quantile(values[bootstrap_indices].mean(axis=1)*scale, [0.025,0.975])
                    item[metric] = {'estimate':float(values.mean()*scale), 'ci95':[float(lo),float(hi)]}
                item['on_topic_count'] = sum(r['grade']['on_topic'] == 1 for r in cell)
                item['factual_correct_count'] = sum(r['grade']['factual'] == 1 for r in cell)
                item['factual_incorrect_count'] = sum(r['grade']['factual'] == 0 for r in cell)
                summary.append(item)
    reaches = [r for r in summary if r['coherence']['estimate'] >= 10]
    verdict = ('No decoding arm reaches coherence >=10/20 in either format on any checkpoint. Decoding alone does not rescue G2 on this exploratory panel; training changes (G2-B) are needed.' if not reaches else
               'The following cells reach coherence >=10/20: '+', '.join(f"{r['checkpoint']}/{r['format']}/{r['arm']} ({r['coherence']['estimate']:.0f}/20)" for r in reaches)+'. This exploratory coherence result does not establish on-topic, factual or held-out quality, nor the full G2 gate.')
    recommendation = {
        'arm':args.recommend, 'status':'provisional decoding default, not a quality-gate pass',
        'prompt_format':'raw; no measured benefit from the assumed chat wrapper',
        'rationale':('rep1.3 gives A2 raw 7/20 coherence [3,11], versus greedy 0/20 and no-repeat-3 or the combined arm 5/20. A2 chat is 6/20 [2,10]. Severe repetition falls from 20/20 to 0/20 on A2 raw and 19/20 to 1/20 on A2 chat. CE remains 0/20 in both formats and KD is 1/20 raw, 0/20 chat. These overlapping exploratory intervals do not establish a statistically superior arm. A2 rep1.3 raw still has 14/20 outputs with material factual errors; coherent does not imply correct or on topic.' if args.recommend == 'rep1.3' else 'See cell estimates; final selection requires an explicit measured tradeoff.'),
        'implementation':('Apply the penalty once to each distinct token seen in the prompt or generated prefix: positive logit /1.3, negative logit *1.3, then argmax (lowest token ID on ties). Update seen state after each token; stop at EOS 0. A 16,384-bit set costs 2,048 bytes and requires no token-history buffer for this bounded single response. No n-gram state and no sort. Retain at most 512 tokens in the model context, matching the tested model limits. This is an analytic design, not a console implementation or measured latency.' if args.recommend == 'rep1.3' else 'Deterministic argmax after the named transformation; bounded history as below.'),
        'seen_state_bytes':2048 if args.recommend == 'rep1.3' else None,
        'ngram_state_bytes':0 if args.recommend == 'rep1.3' else None,
        'top_k_sort':False
    }
    prior_path = Path(generation['prior_failure_receipt'])
    prior = json.loads(prior_path.read_text())
    timing = {'completed_invocation_seconds':generation['wall_seconds'],
              'previous_failed_invocation_seconds':prior['wall_seconds'],
              'recorded_driver_invocations_seconds':generation['wall_seconds']+prior['wall_seconds'],
              'saved_cells_compute_seconds':cell_compute_seconds,
              'reused_legacy_cells_compute_seconds':legacy_cell_seconds,
              'blind_grading_elapsed_seconds':grades['wall_seconds'],
              'note':'Driver sum includes loading, validation and the failed stochastic call; saved-cell compute counts each completed cell once. Recovery/queue gaps and earlier pre-generation diagnosis are excluded. Grading timer excludes initial 40-row reading.'}
    result = {'label':'UNCLEAN','residuals':json.loads(Path(generation['input_manifest']['prompts']).read_text())['residuals'],
              'method':__doc__, 'bootstrap':{'seed':868,'resamples':10000,'unit':'prompt within cell','method':'percentile','paired_indices_across_cells':True},
              'grading':{k:v for k,v in grades.items() if k != 'rows'}, 'summary':summary,
              'recommended_deterministic_arm':args.recommend, 'recommendation':recommendation,
              'timing':timing, 'verdict':verdict,'samples':rows}
    save(OUT/'results.json', result)
    lines = ['# G2-A decoding study — HOST / UNCLEAN', '', verdict, '',
             'Each cell has the same 20 exploratory prompts. Values in brackets are prompt-bootstrap 95% percentile intervals (10,000 resamples, seed 868). Coherence uses blinded rubric-v1 reading; severe repetition is token-4gram repetition fraction >=0.5. Distinct-2 is a macro-average of token bigram uniqueness. Length excludes EOS/pad. EOS is actual token-0 termination, not the length cap.', '',
             '| Checkpoint | Format | Arm | Coherence /20 | Repetition /20 | Distinct-2 | Mean tokens | EOS rate |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for r in summary:
        vals = []
        for metric in ('coherence','repetition','distinct_2','mean_length','eos_hit_rate'):
            stat = r[metric]; v=stat['estimate']; lo,hi=stat['ci95']
            digits = 3 if metric in ('distinct_2','eos_hit_rate') else 1
            vals.append(f'{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]')
        lines.append('| '+' | '.join([r['checkpoint'],r['format'],r['arm']]+vals)+' |')
    lines.extend(['', f'Recommended on-device default: **{args.recommend}**, raw prompts (provisional deterministic default). '+recommendation['rationale'], '',
                  recommendation['implementation'], '',
                  'VR4300 implementation budget (ANALYTIC, no console measurement here): greedy argmax requires no sort. Repetition penalties can use a 16K-bit seen set (2,048 B) plus <=512 uint16 history IDs (1,024 B). No-repeat 3/4 can scan that same bounded history for suffix matches and mask logits without a hash table. Total history/seen state is <=3,072 B, with no top-k sort. Temperature/top-p arms used a full-vocabulary sort on the host and are not proposed as an equivalent console implementation.', '',
                  'Limitations: one grading reader; checkpoint/arm labels hidden during rubric scoring, outputs may reveal stylistic differences. Bootstrap intervals condition on these 20 prompts and one seed per stochastic row; they omit grader and model-training uncertainty. An all-zero observed cell produces a [0,0] empirical bootstrap interval; this is not evidence of zero population probability. There are 48 exploratory cells and no multiplicity correction. The assumed chat wrapper was not documented as a training template. A2 has a different architecture/tokenizer and far greater training exposure; cross-checkpoint differences are descriptive. Batch identity was checked on three prompts for eight greedy tokens per checkpoint, not every sampling trajectory. No GPU, lockbox, training, physical-console run or clean-data claim.', '',
                  'Residuals: '+ '; '.join(result['residuals'])+'.', '',
                  f'Wall time: completed resumed invocation {generation["wall_seconds"]:.1f} s ({generation["wall_seconds"]/60:.2f} min); preceding failed invocation {prior["wall_seconds"]:.1f} s; recorded driver invocations total {timing["recorded_driver_invocations_seconds"]:.1f} s ({timing["recorded_driver_invocations_seconds"]/60:.2f} min). Saved-cell compute totals {cell_compute_seconds:.1f} s, including {legacy_cell_seconds:.1f} s reused without regeneration. Blind grading elapsed {grades["wall_seconds"]:.1f} s ({grades["wall_seconds"]/60:.2f} min), excluding the first 40-row reading. Recovery/queue gaps and earlier diagnosis are excluded.', '',
                  'Provenance: original v4 completed ten CE deterministic cells; v5 corrected the unsupported Tensor.searchsorted call to torch.searchsorted and generated the remaining 38 cells. No stochastic output from the failed call was reused. Generation receipt binds inputs, source snapshot and checkpoint-output hashes; per-cell bindings preserve both generator versions. All 960 blind displays were checked against their keyed original prompt and continuation after grades were finalized.', '',
                  f'Results: `{OUT / "results.json"}`. Receipt: `{OUT / "receipt.json"}`.'])
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    receipt = {'label':'UNCLEAN','state':'complete','generation':generation,'generation_receipt_sha256':sha(OUT/'generation-receipt.json'),
               'raw_output_sha256':hashes,'blind_panel_sha256':sha(panel_path),'blind_key_sha256':sha(OUT/'blind-key.json'),
               'blind_grades_sha256':sha(grades_path),'analysis_script_sha256':sha(Path(__file__)),
               'grading_materializer_sha256':sha(HERE/'save_blind_grades.py'),
               'cell_generator_sha256':sorted(cell_generator_shas),
               'prior_failure_receipt_sha256':sha(prior_path),'timing':timing,
               'results_sha256':sha(OUT/'results.json'),'report_sha256':sha(HERE/'REPORT.md'),
               'analysis_wall_seconds':time.time()-start,'grading_wall_seconds':grades.get('wall_seconds'),
               'generation_wall_seconds':generation['wall_seconds']}
    save(OUT/'receipt.json',receipt)
    print(json.dumps({'summary_cells':len(summary),'samples':len(rows),'verdict':verdict,'results_sha256':receipt['results_sha256'],'receipt_sha256':sha(OUT/'receipt.json')}))

if __name__ == '__main__': main()
