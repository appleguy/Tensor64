"""Validate study deliverables and build the one requested closing comment."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path('/Volumes/NVM/Tensor64-Private/g2a_decoding')
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

result = json.loads((OUT/'results.json').read_text())
receipt = json.loads((OUT/'receipt.json').read_text())
grades = json.loads((OUT/'blind-grades.json').read_text())
assert len(result['samples']) == len(grades['rows']) == 960
assert len({s['grade']['id'] for s in result['samples']}) == 960
assert len(result['summary']) == 48 and all(s['n'] == 20 for s in result['summary'])
assert max(s['coherence']['estimate'] for s in result['summary']) == 7
assert grades['blinded'] is True
assert receipt['generation']['gpu_used'] is False
assert receipt['results_sha256'] == sha(OUT/'results.json')
assert receipt['report_sha256'] == sha(HERE/'REPORT.md')
assert receipt['blind_grades_sha256'] == sha(OUT/'blind-grades.json')
assert receipt['analysis_script_sha256'] == sha(HERE/'analyze_study.py')
files = [('report', HERE/'REPORT.md'), ('results', OUT/'results.json'), ('receipt', OUT/'receipt.json')]
manifest = []
for name,path in files:
    saved = json.loads((HERE/f'upload-{name}.json').read_text())
    attachment = saved['attachment']
    wp = saved['workProduct']
    assert attachment['id'] and wp['id'] and wp['reviewState'] == 'none'
    assert attachment['sha256'] == sha(path) and attachment['byteSize'] == path.stat().st_size
    manifest.append({'name':name,'path':str(path),'sha256':sha(path),
                     'attachment_id':attachment['id'],'work_product_id':wp['id'],
                     'url':'https://mac.local'+attachment['downloadPath']})
(HERE/'deliverable-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
links = ' · '.join(f'[{m["name"]}]({m["url"]})' for m in manifest)
lines = ['Completed **G2-A decoding study**: 960 outputs, 48 cells, CPU only; all 960 blind rubric decisions frozen before opening arm/checkpoint labels.', '',
         '**Verdict:** '+result['verdict'], '',
         '**Provisional on-device default: repetition penalty 1.3 with raw prompts.** '+result['recommendation']['rationale'], '',
         'Apply the penalty once to seen prompt/prefix tokens (positive logits /1.3; negative logits ×1.3), then argmax. A 2 KiB seen-token bitset suffices; n-gram state is 0 B and no top-k sort is needed. This is an analytic VR4300 design; latency and numeric parity still need console measurement.', '',
         'Inspect the uploaded '+links+'. The report and results contain 95% prompt-bootstrap intervals for every metric (10,000 resamples). Below are the per-cell point estimates; raw/chat denominators remain separate. C = coherence /20; R = severe repetition /20 (repeated token-4gram fraction ≥0.5); D2 = macro token distinct-2; L = mean content tokens; EOS = actual termination rate.', '',
         '| Checkpoint | Format | Arm | C /20 | R /20 | D2 | L | EOS |',
         '|---|---|---|---:|---:|---:|---:|---:|']
for s in result['summary']:
    values = [s[m]['estimate'] for m in ('coherence','repetition','distinct_2','mean_length','eos_hit_rate')]
    lines.append(f'| {s["checkpoint"]} | {s["format"]} | {s["arm"]} | {values[0]:.0f} | {values[1]:.0f} | {values[2]:.3f} | {values[3]:.1f} | {values[4]:.0%} |')
lines += ['', '**Paths and SHA-256 prefixes** (full digests in the downloadable receipt and attachments):', '']
for m in manifest:
    lines.append(f'- `{m["path"]}` — `{m["sha256"][:12]}`')
t = receipt['timing']
lines += ['', f'**Wall time:** completed resumed CPU invocation {t["completed_invocation_seconds"]:.1f} s ({t["completed_invocation_seconds"]/60:.2f} min); preceding failed invocation {t["previous_failed_invocation_seconds"]:.1f} s; recorded driver total {t["recorded_driver_invocations_seconds"]:.1f} s ({t["recorded_driver_invocations_seconds"]/60:.2f} min). Completed-cell compute {t["saved_cells_compute_seconds"]:.1f} s includes {t["reused_legacy_cells_compute_seconds"]:.1f} s reused without regeneration. Blind grading elapsed {t["blind_grading_elapsed_seconds"]:.1f} s ({t["blind_grading_elapsed_seconds"]/60:.2f} min), excluding initial 40-row reading. Queue/recovery gaps and earlier diagnosis are excluded.', '',
          '**Verification:** all 960 blind prompt/text displays match their keyed original outputs; all 48 cells have 20 unique prompts; checkpoint outputs and report/results/grades match receipt hashes; uploaded bytes and hashes match local artifacts. Ten v4 CE deterministic cells were preserved; v5 fixed the sampler API and generated the other 38 cells. Source, checkpoint and tokenizer bindings are retained in the receipt.', '',
          '**Limits:** HOST / UNCLEAN, single grading reader, one seed per stochastic row, exploratory bootstrap with no multiplicity correction. A 0/20 cell gives a degenerate empirical [0,0] interval, not a zero population-rate claim. No lockbox, GPU or physical-console run. The intervals overlap; the selected arm is a provisional engineering default, not a demonstrated statistically superior sampler.', '',
          'Residuals: '+ '; '.join(result['residuals'])+'.', '',
          'Study work is complete. G2-B training changes remain the next path under [SCO-864 (Tensor64 major thread)](https://mac.local/SCO/issues/SCO-864); no additional generation is needed on this issue.']
comment = '\n'.join(lines)+'\n'
(HERE/'closing-comment.md').write_text(comment)
state = json.loads((HERE/'live-issue-state.json').read_text())
policy = dict(state['executionPolicy'])
policy['monitor'] = None
(HERE/'completion-payload.json').write_text(json.dumps({'status':'done','executionPolicy':policy,'comment':comment},indent=2)+'\n')
print(json.dumps({'verified_samples':960,'verified_cells':48,'uploads_verified':3,
                  'short_sha256':{m['name']:m['sha256'][:12] for m in manifest},
                  'closing_comment_chars':len(comment)}))
