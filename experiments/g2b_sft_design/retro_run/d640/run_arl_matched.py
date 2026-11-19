"""Generate the sealed ARL comparison on GPU2 using the incumbent job-29 sampler."""
import importlib.util
import json
import secrets
from argparse import Namespace
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.blind_arl_story import blind
from experiments.g2b_sft_design.retro_run.d640.convert_arl_answers import convert
from experiments.g2b_sft_design.retro_run.d640.prepare_arl_gate import gate_rows
from experiments.g2b_sft_design.retro_run.d640.profile_matched_pair import queue_guard
from experiments.g2b_sft_design.retro_run.d640.score_recipe_retention import checkpoint_identity, receipt_sha, PARENT
from experiments.g2b_sft_design.retro_run.d640.audit_incumbent_ce_geometry import TOKENIZER as TOKENIZER_SHA
from experiments.g2b_sft_design.templates import load_tokenizer

R = Path('/srv/wNVM/AI_Agent_Runtime/t64-d640-matched-story-pair-20261118')
TRAIN = R / 'train-7de69b91-micro4'
PARENT_PATH = Path('/srv/wNVM/AI_Agent_Runtime/t64-d640-posttrain-run-s1997-ce/sft/final.pt')
PANEL = Path('/srv/wNVM/datasets/tensor64/d640-story-supply/sealed-panel/arl-panel-v1.jsonl')
TOKENIZER = Path('/srv/wrx-windows/E/Tensor64/d640-8k-frozen/tokenizer.json')
EXPORT = Path('/srv/wNVM/AI_Agent_Runtime/t64-d640-posttrain-run-s1997-ce/eval_gpu2/export')
RUNNER = Path('/srv/wNVM/AI_Agent_Runtime/t64-d640-posttrain-run/eval_gpu2/review_pack_cuda2.py')
OUT = R / 'eval/arl-job41'
PANEL_SHA = '2cad69920bdaeb4384ad44a6caad1ccfbabd28f26cc1d810993722611f711616'


def main():
    queue_guard()
    import torch
    if torch.cuda.device_count() != 1 or '3090' not in torch.cuda.get_device_name(0):
        raise RuntimeError('only the admitted 3090 is permitted')
    if receipt_sha(PARENT_PATH, R / 'ce-parent-receipt.json') != PARENT:
        raise ValueError('parent identity mismatch')
    paths = {'parent': PARENT_PATH, 'control': TRAIN / 'control/final.pt', 'story': TRAIN / 'story/final.pt'}
    identities = {k: checkpoint_identity(v) for k, v in paths.items()}
    input_paths = (PANEL, TOKENIZER, RUNNER, EXPORT / 'manifest.json')
    inputs = {str(p): checkpoint_identity(p) for p in input_paths}
    export_manifest = json.loads((EXPORT / 'manifest.json').read_text(encoding='utf8'))
    if (export_manifest.get('checkpoint_sha256') != PARENT or
            export_manifest.get('tokenizer_sha256') != TOKENIZER_SHA):
        raise ValueError('incumbent export provenance mismatch')
    if TOKENIZER.stat().st_mtime_ns > (EXPORT / 'manifest.json').stat().st_mtime_ns:
        raise ValueError('tokenizer changed since incumbent export')
    # The panel was frozen before the writer's 04:16Z receipt on 19 November.
    if PANEL.stat().st_mtime_ns > 1795061760000000000:
        raise ValueError('sealed panel changed since writer receipt')
    rows = [json.loads(line) for line in PANEL.read_text(encoding='utf8').splitlines() if line.strip()]
    gate = gate_rows(rows, load_tokenizer(TOKENIZER))
    OUT.mkdir(mode=0o700, parents=True, exist_ok=False)
    gate_path, empty = OUT / 'gate.jsonl', OUT / 'fixed95-empty.jsonl'
    gate_path.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in gate), encoding='utf8')
    empty.touch(exist_ok=False)
    spec = importlib.util.spec_from_file_location('d640_job29_review', RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tapes = {}
    for arm, ckpt in paths.items():
        if checkpoint_identity(ckpt) != identities[arm]:
            raise ValueError('checkpoint changed before inference: ' + arm)
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        if arm != 'parent' and (ck.get('sft_parent_sha256') != PARENT or ck.get('sft_steps') != 511):
            raise ValueError('continued checkpoint provenance mismatch: ' + arm)
        del ck
        dest = OUT / arm
        module.cmd_answers(Namespace(threads=8, tokenizer=TOKENIZER, gate=gate_path, fixed95=empty,
                                      limit=0, ckpt=ckpt, device='cuda:0', export=EXPORT,
                                      batch=95, out=dest))
        if checkpoint_identity(ckpt) != identities[arm]:
            raise ValueError('checkpoint changed during inference: ' + arm)
        answers = [json.loads(x) for x in (dest / 'answers.jsonl').read_text(encoding='utf8').splitlines()]
        tapes[arm] = convert(gate, answers)
    if any(checkpoint_identity(p) != inputs[str(p)] for p in input_paths):
        raise ValueError('inference input changed during generation')
    if any(checkpoint_identity(p) != identities[k] for k, p in paths.items()):
        raise ValueError('checkpoint changed before report')
    public, private = blind(tapes, {'parent': PARENT, 'control': None, 'story': None},
                            secrets.SystemRandom(), lambda: secrets.token_hex(8))
    for item in public:
        item['additional_rubric'] = ['repetition', 'premature_eos']
    private.update(checkpoint_identity=identities, panel_sha256=PANEL_SHA, input_identity=inputs,
                   sampler='job29 t75 q15 shared-C, cap 96, batch 95', source_job=40)
    with (OUT / 'ratings_input.jsonl').open('x', encoding='utf8') as f:
        for row in public:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    (OUT / 'private_assignment.json').write_text(json.dumps(private, sort_keys=True, indent=2) + '\n', encoding='utf8')
    for arm, tape in tapes.items():
        (OUT / (arm + '-tape.jsonl')).write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in tape), encoding='utf8')
    print(json.dumps({'items': len(public), 'output': str(OUT), 'checkpoint_identity': identities}), flush=True)


if __name__ == '__main__':
    main()
