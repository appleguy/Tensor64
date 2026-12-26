"""Stock lm-evaluation-harness with eval_hf_q98's weight-only W4 proxy applied after loading.

    python lmeval_w4.py run --model hf_w4 --model_args pretrained=...,w4_calib=FILE.jsonl,w4_info=OUT.json ...

Everything else is the stock `lm_eval` command: tasks, tokenization, scoring and output files. The proxy
rounds weights only (GPTQ from cached calibration text); activations stay FP32. w4_info receives the
quantization record and the checks that the evaluated tensors are the rounded ones."""
import json
import sys
from pathlib import Path

import torch
from lm_eval.__main__ import cli_evaluate
from lm_eval.api.registry import register_model
from lm_eval.models.huggingface import HFLM

from eval_hf_q98 import calibration_ids, w4_weights

LOADED = []


@register_model('hf_w4')
class W4HFLM(HFLM):
    def __init__(self, w4_calib, w4_info, w4_body='w8', **kwargs):
        super().__init__(**kwargs)
        model, tk = self.model, self.tokenizer
        model.eval()
        with_special, bare = tk('x').input_ids, tk('x', add_special_tokens=False).input_ids
        bos = with_special[:with_special.index(bare[0])]
        ids, names = calibration_ids(Path(w4_calib), tk, bos, 128, 128)
        probe = torch.tensor(ids[:1], device=self.device)
        with torch.inference_mode():
            before = model(input_ids=probe, use_cache=False).logits
        original = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
        info = w4_weights(model, w4_body, (ids, names))
        with torch.inference_mode():
            after = model(input_ids=probe, use_cache=False).logits
        rounded = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
        changed = [n for n in rounded if not torch.equal(rounded[n], original[n])]
        info['calibration'] = dict(file=Path(w4_calib).name, docs=len(names), tokens_per_doc=128)
        info['checks'] = dict(parameters=len(rounded), parameters_changed=len(changed),
                              probe_max_logit_change=(after - before).abs().max().item())
        assert len(changed) > info['w4_matrices'] and info['checks']['probe_max_logit_change'] > 0, info['checks']
        LOADED.append((model, rounded, info, Path(w4_info)))


def main():
    cli_evaluate()
    assert len(LOADED) == 1, 'the hf_w4 model was not the one evaluated'
    model, rounded, info, out = LOADED[0]
    # after scoring: the tensors lm-eval ran are still the rounded ones
    info['checks']['rounded_after_scoring'] = all(torch.equal(p.detach().cpu(), rounded[n]) for n, p in model.named_parameters())
    assert info['checks']['rounded_after_scoring']
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=1))
    print('w4 checks', info['checks'], flush=True)


if __name__ == '__main__':
    sys.exit(main())
