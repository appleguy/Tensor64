"""One native T2 XL milestone against the existing four stock T1 base panels."""
import argparse
from importlib.metadata import version
from itertools import accumulate, chain
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from experiments import t1_likelihood as stock, t2_model


MODEL = "3411e9c0cb96633ab74183a772fe48c90e1ff379d5ed4ad310529c41d9e13930"
READER = "d5af87be88d2c4437fe55b70327e9740cf0b38af3497a3c86d0fdfe48ef00e78"
CONTROLS = {
    "t1-arc-stock-15872-20261229": ("arc_easy", "arc_challenge"),
    "t1-15872-span-hellaswag-20261229": ("hellaswag",),
    "t1-15872-span-piqa-20261229": ("piqa",),
}


class T2LM(stock.T1LM):
    """Keep Pyra boundaries, clipping counters and FP32 continuation scoring."""

    def _logits(self, inputs):
        # Pack live tokens only. A request, including its continuation prefix,
        # is one independent document for attention, GDN2, convolution and memory.
        lengths = list(map(len, inputs))
        ids = torch.tensor([list(chain.from_iterable(inputs))], device=self.device, dtype=torch.long)
        pos = torch.tensor([[i for n in lengths for i in range(n)]], device=self.device, dtype=torch.long)
        cu = torch.tensor(list(accumulate(lengths, initial=0)), device=self.device, dtype=torch.int32)
        model = self.model.model  # unwrap T1LM's CausalForward
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            hidden = model(ids, pos, cu, max(lengths))
            logits = F.linear(hidden.squeeze(0), model.embed.weight)
        return torch.nn.utils.rnn.pad_sequence(logits.split(lengths), batch_first=True)


@torch.inference_mode()
def check_resets(lm):
    """Compare packed and standalone model outputs without scoring public items."""
    checks = []
    for sizes in ((11, 19, 27), (79, 131, 23)):
        rows = [[2 + (i * 37 + j * 71) % 16000 for i in range(n)] for j, n in enumerate(sizes)]
        packed = lm._logits(rows)
        changed = lm._logits([[17] * sizes[0], *rows[1:]])
        # The same shape and kernel with a different preceding document.
        torch.testing.assert_close(changed[1:], packed[1:])
        for row, batch in zip(rows, packed, strict=True):
            alone = lm._logits([row])[0]
            delta = (batch[:len(row)].float() - alone.float()).abs()
            if not torch.isfinite(delta).all():
                raise ValueError("Non-finite packed/single difference")
            checks.append(dict(length=len(row), packed=sum(sizes), max_abs=delta.max().item(),
                               mean_abs=delta.mean().item()))
    return checks


def load(args, device="cuda"):
    tok = Tokenizer.from_str(stock.checked(args.tokenizer, stock.PYRA).decode())
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    expected = dict(name="t2.hybrid.lex8x", model=MODEL, reader=READER, length=512,
                    parameters=t2_model.PARAMETERS, targets=32768)
    if state["step"] != args.step or any(state["recipe"].get(k) != v for k, v in expected.items()):
        raise ValueError(f"Expected T2 XL step {args.step}")
    model = t2_model.build(device)
    model.load_state_dict(state["model"], strict=True)
    identity = dict(expected, step=state["step"], revision=state["revision"], source=state["source"],
                    checkpoint=str(args.checkpoint), held_ce=state["held_ce"], tokenizer=stock.PYRA,
                    native=stock.NATIVE, batch_size=4)
    return T2LM(model, tok, device=device, context=512, batch_size=4), identity


def compare(result, root):
    paired = {}
    for folder, tasks in CONTROLS.items():
        with (root / folder / "result.json").open() as f:
            base = json.load(f)
        expected = dict(step=15872, branch="span2048", length=2048, batch_size=4,
                        native=stock.NATIVE, tokenizer=stock.PYRA)
        if any(base["t1"].get(k) != v for k, v in expected.items()):
            raise ValueError(f"Unexpected base control in {folder}")
        for task in tasks:
            if result["n-shot"][task] != 0 or base["n-shot"][task] != 0:
                raise ValueError(f"Expected zero-shot {task}")
            for metric in ("acc,none", "acc_norm,none"):
                if not math.isfinite(result["results"][task][metric]):
                    raise ValueError(f"Invalid {task} {metric}")
            paired[task] = stock.paired_flips(base, result, task)
    return paired


def main():
    from lm_eval import simple_evaluate
    from lm_eval.utils import handle_non_serializable

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "tokenizer", "controls-root", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--step", type=int, choices=(16384, 32768, 65536), default=16384)
    args = parser.parse_args()
    if version("lm_eval") != "0.4.12":
        parser.error("Expected lm_eval==0.4.12")
    lm, identity = load(args)
    resets = check_resets(lm)
    print(json.dumps(dict(packed_vs_single=resets)), flush=True)
    result = simple_evaluate(model=lm, tasks=list(stock.PANELS), num_fewshot=0, log_samples=True)
    result["t2"] = dict(identity, precision="CUDA BF16 autocast, FP32 log probabilities",
                        lm_eval=version("lm_eval"), packed_vs_single=resets, **lm.counts)
    # Compare serialized argument lists exactly as stored for the T1 base.
    result = json.loads(json.dumps(result, default=handle_non_serializable, allow_nan=False))
    try:
        result["t2"]["paired_15872"] = compare(result, args.controls_root)
    finally:
        # Keep the original item records even if a control needs reconciliation.
        with args.output.open("x") as out:
            json.dump(result, out, allow_nan=False)


if __name__ == "__main__":
    main()
