"""Native causal checkpoint adapter for the stock lm-eval likelihood tasks."""
from pathlib import Path

import torch
from lm_eval.api.model import TemplateLM
from tokenizers import Tokenizer


class NativeLM(TemplateLM):
    def __init__(self, model, tokenizer, *, context, device, batch_size=1, tokenizer_id="tensor64-native"):
        super().__init__()
        if context < 1 or batch_size < 1:
            raise ValueError("context and batch_size must be positive")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.max_length = context
        self._device = torch.device(device)
        self.batch_size = batch_size
        self.tokenizer_id = tokenizer_id

    @classmethod
    def from_export(cls, arm_dir, l1, export, tokenizer, *, device="cuda", batch_size=1):
        from n1data.corpus import TOKENIZER_SHA
        from n1stack.manifest import file_sha256
        from training.fit import load_trainer
        from training.identity import check_arm

        arm = check_arm(Path(arm_dir))
        recipe = arm["resolved"]
        if file_sha256(Path(tokenizer)) != TOKENIZER_SHA:
            raise ValueError("Tokenizer differs from the native training tokenizer")
        state = torch.load(export, map_location="cpu", weights_only=True, mmap=True)
        if state.get("run_id") != arm["run_id"] or state.get("binding_sha") != arm["binding_sha"]:
            raise ValueError("Export does not belong to the resolved arm")

        env = dict(recipe["env"])
        for flag in ("FLEX_ATTN", "COMPILE_ATTN", "COMPILE_ROUTE", "COMPILE_TAIL", "COMPILE_VISIT", "ROUTE_ALL"):
            env[f"T64_{flag}"] = "0"
        dev = torch.device(device)
        lib = load_trainer(Path(l1), env, cpu=dev.type == "cpu", trainer_commit=recipe["model"]["commit"])
        context = recipe["data"]["context"]
        if lib.model.CONTEXT != context:
            raise ValueError("Resolved context differs from the native model")
        model = lib.model.R1(gqa=True, grouped=dev.type == "cuda", backend="torch")
        model.load_state_dict(state["model"], strict=True)
        return cls(model.to(dev), Tokenizer.from_file(str(tokenizer)), context=context,
                   device=dev, batch_size=batch_size, tokenizer_id=f"tensor64-{TOKENIZER_SHA}")

    @property
    def eot_token_id(self):
        return 0

    @property
    def device(self):
        return self._device

    @property
    def tokenizer_name(self):
        return self.tokenizer_id

    def tok_encode(self, string, add_special_tokens=None, **kwargs):
        return self.tokenizer.encode(string, add_special_tokens=bool(add_special_tokens)).ids

    def _encode_pair(self, context, continuation):
        prefix, target = super()._encode_pair(context, continuation)
        if prefix + target != self.tok_encode(context + continuation):
            raise ValueError("Context is not a token prefix of the joined continuation")
        return prefix, target

    @torch.inference_mode()
    def _loglikelihood_tokens(self, requests, **kwargs):
        results = []
        for start in range(0, len(requests), self.batch_size):
            batch = requests[start:start + self.batch_size]
            inputs, targets = [], []
            for _, context, continuation in batch:
                if len(continuation) > self.max_length:
                    raise ValueError("Continuation exceeds native context")
                inputs.append(((context or [self.prefix_token_id]) + continuation)[:-1][-self.max_length:])
                targets.append(continuation)
            width = max(map(len, inputs))
            if width == 0:
                results.extend([(0.0, True)] * len(batch))
                continue
            ids = torch.zeros((len(batch), width), dtype=torch.long, device=self.device)
            segment = torch.full_like(ids, -1)
            for i, sequence in enumerate(inputs):
                ids[i, :len(sequence)] = torch.as_tensor(sequence, dtype=torch.long, device=self.device)
                segment[i, :len(sequence)] = 0
            pos = torch.arange(width, device=self.device).expand_as(ids)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits = self.model(ids, segment, pos)[0]
            for i, (sequence, target) in enumerate(zip(inputs, targets, strict=True)):
                if not target:
                    results.append((0.0, True))
                    continue
                last = len(sequence)
                rows = logits[i, last - len(target):last].float()
                wanted = torch.as_tensor(target, device=rows.device)
                lp = rows.log_softmax(-1).gather(-1, wanted[:, None]).sum()
                results.append((float(lp), bool((rows.argmax(-1) == wanted).all())))
        return results

    def generate_until(self, requests, **kwargs):
        raise NotImplementedError("Use the native fixed-answer workflow for generation")

    def loglikelihood_rolling(self, requests, **kwargs):
        raise NotImplementedError("This adapter scores conditional likelihood tasks")
