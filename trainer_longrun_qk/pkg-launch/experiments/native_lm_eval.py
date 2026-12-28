"""Native likelihood adapter and first-line decoding for the matched S1 tokenizers."""
from pathlib import Path
import subprocess

import torch
from lm_eval.api.model import TemplateLM
from tokenizers import Tokenizer


def stock_arc(lm):
    """The full zero-shot protocol used by the saved controls. Keep item-level records."""
    from lm_eval import simple_evaluate
    expected = {"arc_easy": 2376, "arc_challenge": 1172}
    result = simple_evaluate(model=lm, tasks=list(expected), num_fewshot=0, log_samples=True)
    for task, count in expected.items():
        samples = result["samples"][task]
        if len(samples) != count or any(row["doc_id"] != i for i, row in enumerate(samples)):
            raise ValueError(f"Expected the full ordered {task} panel")
    return result


def broad_requests(payload, *, bare=False):
    """Only opaque IDs and user text cross the inference boundary."""
    rows = [line.split("\t") for line in payload.decode("utf-8").splitlines()]
    if any(len(row) != 2 or not row[1].strip() for row in rows):
        raise ValueError("Expected an ID and an unmodified request, without rubrics")
    if [key for key, _ in rows] != [f"b{i:02d}" for i in range(1, 65)]:
        raise ValueError("Expected the ordered 64 requests")
    if bare:
        return {key: request + "\n" for key, request in rows}
    return {key: "Question: " + request + "\nAnswer:" for key, request in rows}


def broad_answers(lm, requests):
    """Save full base-model trajectories including whitespace and the stop decision."""
    outputs = lm.first_line(list(requests.values()), total=128, skip_blank_lines=True)
    # All pieces containing LF in each pinned vocabulary, including merged pieces.
    line_breaks = (199, 649, 1319, 1936, 1990) if lm.vocab.eos == 0 else (201, 917)
    records = []
    for (key, prompt), row in zip(requests.items(), outputs, strict=True):
        ids = row["tokens"] + ([] if row["stop"] is None else [row["stop"]])
        prefix = lm.tok_encode(prompt)
        if not ids or len(prefix) + len(ids) > 128 or (row["stop"] is None and len(prefix) + len(ids) != 128):
            raise ValueError("Invalid completion length")
        first_lf = next((i for i, token in enumerate(ids, 1) if token in line_breaks), None)
        records.append(dict(id=key, prompt_ids=prefix, ids=ids, text=row["text"], end=row["reason"],
                            terminal_id=row["stop"], first_lf=first_lf))
    return dict(generated=len(records), context=128, policy="greedy-eos-or-lf-after-content", records=records)


class NativeLM(TemplateLM):
    def __init__(self, model, tokenizer, *, context, device, batch_size=1, tokenizer_id="tensor64-native",
                 vocab=None):
        super().__init__()
        if context < 1 or batch_size < 1:
            raise ValueError("context and batch_size must be positive")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.max_length = context
        self._device = torch.device(device)
        self.batch_size = batch_size
        self.tokenizer_id = tokenizer_id
        self.vocab = vocab

    @classmethod
    def from_export(cls, arm_dir, l1, export, tokenizer, *, device="cuda", batch_size=1, compass=False):
        from n1data.corpus import TOKENIZER_SHA
        from n1data.matched import vocabulary
        from n1stack.manifest import file_sha256
        from training.fit import load_trainer
        from training.identity import check_arm

        arm = check_arm(Path(arm_dir))
        recipe = arm["resolved"]
        vocab = vocabulary(recipe, compass=compass)
        sha = vocab.sha256 if vocab else TOKENIZER_SHA
        # A remote tokenizer may be streamed from its pinned snapshot without
        # materializing another tokenizer.json alongside the training pack.
        streamed = isinstance(tokenizer, bytes)
        observed = (subprocess.check_output(["zhash", "-"], input=tokenizer).decode().split()[0]
                    if streamed else file_sha256(Path(tokenizer)))
        if observed != sha:
            raise ValueError("Tokenizer differs from the native training tokenizer")
        state = torch.load(export, map_location="cpu", weights_only=True, mmap=True)
        if state.get("run_id") != arm["run_id"] or state.get("binding_sha") != arm["binding_sha"]:
            raise ValueError("Export does not belong to the resolved arm")

        env = dict(recipe["env"])
        if state.get("env", {}).get("T64_VOCAB_SIZE") != env.get("T64_VOCAB_SIZE"):
            raise ValueError("Export and resolved arm disagree on vocabulary size")
        tok = Tokenizer.from_str(tokenizer.decode("utf-8")) if streamed else Tokenizer.from_file(str(tokenizer))
        if vocab and (tok.get_vocab_size(with_added_tokens=True) != vocab.size
                      or tok.decode([vocab.lf], skip_special_tokens=False) != "\n"):
            raise ValueError("Tokenizer does not implement the matched ID map")
        for flag in ("FLEX_ATTN", "COMPILE_ATTN", "COMPILE_ROUTE", "COMPILE_TAIL", "COMPILE_VISIT", "ROUTE_ALL"):
            env[f"T64_{flag}"] = "0"
        dev = torch.device(device)
        lib = load_trainer(Path(l1), env, cpu=dev.type == "cpu", trainer_commit=recipe["model"]["commit"])
        context = recipe["data"]["context"]
        if lib.model.CONTEXT != context:
            raise ValueError("Resolved context differs from the native model")
        model = lib.model.R1(gqa=True, grouped=dev.type == "cuda", backend="torch")
        # Original S1 ties its 2048-row embedding directly to the output.
        # Later S1 versions declare usable IDs separately from aligned rows.
        if vocab:
            assigned = lib.model.VOCAB if hasattr(lib.model, "VOCAB") else model.embedding.num_embeddings
            if assigned != vocab.size:
                raise ValueError("Native model vocabulary differs from the matched tokenizer")
        model.load_state_dict(state["model"], strict=True)
        return cls(model.to(dev), tok, context=context, device=dev, batch_size=batch_size,
                   tokenizer_id=f"tensor64-{sha}", vocab=vocab)

    @property
    def eot_token_id(self):
        return self.vocab.eos if self.vocab else 0

    @property
    def device(self):
        return self._device

    @property
    def tokenizer_name(self):
        return self.tokenizer_id

    def tok_encode(self, string, add_special_tokens=None, **kwargs):
        ids = self.tokenizer.encode(string, add_special_tokens=bool(add_special_tokens)).ids
        v = self.vocab
        if v and any(i in (v.pad, v.bos, v.eos) or i >= v.size for i in ids):
            raise ValueError("Expected plain text without reserved boundary IDs")
        return ids

    def _encode_pair(self, context, continuation):
        prefix, target = super()._encode_pair(context, continuation)
        if prefix + target != self.tok_encode(context + continuation):
            raise ValueError("Context is not a token prefix of the joined continuation")
        return prefix, target

    def _logits(self, inputs):
        ids = torch.zeros((len(inputs), max(map(len, inputs))), dtype=torch.long, device=self.device)
        segment = torch.full_like(ids, -1)
        for i, sequence in enumerate(inputs):
            ids[i, :len(sequence)] = torch.as_tensor(sequence, dtype=torch.long, device=self.device)
            segment[i, :len(sequence)] = 0
        pos = torch.arange(ids.shape[1], device=self.device).expand_as(ids)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            return self.model(ids, segment, pos)[0]

    @torch.inference_mode()
    def first_line(self, prompts, cap=40, *, total=None, skip_blank_lines=False):
        """Greedy completions. With total, each prompt gets its own remaining positions."""
        if total is not None:
            if not 1 < total <= self.max_length:
                raise ValueError("Invalid prompt plus reply budget")
            cap = total - 1
        if not self.vocab or cap < 1:
            raise ValueError("Use matched S1 text prompts and a positive piece cap")
        result = []
        for start in range(0, len(prompts), self.batch_size):
            live = [self.tok_encode(text) for text in prompts[start:start + self.batch_size]]
            if any(not seq or (len(seq) >= total if total else len(seq) + cap - 1 > self.max_length)
                   for seq in live):
                raise ValueError("Expected a nonempty prompt and room for the full answer")
            pending = list(range(len(live)))
            batch = [dict(text="", tokens=[], stop=None, reason="cap") for _ in live]
            for _ in range(cap):
                inputs = [live[i] for i in pending]
                logits = self._logits(inputs)
                choices = logits[range(len(inputs)), [len(seq) - 1 for seq in inputs]].argmax(-1).tolist()
                del logits
                keep = []
                for i, token in zip(pending, choices, strict=True):
                    row = batch[i]
                    if token == self.eot_token_id:
                        row.update(stop=token, reason="eos")
                        continue
                    # Decode together so byte-fallback pieces can resolve across tokens.
                    text = self.tokenizer.decode(row["tokens"] + [token], skip_special_tokens=False)
                    # Whitespace before the first content is still part of the generated trajectory.
                    offset = len(text) - len(text.lstrip()) if skip_blank_lines else 0
                    lf = text.find("\n", offset)
                    row["text"] = text if lf < 0 else text[:lf]
                    if lf >= 0:
                        row.update(stop=token, reason="lf")
                        continue
                    row["tokens"].append(token)
                    live[i].append(token)
                    if total is None or len(live[i]) < total:
                        keep.append(i)
                pending = keep
                if not pending:
                    break
            result.extend(batch)
        return result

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
            logits = self._logits(inputs)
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
