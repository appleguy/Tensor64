"""Compare an extractive pointer with an equal-size answer adapter on frozen S1 features.

Fit in memory. Held prompts supply neither answer boundaries nor alternative labels.
The adapter uses the normal KLM vocabulary and the same free generation protocol.
"""
from collections import Counter
import json
import time

import torch
from torch import nn
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from experiments.evidence_practice import digest

SEED = 181218
RANK = 16
LIMIT = 88
SPAN = 12
EPOCHS = 8
BATCH = 32
RATE = 0.003
ABSTAIN = "Unknown"


class FinalInput(TorchFunctionMode):
    """Read the pre-projection tensor without changing the model or global functions."""
    def __init__(self, table):
        super().__init__()
        self.table = table
        self.state = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.linear and len(args) >= 2 and args[1] is self.table:
            if self.state is not None:
                raise RuntimeError("Multiple tied readouts")
            self.state = args[0]
        return func(*args, **(kwargs or {}))


@torch.no_grad()
def frozen(lm, inputs):
    with FinalInput(lm.model.embedding.weight) as tap:
        logits = lm._logits(inputs)
    if tap.state is None or tap.state.shape[:2] != logits.shape[:2]:
        raise RuntimeError("Missing native pre-projection state")
    return tap.state.float(), logits


def parse_prompt(lm, prompt):
    passage, sep, tail = prompt.partition("\nQuestion: ")
    question, end, rest = tail.partition("\nAnswer:")
    if not (passage and sep and question and end) or rest:
        raise ValueError("Expected passage, question and answer cue")
    encoding = lm.tokenizer.encode(prompt, add_special_tokens=False)
    tokens, offsets = encoding.ids, encoding.offsets
    if len(tokens) > LIMIT or tokens != lm.tok_encode(prompt):
        raise ValueError("Invalid prompt or insufficient room for a complete reply")
    start = len(passage + sep)
    memory = [i for i, (a, b) in enumerate(offsets) if a < b <= len(passage)]
    query = [i for i, (a, b) in enumerate(offsets) if a < start + len(question) and b > start]
    if not query or not memory or memory != list(range(len(memory))):
        raise ValueError("Could not separate evidence from question")
    return dict(ids=tokens, passage=passage, offsets=offsets[:len(memory)], query=query)


def targets(lm, prompt, answer, parsed):
    """Derive supervision from practice strings only. Index zero is the null span."""
    first = last = 0
    if answer is not None:
        passage = parsed["passage"]
        if not answer or passage.count(answer) != 1:
            raise ValueError("Expected one occurrence of the training answer")
        left = passage.index(answer)
        right = left + len(answer)
        offsets = parsed["offsets"]
        hit = [i for i, (a, b) in enumerate(offsets) if a < right and b > left]
        if not hit or len(hit) > SPAN or passage[offsets[hit[0]][0]:offsets[hit[-1]][1]].strip() != answer:
            raise ValueError("Training answer does not align with a complete token span")
        first, last = hit[0] + 1, hit[-1] + 1
    prefix = parsed["ids"]
    ids = lm.tok_encode(prompt + " " + (answer or ABSTAIN))
    if ids[:len(prefix)] != prefix or len(ids) <= len(prefix) or len(ids) + 1 > 128:
        raise ValueError("Bad reply boundary")
    return (first, last), ids, ids[len(prefix):] + [lm.eot_token_id]


class Pointer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, RANK, bias=False)
        self.keys = nn.Linear(width, RANK * 2, bias=False)

    def forward(self, memory, question, lengths):
        q = self.query(question)
        keys = self.keys(memory).unflatten(-1, (2, RANK))
        scores = (keys * q[:, None, None, :]).sum(-1) / RANK**0.5
        invalid = torch.arange(memory.size(1), device=memory.device)[None, :] >= lengths[:, None]
        return F.pad(scores.masked_fill(invalid[..., None], -torch.inf), (0, 0, 1, 0))


def legal_pairs(scores):
    """The same contiguous spans and null pair compete during training and decoding."""
    size = scores.shape[1]
    start = torch.arange(size, device=scores.device)[:, None]
    delta = start.T - start
    valid = ((start > 0) & (delta >= 0) & (delta < SPAN)) | ((start == 0) & (delta == 0))
    joint = scores[:, :, 0, None] + scores[:, None, :, 1]
    return joint.masked_fill(~valid, -torch.inf).flatten(1)


def select(scores):
    size = scores.shape[1]
    best = legal_pairs(scores).argmax(-1)
    return list(zip((best // size).tolist(), (best % size).tolist()))


def extract(parsed, pair):
    i, j = pair
    if (i, j) == (0, 0):
        return None
    offsets = parsed["offsets"]
    return parsed["passage"][offsets[i-1][0]:offsets[j-1][1]].strip()


def adapter(width):
    # 512 x 24 x 2 parameters, the same count as the three 512 x 16 projections.
    rank = RANK * 3 // 2
    net = nn.Sequential(nn.Linear(width, rank, bias=False), nn.SiLU(), nn.Linear(rank, width, bias=False))
    nn.init.zeros_(net[-1].weight)
    return net


def adjust(model, hidden, logits, table):
    delta = F.linear(model(hidden), table)
    # Preserve the native PAD/BOS and padded vocabulary exclusions.
    return logits + delta.masked_fill(logits == torch.finfo(logits.dtype).min, 0.)


@torch.no_grad()
def features(lm, records, parsed):
    """Keep prompt states separate from teacher-forced answer states used only for CE."""
    memories, questions, lengths, bounds, states, vocab_logits, replies = [], [], [], [], [], [], []
    for begin in range(0, len(parsed), lm.batch_size):
        group = parsed[begin:begin + lm.batch_size]
        hidden, _ = frozen(lm, [p["ids"] for p in group])
        for x, p in zip(hidden, group, strict=True):
            n = len(p["offsets"])
            lengths.append(n)
            memories.append(F.pad(x[:n], (0, 0, 0, LIMIT - n)))
            questions.append(x[p["query"]].mean(0))
    for begin in range(0, len(records), lm.batch_size):
        batch = records[begin:begin + lm.batch_size]
        examples = [targets(lm, r["prompt"], r["answer"], parsed[begin + i])
                    for i, r in enumerate(batch)]
        hidden, logits = frozen(lm, [ids for _, ids, _ in examples])
        for i, (span, ids, y) in enumerate(examples):
            bounds.append(span)
            positions = slice(len(ids) - len(y), len(ids))
            states.append(hidden[i, positions].clone())
            vocab_logits.append(logits[i, positions].clone())
            replies.append(torch.tensor(y, device=lm.device))
    padded = nn.utils.rnn.pad_sequence
    return (torch.stack(memories), torch.stack(questions), torch.tensor(lengths, device=lm.device),
            torch.tensor(bounds, device=lm.device), padded(states, batch_first=True),
            padded(vocab_logits, batch_first=True), padded(replies, batch_first=True, padding_value=-100))


def fit(data, table, epochs=EPOCHS):
    memory, query, lengths, endpoints, x, base, y = data
    count, width = len(y), x.shape[-1]
    pointer, decoder = Pointer(width).to(x.device), adapter(width).to(x.device)
    optim = torch.optim.AdamW([*pointer.parameters(), *decoder.parameters()], lr=RATE, weight_decay=0.01)
    losses = []
    for epoch in range(epochs):
        totals = torch.zeros(2, device=x.device)
        for idx in torch.randperm(count, device=x.device).split(BATCH):
            scores = pointer(memory[idx], query[idx], lengths[idx])
            pair = endpoints[idx, 0] * scores.size(1) + endpoints[idx, 1]
            span_loss = (F.cross_entropy(legal_pairs(scores), pair)
                         + F.cross_entropy(scores, endpoints[idx])) / 2
            pred = adjust(decoder, x[idx], base[idx], table)
            token_losses = F.cross_entropy(pred.transpose(1, 2), y[idx], reduction="none")
            ce = (token_losses.sum(1) / (y[idx] != -100).sum(1)).mean()
            optim.zero_grad(set_to_none=True)
            (span_loss + ce).backward()
            optim.step()
            totals += torch.stack((span_loss.detach(), ce.detach())) * len(idx)
        if not totals.isfinite().all():
            raise RuntimeError("Nonfinite readout loss")
        losses.append((totals / count).tolist())
    return pointer.eval(), decoder.eval(), losses


def free_answers(lm, decoder, table, prompts):
    from experiments.native_lm_eval import NativeLM

    class Adapted(NativeLM):
        def _logits(self, inputs):
            states, logits = frozen(lm, inputs)
            return adjust(decoder, states, logits, table)

    reader = Adapted(lm.model, lm.tokenizer, context=lm.max_length, device=lm.device,
                     batch_size=lm.batch_size, vocab=lm.vocab)
    return reader.first_line(prompts, cap=40)


def compare(lm, payload, sha):
    if digest(payload) != sha or lm.vocab.size != 4100:
        raise ValueError("Expected the selected fixture and KLM 4K")
    rows = [json.loads(line) for line in payload.splitlines()]
    if (Counter(r["split"] for r in rows) != dict(train=768, dev=128, prose=64, relation=64, absent=64)
            or len({r["prompt"] for r in rows}) != len(rows)):
        raise ValueError("Expected disjoint training and held prompts")
    train = [r for r in rows if r["split"] == "train"]
    held = [r for r in rows if r["split"] != "train"]
    torch.manual_seed(SEED)
    lm.model.requires_grad_(False)
    table = lm.model.embedding.weight.detach().float()
    parsed = [parse_prompt(lm, row["prompt"]) for row in train + held]
    started = time.monotonic()
    data = features(lm, train, parsed)
    pointer, decoder, losses = fit(data, table)
    memory, query, lengths = data[:3]
    start = len(train)
    with torch.no_grad():
        fixed = query[:start].mean(dim=0, keepdim=True).expand_as(query[start:])
        picked = select(pointer(memory[start:], query[start:], lengths[start:]))
        control = select(pointer(memory[start:], fixed, lengths[start:]))
        generated = free_answers(lm, decoder, table, [r["prompt"] for r in held])
    results = []
    for row, p, choice, constant, answer in zip(held, parsed[start:], picked, control, generated, strict=True):
        results.append(dict(split=row["split"], id=row["id"], prompt_tokens=len(p["ids"]),
                            span=extract(p, choice), constant=extract(p, constant), adapter=answer))
    return dict(records=results, generated=len(generated), panel_sha256=sha, seed=SEED, rank=RANK, span_limit=SPAN,
                span_objective="mean of legal joint CE and mean endpoint CE",
                batch=BATCH, epochs=EPOCHS, lr=RATE, abstain=ABSTAIN, train_rows=start,
                span_parameters=sum(p.numel() for p in pointer.parameters()),
                adapter_parameters=sum(p.numel() for p in decoder.parameters()),
                training_losses=losses, seconds=time.monotonic() - started)

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.51.6
