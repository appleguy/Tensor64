"""Read-only question/answer assignment on paired Haidass training endpoints."""
import argparse
import csv
from dataclasses import asdict
import io
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from types import ModuleType

import numpy as np
import torch
from tokenizers import Tokenizer


RESULT = "c1207bff51354cdc78e698527ad0fc6d51249f95d0c791815f9fd47c57e71093"
ENDPOINTS = {
    4096: (1131, RESULT),
    16384: (1135, "d580cafb1c3ed8a51e7fe8280b7e1e71c002b4f39609c0722314897d845cd071"),
}
MEASURE = "fefdf39a8eed90856fcf41253f05822ef3c41e8ce3307a106e999d6bf757c527"
PYRA = "1a76cdfdfd51f95b8e70a60d9e7df3074a92b0f654d0cd4b6c40d28c77edf711"
FORMS = {"primary": "reworded", "held": "held"}
DOMAINS = ("fineweb", "dclm", "cosmopedia", "finephrase")


def checked(raw, expected):
    if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != expected:
        raise ValueError("Wrong input digest")
    return raw


def module(path, name, expected):
    mod = ModuleType(name)
    sys.modules[name] = mod
    exec(compile(checked(path.read_bytes(), expected), name + ".py", "exec"), mod.__dict__)
    return mod


class Reader:
    # measure checks the length after dropping the final label.
    max_length = 127

    def __init__(self, net, tokenizer, pkm):
        self.net, self.tokenizer, self.pkm = net, tokenizer, pkm
        self.longest = 0

    def tok_encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def _loglikelihood_tokens(self, requests):
        device = self.net.embed.weight.device
        for offset in range(0, len(requests), 16):
            batch = requests[offset:offset + 16]
            width = max(len(q) + len(a) for _, q, a in batch)
            self.longest = max(self.longest, width)
            if width > 128:
                raise ValueError("Question plus answer exceeds 128")
            x = torch.zeros(len(batch), width - 1, dtype=torch.long)
            rows, cols, ids = [], [], []
            for i, (_, q, a) in enumerate(batch):
                seq = (q + a)[:-1]
                x[i, :len(seq)] = torch.tensor(seq)
                rows.extend([i] * len(a))
                cols.extend(range(len(q) - 1, len(seq)))
                ids.extend(a)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = self.net(x.to(device), pkm=self.pkm)[0]
            chosen = logits[rows, cols].float().log_softmax(-1)
            terms = chosen.gather(1, torch.tensor(ids, device=device)[:, None]).squeeze(1)
            for score in terms.split([len(a) for _, _, a in batch]):
                yield float(score.sum()), False  # Only total log-likelihood is used.


def score(reader, measure, facts):
    gold = [row["answer"] for row in facts]
    result = {}
    for name, field in FORMS.items():
        texts = [f"Question: {row[field]}\nAnswer:" for row in facts]
        result[name] = measure.measure(reader, texts, gold)
    return result


def summarize(result):
    a, b = result["primary"], result["held"]
    paired = list(zip(a, b, strict=True))
    if any(x["ids"] != y["ids"] for x, y in paired):
        raise ValueError("Pair order changed")
    groups = dict(result, both_forms=None)
    out = {}
    for label, rows in groups.items():
        samples = [[r] for r in rows] if rows is not None else paired
        margins = [mean(x["margin_nats"] for x in group) for group in samples]
        out[label] = dict(
            positive=[g[0]["ids"] for g in samples if all(x["margin_nats"] > 0 for x in g)],
            both_prefer_own=[g[0]["ids"] for g in samples if all(x["both_prefer_own"] for x in g)],
            mean_pair_margin_nats=mean(margins), median_pair_margin_nats=median(margins))
    return out


def flips(before, after):
    result = {}
    for label, values in before.items():
        result[label] = {}
        for key in ("positive", "both_prefer_own"):
            x, y = set(values[key]), set(after[label][key])
            result[label][key] = dict(gained=sorted(y-x), lost=sorted(x-y), retained=sorted(x & y))
    return result


def original_order(batch, step):
    # 2eda2285b Stream.batch shuffles entire 2048-token rows after concatenating sources.
    order = np.random.default_rng(20261227 + step).permutation(128)
    return batch[:, np.argsort(order)]


def slices(raw, common):
    size = 3 * 128 * 2048 * 4
    def unpack(start, length, expected):
        data = checked(raw[start:start+length], expected)
        return torch.frombuffer(bytearray(data), dtype=torch.int32).view(3, -1, 2048)
    result = {}
    for i in (1, 32):
        batch = unpack((i-1)*size, size, common["train"][i-1])
        result[f"train_{i}"] = original_order(batch, i).split((58, 48, 14, 8), dim=1)
    result["held"] = unpack(32*size, size//4, common["held"]).split(8, dim=1)
    if json.loads(raw[32*size+size//4:]) != common["cursor_after_4096"]:
        raise ValueError("Different source cursor")
    return result


def familiarity(net, pilot, batches, pkm):
    results = {}
    for name, domains in batches.items():
        scores = {}
        for source, batch in zip(DOMAINS, domains, strict=True):
            x, y, reset = pilot.windows(batch.cuda(), 128)
            losses = []
            for u, v, z in zip(x.split(8), y.split(8), reset.split(8), strict=True):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = net(u, z, pkm=pkm)[0]
                    losses.append(torch.nn.functional.cross_entropy(logits.flatten(0, 1), v.flatten()))
            scores[source] = dict(targets=x.numel(), ce=float(torch.stack(losses).mean()))
        results[name] = dict(by_domain=scores, equal_domain_ce=mean(v["ce"] for v in scores.values()))
    return results


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    for key in ("model", "root", "measure", "facts", "pyra", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--step", type=int, choices=ENDPOINTS, default=4096)
    parser.add_argument("--batches", type=Path)
    parser.add_argument("--pilot", type=Path)
    args = parser.parse_args()
    job, digest = ENDPOINTS[args.step]
    if args.step == 4096 and not (args.batches and args.pilot):
        parser.error("Original familiarity comparison requires --batches and --pilot")
    if args.step != 4096 and (args.batches or args.pilot):
        parser.error("Stream familiarity is defined only for the original 4096-step inputs")
    if args.output.exists():
        raise FileExistsError(args.output)
    prior = json.loads(checked((args.root / "result.json").read_bytes(), digest))
    common = prior["common"]
    ref = module(args.model, "recurrent_moe", common["model_sha"])
    measure = module(args.measure, "fact_assignment", MEASURE)
    tsv = checked(args.facts.read_bytes(), measure.FACTS_SHA).decode()
    facts = list(csv.DictReader(io.StringIO(tsv, newline=""), delimiter="\t"))
    tokenizer = Tokenizer.from_str(checked(args.pyra.read_bytes(), PYRA).decode())
    if len(measure.PAIRS) != 43 or len({i for p in measure.PAIRS for i in p}) != 86:
        raise ValueError("Expected the disjoint question panel")
    if args.batches:
        pilot = module(args.pilot, "recurrent_pilot", common["pilot_sha"])
        batches = slices(args.batches.read_bytes(), common)
    arms = {}
    cfg = ref.Config.haidass()
    if asdict(cfg) != common["config"] or common["phrases"]:
        raise ValueError("Unexpected architecture")
    for name in ("off", "on"):
        state = torch.load(args.root / (name + ".pt"), map_location="cpu", mmap=True, weights_only=True)
        if state["step"] != args.step or state["identity"] != dict(common, pkm=name == "on"):
            raise ValueError("Wrong checkpoint")
        net = ref.RecurrentMoE(cfg, pkm=name == "on")
        net.load_state_dict(state["model"], strict=True)
        del state
        net.cuda().eval()
        net.head.weight = net.embed.weight
        for arm in (["off"] if name == "off" else ["on", "bypass"]):
            reader = Reader(net, tokenizer, arm == "on")
            rows = score(reader, measure, facts)
            summary = summarize(rows)
            print(arm, reader.longest, len(summary["both_forms"]["positive"]), flush=True)
            arms[arm] = dict(**rows, summary=summary, longest=reader.longest)
            if args.batches:
                losses = familiarity(net, pilot, batches, reader.pkm)
                reference = prior[name][-1]["held"]["128"]
                if arm == "bypass":
                    reference = reference["bypass"]
                arms[arm].update(familiarity=losses, held_ce_delta=losses["held"]["equal_domain_ce"]-reference["ce"])
            del reader
        del net
    changes = {a + "_to_" + b: flips(arms[a]["summary"], arms[b]["summary"])
               for a, b in (("off", "on"), ("bypass", "on"), ("off", "bypass"))}
    report = dict(job=job, step=args.step, source_result=digest, pyra=PYRA, measure=MEASURE,
                  facts=measure.FACTS_SHA, pairs=43, total_limit=128, precision="BF16, FP32 log-softmax",
                  arms=arms, flips=changes)
    with args.output.open("x") as out:
        json.dump(report, out, allow_nan=False)


if __name__ == "__main__":
    main()
