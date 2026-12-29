"""Score the 12,288 T1 parent or either short-answer child with two tied tables."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import time

import torch
from tokenizers import Tokenizer


CODEC = "e2be5ae6c488bf77acd68ab2444f4aec21b8ea840e602a7fdd9346b4d44b0ef0"
WRX_LIB = "8b7f59d14ec263a95a49db9bb5d3239bf62ea1d1e52550db5e67e62754451d71"
SAVED = "16e6ce130c39d5d7356d13caadd3fcea574b0cd078f0cfcd868866d8ab83b023"
SHORT_SAVED = "c57b52eb646881d004e07a3ec95cd98011667a9716e0fce7d01f2d0e69132bea"
COMPARATORS = {
    "control": SAVED,
    "short": SHORT_SAVED,
    "short-kd": "b25cb1479fb26eb60d5f78bee7d18b8b328619a996fabeb5ae6f0c7bed1210fa",
}


def short_weights(child, parent, saved, arm="short"):
    recipe = child["adaptation"]
    if (child["parent"] != parent or saved["comparator_zhash"] != SAVED
            or json.loads(json.dumps(recipe)) != saved["adaptation"]
            or recipe["arm"] != arm or recipe["updates"] != 325):
        raise ValueError(f"{arm} child must match its saved answer run and 1323 parent")
    return child["model"]


class Routes:
    """Record the actual top-k argument consumed by each expert module."""

    def __init__(self, prompts):
        self.names = {tuple(ids): name for name, ids in prompts.items()}
        if len(self.names) != len(prompts):
            raise ValueError("Ambiguous prompt prefix")
        self.pending = {}
        self.positions = {}
        self.previous = {}
        self.drift = {}
        self.layers = {}

    def hook(self, layer):
        def capture(module, args):
            if layer in self.layers:
                raise ValueError("Duplicate layer visit")
            self.layers[layer] = args[1].detach()
        return capture

    def collect(self, rows, tokens):
        n, p = len(rows), len(rows[0])
        if set(self.layers) != set(range(12)):
            raise ValueError("Missing expert call")
        ranks = torch.stack([self.layers[i] for i in range(12)], dim=1)
        self.layers.clear()
        if ranks.shape != (n*p, 12, 4):
            raise ValueError("Unexpected top-k tensor")
        ranks = ranks.reshape(n, p, 12, 4).cpu()
        if ranks.min() < 0 or ranks.max() >= 24:
            raise ValueError("Invalid expert ID")
        for row, token, current in zip(rows, tokens, ranks, strict=True):
            key = tuple(row)
            name = self.pending.pop(key, None)
            if name is None:
                name = self.names[key]
                if name in self.positions:
                    raise ValueError("Repeated prefill")
                self.positions[name] = current.tolist()
                self.drift[name] = [0]
            else:
                # Count changed (position, layer) rank vectors vs previous forward.
                changed = (current[:-1] != self.previous[name]).any(-1)
                self.drift[name].append(int(changed.sum()))
                self.positions[name].append(current[-1].tolist())
            self.previous[name] = current
            self.pending[key + (token,)] = name

    def finish(self, records):
        for r in records:
            name = r["id"]
            if (self.pending.pop(tuple(r["prompt_ids"] + r["ids"])) != name
                    or len(self.positions[name]) != len(r["prompt_ids"]) + len(r["ids"]) - 1
                    or len(self.drift[name]) != len(r["ids"])):
                raise ValueError("Route trajectory differs from stop record")
        if self.pending or len(records) != len(self.names):
            raise ValueError("Incomplete panel")
        return dict(routes=self.positions, route_revisions=self.drift,
                    route_changed_rows=sum(map(sum, self.drift.values())),
                    route_scope="GPU full prefixes, all prefill rows then each new input, no pruning",
                    route_revision_unit="prior position-layer rank vectors changed vs preceding forward")


def score(model, base, tok, prompts):
    routes = Routes(prompts)

    @torch.inference_mode()
    def predict(rows):
        inputs = torch.tensor(rows, dtype=torch.long, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs, use_cache=False, logits_to_keep=1).logits
        tokens = logits[:, -1].argmax(-1).tolist()
        routes.collect(rows, tokens)
        return tokens

    with ExitStack() as hooks:
        for i, layer in enumerate(model.model.layers):
            h = layer.mlp.experts.register_forward_pre_hook(routes.hook(i))
            hooks.callback(h.remove)
        records = base["generate"](tok, prompts, predict)
    return dict(records=records, **routes.finish(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "engine", "codec", "checkpoint", "saved", "output", "tokenizer", "prompts", "ggml"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--step", type=int, choices=[12288], required=True)
    parser.add_argument("--arm", choices=COMPARATORS, required=True)
    parser.add_argument("--adapted", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if (args.arm != "control") != (args.adapted is not None):
        parser.error("Supply --adapted only for short and short-kd, where it is required")
    if args.device != ("cpu" if args.preflight else "cuda") or args.output.exists():
        parser.error("Use CPU for preflight, CUDA for scoring and a fresh output directory")

    raw = args.codec.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != CODEC:
        raise ValueError("Unexpected reference codec")
    weights = {"__name__": "compact_eval"}
    exec(compile(raw, str(args.codec), "exec"), weights)
    weights["LIB"] = WRX_LIB
    codec = weights["ReferenceCodec"](args.ggml)
    base = weights["load_source"](args.base, weights["EVAL"], "broad64")
    engine = weights["load_source"](args.engine, base["ENGINE"], "engine")
    tok = Tokenizer.from_str(base["checked"](args.tokenizer.read_bytes(), base["PYRA"]).decode())
    prompts = base["render"](args.prompts.read_bytes(), tok)
    comparator = COMPARATORS[args.arm]
    saved = json.loads(base["checked"](args.saved.read_bytes(), comparator))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    identity = base["checkpoint_identity"](state)
    if (identity != saved["checkpoint"] or identity["step"] != args.step
            or state["recipe"]["engine"] != base["ENGINE"]
            or [(r["id"], r["prompt_ids"]) for r in saved["records"]] != list(prompts.items())):
        raise ValueError("Not the 1323 checkpoint and panel")
    model = engine["build"](False, args.device, vocab_size=16384, bos_token_id=None).eval()
    model.config.pad_token_id = 0
    if args.adapted:
        parent = dict(step=args.step, revision=state["revision"], source=state["source_sha256"],
                      engine=base["ENGINE"], tokenizer=base["PYRA"], checkpoint=str(args.checkpoint))
        del state
        child = torch.load(args.adapted, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(short_weights(child, parent, saved, args.arm), strict=True)
        del child
    else:
        model.load_state_dict(state["model"], strict=True)
        del state
    _, tied = weights["selected"](model)
    if args.preflight:
        Routes(prompts)
        for kind in ("q4_k", "q6_k"):
            codec.roundtrip(tied[:1], kind)
        print(json.dumps(dict(step=args.step, prompts=len(prompts), layers=len(model.model.layers))))
        return

    args.output.mkdir()
    master = tied.detach().cpu()
    for i, kind in enumerate(("q6_k", "q4_k")):
        start = time.monotonic()
        quant = weights["transform"](model, codec, kind, body=i == 0, tied_master=master)
        torch.cuda.synchronize()
        quant_seconds = time.monotonic() - start
        start = time.monotonic()
        result = score(model, base, tok, prompts)
        result.update(checkpoint=identity, panel_sha256=base["PROMPTS"], tokenizer_sha256=base["PYRA"],
                      precision="bf16", context=base["CONTEXT"], generated=len(result["records"]),
                      policy=saved["policy"], quantization=quant, compact_tied=kind.replace("_k", "_K"),
                      quant_seconds=quant_seconds, decode_seconds=time.monotonic()-start)
        if args.adapted:
            result.update(adaptation=saved["adaptation"], comparator_zhash=comparator)
        with (args.output / f"{kind}-tied.json").open("x") as f:
            json.dump(result, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        print(kind, result["generated"], result["route_changed_rows"], flush=True)


if __name__ == "__main__":
    main()
