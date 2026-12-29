"""Score the 12,288 T1 parent or either short-answer child with two tied tables."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import time

import torch
from tokenizers import Tokenizer
from transformers import DynamicCache


CODEC = "e2be5ae6c488bf77acd68ab2444f4aec21b8ea840e602a7fdd9346b4d44b0ef0"
WRX_LIB = "8b7f59d14ec263a95a49db9bb5d3239bf62ea1d1e52550db5e67e62754451d71"
SAVED = "16e6ce130c39d5d7356d13caadd3fcea574b0cd078f0cfcd868866d8ab83b023"
SHORT_SAVED = "c57b52eb646881d004e07a3ec95cd98011667a9716e0fce7d01f2d0e69132bea"
COMPARATORS = {
    "control": SAVED,
    "short": SHORT_SAVED,
    "short-kd": "b25cb1479fb26eb60d5f78bee7d18b8b328619a996fabeb5ae6f0c7bed1210fa",
}
CACHED_TABLE = {"short": "q6_k", "short-kd": "q4_k"}


def candidate_layout(table):
    """V8 slab geometry from codesign/event_sim/v8_packed_schedule.py, no placement."""
    def bands(rows, cols=768, height=64, tile=1184):
        groups = []
        for start in range(0, rows, height):
            n = min(height, rows-start)
            valid = n // 8 * (cols // 256) * tile
            if groups and groups[-1]["rows"] == n:
                groups[-1]["count"] += 1
            else:
                groups.append(dict(row_start=start, count=1, rows=n, cols=cols,
                                   valid_bytes=valid, padded_bytes=(valid+511)//512*512))
        return groups

    height, tile = {"q6_k": (104, 1680), "q4_k": (128, 1184)}[table]
    return dict(scope="projected V8-format bands per matrix, bytes per band, no placement",
                sector_bytes=512, per_layer=dict(q=bands(768), k=bands(256),
                v=bands(256), o=bands(768)), per_expert=dict(gate=bands(512),
                up=bands(512), down=bands(768, 512)), head=bands(16384, 768, height, tile),
                embedding=dict(tiles_per_row=3, tile_bytes=tile, shared_with="head"))


def profile_widths(profile):
    return {"early4": [4]*6 + [2]*6, "late4": [2]*6 + [4]*6}[profile]


def short_weights(child, parent, saved, arm="short", fanout=4, profile=None):
    recipe = child["adaptation"]
    expected = dict(saved["adaptation"])
    if profile:
        expected.update(profile=profile, layer_fanout=profile_widths(profile))
    if fanout != 4:
        expected["fanout"] = fanout
        if arm == "short-kd":
            control = profile or f"k{fanout}"
            expected["teacher"] = dict(expected["teacher"], control_job=f"t1-12288-short-{control}-20261229")
    if (child["parent"] != parent or saved["comparator_zhash"] != SAVED
            or json.loads(json.dumps(recipe)) != expected
            or recipe["arm"] != arm or recipe["updates"] != 325):
        raise ValueError(f"{arm} child must match its saved answer run and 1323 parent")
    return child["model"]


class Routes:
    """Record the actual top-k argument consumed by each expert module."""

    def __init__(self, prompts, cached=False, fanout=4, profile=None):
        self.cached = cached
        self.fanout = fanout
        self.widths = profile_widths(profile) if profile else [fanout] * 12
        if sum(self.widths) != 12*fanout or (profile and not cached):
            raise ValueError("Layer profile requires matched-budget cached scoring")
        self.decisions = {}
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

    def collect(self, rows, tokens, before=0):
        n, p = len(rows), len(rows[0]) - before
        if set(self.layers) != set(range(12)):
            raise ValueError("Missing expert call")
        if any(self.layers[i].shape != (n*p, k) for i,k in enumerate(self.widths)):
            raise ValueError("Unexpected top-k tensor")
        ranks = torch.cat([self.layers[i] for i in range(12)], dim=1).view(n,p,-1).cpu()
        self.layers.clear()
        if ranks.min() < 0 or ranks.max() >= 24:
            raise ValueError("Invalid expert ID")
        # No dummy expert IDs. Cached positions contain exactly the ranks consumed.
        if self.cached:
            layers = [layer.tolist() for layer in ranks.split(self.widths, dim=-1)]
            ranks = [[list(pos) for pos in zip(*batch, strict=True)]
                     for batch in zip(*layers, strict=True)]
        else:
            ranks = ranks.view(n, p, 12, self.fanout)
        for row, token, current in zip(rows, tokens, ranks, strict=True):
            key = tuple(row)
            name = self.pending.pop(key, None)
            if name is None:
                name = self.names[key]
                if name in self.positions:
                    raise ValueError("Repeated prefill")
                self.positions[name] = current if self.cached else current.tolist()
                self.drift[name] = [0]
                self.decisions[name] = []
            elif self.cached:
                if p != 1 or before != len(self.positions[name]):
                    raise ValueError("Invalid incremental route position")
                self.positions[name].append(current[0])
            else:
                # Count changed (position, layer) rank vectors vs previous forward.
                changed = (current[:-1] != self.previous[name]).any(-1)
                self.drift[name].append(int(changed.sum()))
                self.positions[name].append(current[-1].tolist())
            if self.cached:
                self.decisions[name].append(dict(position=len(row)-1, input_id=row[-1],
                    output_id=token, kv_before=before, kv_after=len(row)))
            else:
                self.previous[name] = current
            self.pending[key + (token,)] = name

    def finish(self, records):
        for r in records:
            name = r["id"]
            if (self.pending.pop(tuple(r["prompt_ids"] + r["ids"])) != name
                    or len(self.positions[name]) != len(r["prompt_ids"]) + len(r["ids"]) - 1
                    or len((self.decisions if self.cached else self.drift)[name]) != len(r["ids"])):
                raise ValueError("Route trajectory differs from stop record")
        if self.pending or len(records) != len(self.names):
            raise ValueError("Incomplete panel")
        if self.cached:
            return dict(routes=self.positions, decisions=self.decisions, cached=True,
                        route_scope="GPU prefill and incremental inputs, all layers, no pruning")
        return dict(routes=self.positions, route_revisions=self.drift,
                    route_changed_rows=sum(map(sum, self.drift.values())),
                    route_scope="GPU full prefixes, all prefill rows then each new input, no pruning",
                    route_revision_unit="prior position-layer rank vectors changed vs preceding forward")


class HalfStorage(DynamicCache):
    """Store half precision only. Return FP32 like the original T1 DynamicCache."""

    def __init__(self, config, audit):
        super().__init__(config=config)
        self.audit = audit

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        # Keep autocast outside the storage boundary. The original key is
        # post-RoPE FP32 and the original cache promotes V to the key dtype.
        if key_states.dtype != torch.float32:
            raise ValueError("Expected T1 FP32 post-rotation keys")
        with torch.autocast(key_states.device.type, enabled=False):
            super().update(key_states.half(), value_states.half(), layer_idx, *args, **kwargs)
            layer = self.layers[layer_idx]
            result = []
            for role, source, stored in (("key", key_states, layer.keys),
                                         ("value", value_states, layer.values)):
                if stored.dtype != torch.float16:
                    raise ValueError("Cache did not retain FP16 storage")
                expanded = stored.float()
                result.append(expanded)
                actual = expanded[..., -source.shape[-2]:, :]
                raw = source.float()
                counters = torch.stack((
                    (actual != raw).sum(),
                    (actual != raw.half().float()).sum(),
                    (~torch.isfinite(actual)).sum(),
                    (actual.bfloat16() != raw.bfloat16()).sum(),
                ))
                entry = self.audit.setdefault(role, dict(source=str(source.dtype),
                    returned=str(expanded.dtype), written=0, counters=torch.zeros_like(counters)))
                if str(source.dtype) != entry["source"]:
                    raise ValueError("KV input precision changed")
                entry["written"] += raw.numel()
                entry["counters"] += counters
            return tuple(result)


def storage_report(audit, expected):
    report = {}
    for role in ("key", "value"):
        item = audit[role]
        changed, mismatch, nonfinite, bf16_changed = item["counters"].tolist()
        if mismatch or nonfinite or item["written"] != expected:
            raise ValueError(f"Invalid {role} cache write history")
        report[role] = dict(source=item["source"], returned=item["returned"],
                            written=expected, changed=changed, roundtrip_mismatch=mismatch,
                            nonfinite=nonfinite, changed_at_bf16=bf16_changed)
    return report


class Incremental:
    """Select the surviving rows from the previous equal-length batch."""

    def __init__(self, kv_fp16=False):
        self.audit = {} if kv_fp16 else None
        self.cache = None
        self.live = {}
        self.precision = None

    def forward(self, model, rows, device):
        indices = [self.live.get(tuple(r)) for r in rows]
        if all(i is None for i in indices):
            self.cache = (DynamicCache(config=model.config) if self.audit is None
                          else HalfStorage(model.config, self.audit))
            inputs = rows
        else:
            if None in indices or len(set(indices)) != len(rows):
                raise ValueError("Mixed prefill and decode or duplicate live row")
            if indices != list(range(len(self.live))):
                self.cache.batch_select_indices(torch.tensor(indices, device=device))
            inputs = [[r[-1]] for r in rows]
        before = self.cache.get_seq_length()
        if before + len(inputs[0]) != len(rows[0]):
            raise ValueError("Cache length differs from prefix")
        out = model(torch.tensor(inputs, dtype=torch.long, device=device),
                    past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        if out.past_key_values is not self.cache or len(self.cache.layers) != model.config.num_hidden_layers:
            raise ValueError("Missing layer cache")
        for layer in self.cache.layers:
            if layer.keys.shape != layer.values.shape or layer.keys.shape != (
                    len(rows), model.config.num_key_value_heads, len(rows[0]), model.config.head_dim):
                raise ValueError("Unexpected KV shape")
            precision = dict(key=str(layer.keys.dtype), value=str(layer.values.dtype))
            if self.precision is not None and self.precision != precision:
                raise ValueError("Cache precision changed")
            self.precision = precision
        tokens = out.logits[:, -1].argmax(-1).tolist()
        self.live = {tuple(r)+(t,): i for i,(r,t) in enumerate(zip(rows,tokens,strict=True))}
        return tokens, before


def score(model, base, tok, prompts, cached=False, kv_fp16=False, profile=None):
    routes = Routes(prompts, cached, model.config.num_experts_per_tok, profile)
    decoder = Incremental(kv_fp16) if cached else None

    @torch.inference_mode()
    def predict(rows):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if cached:
                tokens, before = decoder.forward(model, rows, "cuda")
            else:
                inputs = torch.tensor(rows, dtype=torch.long, device="cuda")
                logits = model(inputs, use_cache=False, logits_to_keep=1).logits
                tokens, before = logits[:, -1].argmax(-1).tolist(), 0
        routes.collect(rows, tokens, before)
        return tokens

    with ExitStack() as hooks:
        for i, layer in enumerate(model.model.layers):
            h = layer.mlp.experts.register_forward_pre_hook(routes.hook(i))
            hooks.callback(h.remove)
        records = base["generate"](tok, prompts, predict)
    result = dict(records=records, **routes.finish(records))
    if cached:
        result["kv_cache"] = dict(kind="DynamicCache", pruning=False, **decoder.precision)
    if kv_fp16:
        expected = sum(len(path) for path in result["routes"].values()) * 12 * 4 * 64
        result["kv_cache"].update(kind="HalfStorage", storage_audit=storage_report(decoder.audit, expected),
                                  write_policy="round new K and V before attention, widen reads to FP32")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "engine", "codec", "checkpoint", "saved", "output", "tokenizer", "prompts", "ggml"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--step", type=int, choices=[12288], required=True)
    parser.add_argument("--arm", choices=COMPARATORS, required=True)
    parser.add_argument("--adapted", type=Path)
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--kv-fp16", action="store_true")
    parser.add_argument("--fanout", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--profile", choices=("early4", "late4"))
    parser.add_argument("--tied", choices=("q4_k", "q6_k"),
                        help="Score just this tied table for a 36-visit FP16 cache run (default q6_k)")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.profile and (args.arm not in ("short", "short-kd") or args.fanout != 3):
        parser.error("Layer profiles require the mean-three short recipe")
    if args.fanout != 4 and not args.kv_fp16:
        parser.error("Reduced fanout requires the FP16 cache comparison")
    if args.kv_fp16 and not args.cached:
        parser.error("--kv-fp16 requires --cached")
    if args.cached and args.arm not in CACHED_TABLE:
        parser.error("Cached evaluation is defined for the two saved finalists")
    paired_tables = args.fanout == 2 and args.arm == "short-kd"
    if args.tied and args.fanout != 3:
        parser.error("--tied selects a single 36-visit table")
    if args.fanout == 3:
        kinds = (args.tied or "q6_k",)
    else:
        kinds = (CACHED_TABLE[args.arm],) if args.cached and not paired_tables else ("q6_k", "q4_k")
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
    if args.fanout != 4:
        model.config.num_experts_per_tok = model.num_experts_per_tok = args.fanout
        widths = profile_widths(args.profile) if args.profile else [args.fanout]*12
        for layer, width in zip(model.model.layers, widths, strict=True):
            layer.mlp.gate.top_k = layer.mlp.top_k = width
    if args.adapted and not (args.preflight and args.fanout != 4 and not args.adapted.exists()):
        parent = dict(step=args.step, revision=state["revision"], source=state["source_sha256"],
                      engine=base["ENGINE"], tokenizer=base["PYRA"], checkpoint=str(args.checkpoint))
        del state
        child = torch.load(args.adapted, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(short_weights(child, parent, saved, args.arm, args.fanout, args.profile), strict=True)
        recipe = child["adaptation"]
        del child
    else:
        model.load_state_dict(state["model"], strict=True)
        del state
    _, tied = weights["selected"](model)
    if args.preflight:
        observer = Routes(prompts, args.cached, args.fanout, args.profile)
        if args.fanout != 4:
            with ExitStack() as hooks, torch.inference_mode():
                for i, layer in enumerate(model.model.layers):
                    hooks.callback(layer.mlp.experts.register_forward_pre_hook(observer.hook(i)).remove)
                row = next(iter(prompts.values()))
                tokens, before = Incremental(True).forward(model, [row], "cpu")
                observer.collect([row], tokens, before)
            print("checked fanout", args.fanout, "using", "child" if args.adapted.exists() else "parent only")
        for kind in kinds:
            codec.roundtrip(tied[:1], kind)
        print(json.dumps(dict(step=args.step, prompts=len(prompts), layers=len(model.model.layers), tables=kinds)))
        return

    args.output.mkdir()
    master = tied.detach().cpu()
    for i, kind in enumerate(kinds):
        start = time.monotonic()
        quant = weights["transform"](model, codec, kind, body=i == 0, tied_master=master)
        torch.cuda.synchronize()
        quant_seconds = time.monotonic() - start
        start = time.monotonic()
        result = score(model, base, tok, prompts, args.cached, args.kv_fp16, args.profile)
        if args.cached:
            result["candidate_layout"] = candidate_layout(kind)
        result.update(checkpoint=identity, panel_sha256=base["PROMPTS"], tokenizer_sha256=base["PYRA"],
                      precision="bf16", context=base["CONTEXT"], generated=len(result["records"]),
                      policy=saved["policy"], quantization=quant, compact_tied=kind.replace("_k", "_K"),
                      quant_seconds=quant_seconds, decode_seconds=time.monotonic()-start)
        if args.adapted:
            result.update(adaptation=recipe, comparator_zhash=comparator)
        with (args.output / f"{kind}-tied.json").open("x") as f:
            json.dump(result, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        print(kind, result["generated"], result.get("route_changed_rows", "cached"), flush=True)


if __name__ == "__main__":
    main()
