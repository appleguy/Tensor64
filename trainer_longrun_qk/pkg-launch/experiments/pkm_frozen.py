"""Frozen native, bypass, and permuted value-bank comparisons for Haidass and 507."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import io
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType
from unittest.mock import patch

import torch

MODEL = "5f318a341bb7aa7451489488afc6ae4249b88b275cd02e2bfc4f41bf5ef1c4af"
PILOT = "7b8a17a96bcc62ccb05aa10336b441315f6741de09297201ab498508e1e58435"
STREAM = "694f1f61fa1a3a90f2172aa95662bcf547c0818a29c46e538083e60a7fe0c95c"
EXPORT = "f73912128c0f1cb9ca3a943887a1721025650e22d788b5eb0db64771463e7a12"
SEED = 5


def module(path, name, pin):
    raw = path.read_bytes()
    actual = subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0]
    if actual != pin:
        raise ValueError(f"Wrong {name} source")
    mod = ModuleType(name)
    sys.modules[name] = mod
    exec(compile(raw, str(path), "exec"), mod.__dict__)
    return mod


def permutation(size, device):
    order = torch.randperm(size, generator=torch.Generator(device="cpu").manual_seed(SEED))
    mapped = torch.empty_like(order)
    mapped[order] = order.roll(1)
    return mapped.to(device)


class Meter:
    def __init__(self, heads, rows, device):
        self.picks = torch.zeros((heads, rows), device=device, dtype=torch.long)
        self.first = torch.zeros_like(self.picks)
        self.gates = torch.zeros(2, device=device, dtype=torch.float64)
        self.squares = torch.zeros(2, device=device, dtype=torch.float64)
        self.gate_elements = 0
        self.stream_elements = 0
        self.tokens = 0

    def record_rows(self, ids):
        ids = ids.reshape(-1, self.picks.shape[0], ids.shape[-1]).transpose(0, 1)
        self.tokens += ids.shape[1]
        for counts, selected in ((self.first, ids[..., 0]), (self.picks, ids.flatten(1))):
            counts.scatter_add_(1, selected, torch.ones_like(selected))

    def record_gate(self, sigmoids, actual):
        self.gates += torch.stack((sigmoids.float().sum(), actual.float().sum()))
        self.gate_elements += actual.numel()

    def record_stream(self, injected, residual):
        if injected.shape != residual.shape:
            raise ValueError("Injection must be measured at residual width")
        self.squares += torch.stack((injected.float().square().sum(), residual.float().square().sum()))
        self.stream_elements += residual.numel()

    @staticmethod
    def distribution(counts):
        n = int(counts.sum())
        used = counts[counts > 0].double()
        if not n:
            raise ValueError("No recorded PKM reads")
        prob = used / n
        return dict(picks=n, used=int(used.numel()), used_share=used.numel() / counts.numel(),
                    effective_row_share=float((-prob.dot(prob.log())).exp() / counts.numel()),
                    top1_row_share=float(prob.max()), top32_row_share=float(prob.topk(min(32, len(prob))).values.sum()))

    def report(self):
        first, picks = self.first.cpu(), self.picks.cpu()
        if not self.gate_elements or not self.stream_elements:
            raise ValueError("Missing gate or residual instrumentation")
        inject, residual = (self.squares.cpu() / self.stream_elements).sqrt().tolist()
        sigmoid, multiplier = (self.gates.cpu() / self.gate_elements).tolist()
        return dict(tokens=self.tokens, rows=picks.shape[-1],
                    first=self.distribution(first.sum(0)), all_picks=self.distribution(picks.sum(0)),
                    per_head=[dict(first=self.distribution(a), all_picks=self.distribution(b))
                              for a, b in zip(first, picks, strict=True)],
                    sigmoid_mean=sigmoid, gate_multiplier_mean=multiplier,
                    injected_rms=inject, residual_rms=residual, injected_over_residual=inject / residual)


@contextmanager
def haidass_meter(bank):
    meter = Meter(bank.heads, bank.values.num_embeddings, bank.keys.device)
    select, inject = bank.select, bank.inject

    def picks(query):
        scores, ids = select(query)
        meter.record_rows(ids)
        return scores, ids

    def injection(residual, read):
        result = inject(residual, read)
        meter.record_stream(result, residual)
        return result

    def gate(_, inputs, output):
        sigmoid = torch.sigmoid(output)
        meter.record_gate(sigmoid, sigmoid)

    bank.select, bank.inject = picks, injection
    hook = bank.gate.register_forward_hook(gate)
    try:
        yield meter
    finally:
        hook.remove()
        del bank.select, bank.inject


@contextmanager
def compass_meter(bank):
    pkm = sys.modules[type(bank).__module__]
    meters = [Meter(bank.heads, bank.n ** 2, bank.keys.device) for _ in range(bank.searches)]
    forward, pick, functional = bank.forward, bank.pick, pkm.F
    active = None
    residual = None

    class Functionals:
        def __getattr__(self, name):
            return getattr(functional, name)

        def silu(self, preactivation):
            actual = functional.silu(preactivation)
            active.record_gate(torch.sigmoid(preactivation), actual)
            return actual

        def pad(self, read, *args, **kwargs):
            injected = functional.pad(read, *args, **kwargs)
            active.record_stream(injected, residual)
            return injected

    def forward_and_measure(x, live, onto=None, search=0):
        nonlocal active, residual
        active = meters[search]
        residual = (x if onto is None else onto).flatten(0, 1)[live]
        try:
            return forward(x, live, onto=onto, search=search)
        finally:
            active = residual = None

    def pick_and_measure(q, k):
        rows, scores = pick(q, k)
        active.record_rows(rows)
        return rows, scores

    bank.forward, bank.pick, pkm.F = forward_and_measure, pick_and_measure, Functionals()
    try:
        yield meters
    finally:
        del bank.forward, bank.pick
        pkm.F = functional


@contextmanager
def compass_intervention(bank, mode):
    pkm = sys.modules[type(bank).__module__]
    if pkm.RF.PKM_SHUFFLE:
        raise ValueError("Expected an unshuffled native checkpoint")
    if mode == "bypass":
        bank.forward = lambda x, live, onto=None, search=0: x if onto is None else onto
    elif mode == "permuted":
        pkm.RF.PKM_SHUFFLE = True
    else:
        raise ValueError(mode)
    try:
        yield
    finally:
        if mode == "bypass":
            del bank.forward
        else:
            pkm.RF.PKM_SHUFFLE = False


@contextmanager
def compass_subset(bank, enabled):
    """Mask only the padded residual addend at a frozen PKM search site."""
    pkm = sys.modules[type(bank).__module__]
    forward, functional = bank.forward, pkm.F
    search_slot = None

    class Functionals:
        def __getattr__(self, name):
            return getattr(functional, name)

        def pad(self, read, *args, **kwargs):
            addend = functional.pad(read, *args, **kwargs)
            return addend if search_slot in enabled else torch.zeros_like(addend)

    def forward_with_mask(x, live, onto=None, search=0):
        nonlocal search_slot
        search_slot = search
        try:
            return forward(x, live, onto=onto, search=search)
        finally:
            search_slot = None

    bank.forward, pkm.F = forward_with_mask, Functionals()
    try:
        yield
    finally:
        del bank.forward
        pkm.F = functional


def haidass(args):
    ref = module(args.model, "recurrent_moe", MODEL)
    pilot = module(args.pilot, "recurrent_pilot", PILOT)
    raw = args.held.read_bytes()
    pilot.check(raw, pilot.HELD)
    held = torch.frombuffer(bytearray(raw), dtype=torch.int32).reshape(3, 32, 2048).cuda()
    cfg = ref.Config.haidass()
    reports = {}
    for root, step in ((args.parent, 4096), (args.continuation, 16384)):
        control = json.loads((root / "result.json").read_bytes())
        state = torch.load(root / "on.pt", map_location="cpu", mmap=True, weights_only=True)
        identity = state["identity"]
        if (state["step"] != step or identity != dict(control["common"], pkm=True)
                or identity["config"] != asdict(cfg) or identity["phrases"]
                or identity["held"] != pilot.HELD or identity["model_sha"] != MODEL
                or identity["pilot_sha"] != PILOT or len(identity["train"]) != step // 128
                or control["on"][-1]["step"] != step):
            raise ValueError(f"Wrong Haidass checkpoint for {step}")
        net = ref.RecurrentMoE(cfg, pkm=True)
        net.load_state_dict(state["model"], strict=True)
        del state
        net.cuda().eval()
        net.head.weight = net.embed.weight
        bank = net.pkm
        reference = control["on"][-1]["held"]["128"]
        counts = pilot.windows(held, 128)[0].numel()
        if counts != 65536 or reference["targets"] != counts or reference["bypass"]["targets"] != counts:
            raise ValueError("Expected the full 65536-target control")
        with haidass_meter(bank) as meter:
            native = pilot.evaluate(net, held, 128, cfg.top)
        if meter.tokens != counts:
            raise ValueError("Expected one Haidass read site per target")
        net.pkm = None
        try:
            bypass = pilot.evaluate(net, held, 128, cfg.top)
        finally:
            net.pkm = bank
        mapped = permutation(bank.values.num_embeddings, bank.keys.device)
        hook = bank.values.register_forward_pre_hook(lambda _, inputs: (mapped[inputs[0]],))
        try:
            shuffled = pilot.evaluate(net, held, 128, cfg.top)
        finally:
            hook.remove()
        reports[step] = dict(native=native, bypass=bypass, permuted=shuffled, diagnostics=meter.report(),
                             control=dict(native=reference["ce"], bypass=reference["bypass"]["ce"]),
                             native_minus_saved=native["ce"] - reference["ce"],
                             bypass_minus_saved=bypass["ce"] - reference["bypass"]["ce"])
        del net, bank, meter, mapped
    return dict(held_sha256=pilot.HELD, model_sha256=MODEL, pilot_sha256=PILOT, steps=reports)


def doc_scores(stream, net, rows):
    totals = torch.zeros(4, device="cuda", dtype=torch.float64)
    for start in range(0, len(rows), 32):
        x, y, seg, pos, mask = torch.as_tensor(rows[start:start+32], device="cuda", dtype=torch.long).unbind(1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(x, seg, pos)[0]
        totals += torch.stack([v.sum() for v in stream.document_sums(logits, y, mask)])
    nll, count, eos_nll, eos_count = totals.tolist()
    if (count, eos_count) != (1048061, 28):
        raise ValueError("Unexpected Doc128 target counts")
    return dict(targets=int(count), eos_targets=int(eos_count), mean_nll=nll / count,
                mean_nll_no_eos=(nll - eos_nll) / (count - eos_count))


def load_doc_checkpoint(stream):
    # Doc128 uses the raw native network and never constructs an lm-eval adapter.
    load_module = stream.module

    def doc_module(name, filename, *args, **kwargs):
        if (name, filename) == ("native_lm_eval", "pkg-launch/experiments/native_lm_eval.py"):
            return None
        return load_module(name, filename, *args, **kwargs)

    stream.module = doc_module
    try:
        return stream.load_checkpoint("pkm-507-next", 262144, EXPORT, "cuda", context=128)
    finally:
        stream.module = load_module


def compass(args):
    import numpy as np

    stream = module(args.stream, "stream_klm", STREAM)
    with np.load(io.BytesIO(args.control.read_bytes()), allow_pickle=False) as data:
        control = json.loads(data["meta"].item())
    if (control["step"], control["ckpt_sha256"], control["set_sha256"],
            control["micro"], control["targets"]) != (262144, EXPORT, stream.DOC128_SHA, 32, 1048061):
        raise ValueError("Wrong saved Doc128 control")
    rows = np.load(io.BytesIO(stream.verify(stream.read("wrx80", stream.DOC128), stream.DOC128_SHA)),
                   allow_pickle=False)
    if rows.shape != (8192, 5, 128) or rows[:, 4].sum() != control["targets"]:
        raise ValueError("Unexpected Doc128 windows")
    subsets = args.mode == "compass-subsets"
    if subsets:
        endpoints = json.loads(args.endpoints.read_bytes())
        if (endpoints["step"] != 262144 or endpoints["checkpoint_sha256"] != EXPORT
                or endpoints["held_sha256"] != stream.DOC128_SHA
                or endpoints["precision"] != "bf16 autocast"
                or endpoints["saved_native"] != control
                or any(endpoints["cases"][case]["targets"] != control["targets"]
                       or endpoints["cases"][case]["eos_targets"] != control["eos_targets"]
                       for case in ("native", "bypass"))):
            raise ValueError("Wrong saved 1141 endpoints")
        loaded = stream.load_checkpoint("pkm-507-next", 262144, EXPORT, "cuda", context=128)
    else:
        loaded = load_doc_checkpoint(stream)
    net, _, _, _, _, state, _ = loaded
    net.eval().cuda()
    bank = net.pkm
    pkm = sys.modules[type(bank).__module__]
    if not pkm.RF.PKM_BN or not pkm.RF.PKM_GATE or pkm.RF.PKM_SHUFFLE or bank.searches != 3:
        raise ValueError("Expected three native gated reads with saved BN")
    if subsets:
        sites = [list(site) for site in pkm.RF.PKM_AT]
        if endpoints["run_id"] != state["run_id"] or endpoints["search_sites"] != sites:
            raise ValueError("Wrong saved 1141 run or search sites")
        runs = []
        for size in (1, 2):
            for enabled in combinations(range(bank.searches), size):
                with compass_subset(bank, enabled):
                    scores = doc_scores(stream, net, rows)
                runs.append(dict(active_sites=[i + 1 for i in enabled], **scores))
        return dict(reference_job=1141, step=262144, run_id=state["run_id"], checkpoint_sha256=EXPORT,
                    held_sha256=stream.DOC128_SHA, windows=len(rows), micro=32, search_sites=sites,
                    saved_endpoints={case: endpoints["cases"][case] for case in ("native", "bypass")},
                    subsets=runs)
    with compass_meter(bank) as meters:
        native = doc_scores(stream, net, rows)
    runs = dict(native=native)
    for mode in ("bypass", "permuted"):
        with compass_intervention(bank, mode):
            runs[mode] = doc_scores(stream, net, rows)
    return dict(step=262144, run_id=state["run_id"], checkpoint_sha256=EXPORT,
                held_sha256=stream.DOC128_SHA, saved_native=control,
                native_minus_saved=native["mean_nll"] - control["mean_nll"],
                cases=runs, diagnostics=[meter.report() for meter in meters],
                search_sites=pkm.RF.PKM_AT, gate="SiLU; sigmoid component reported separately")


def compass_broad64_subsets(stream, output):
    """Run exactly the three requested masks through the 1116 Broad64 entry point."""
    cases = {"late": (3,), "early-late": (1, 3), "empty": ()}
    load_checkpoint, save = stream.load_checkpoint, stream.save
    argv = ["stream_klm.py", "--arm", "pkm-507-next", "--step", "262144",
            "--export-sha256", EXPORT, "--panel", "broad64", "--out", str(output)]

    def load(*args, **kwargs):
        loaded = load_checkpoint(*args, **kwargs)
        net, _, _, native, _, _, _ = loaded
        bank = net.pkm
        flags = sys.modules[type(bank).__module__].RF
        if (not flags.PKM_BN or not flags.PKM_GATE or flags.PKM_SHUFFLE
                or bank.searches != 3 or tuple(flags.PKM_AT) != ((1, 4), (6, 9), (11, 14))):
            raise ValueError("Expected the three trained 507 PKM sites with BN and gating")
        broad_answers = native.broad_answers

        def masked_answers(lm, requests):
            if lm.model is not net or bank.training or list(requests) != [
                f"b{i:02d}" for i in range(1, 65)
            ]:
                raise ValueError("Expected the frozen Broad64 questions with native PKM in eval mode")
            results = {}
            for name, sites in cases.items():
                with compass_subset(bank, tuple(site - 1 for site in sites)):
                    results[name] = broad_answers(lm, requests)
            return results

        stack.enter_context(patch.object(native, "broad_answers", masked_answers))
        return loaded

    def save_subsets(folder, name, meta, results):
        for label, sites in cases.items():
            save(folder / label, name, dict(meta, active_sites=list(sites)), results[label])

    with ExitStack() as stack:
        stack.enter_context(patch.object(stream, "load_checkpoint", load))
        stack.enter_context(patch.object(stream, "save", save_subsets))
        stack.enter_context(patch.object(sys, "argv", argv))
        stream.main()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name, keys in (("haidass", ("model", "pilot", "held", "parent", "continuation")),
                       ("compass", ("stream", "control")),
                       ("compass-subsets", ("stream", "control", "endpoints")),
                       ("compass-broad64-subsets", ("stream",))):
        mode = modes.add_parser(name)
        for key in (*keys, "output"):
            mode.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.mode == "compass-broad64-subsets":
        return compass_broad64_subsets(module(args.stream, "stream_klm", STREAM), args.output)
    start = time.monotonic()
    result = (haidass if args.mode == "haidass" else compass)(args)
    with args.output.open("x") as dst:
        if args.mode != "compass-subsets":
            result["permutation_seed"] = SEED
        json.dump(dict(result, precision="bf16 autocast",
                       seconds=time.monotonic()-start), dst, allow_nan=False)
        dst.write("\n")


if __name__ == "__main__":
    main()
