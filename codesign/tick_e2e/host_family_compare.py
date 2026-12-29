"""Compare ordinary and planner-bound forwards on local trained checkpoints."""
import argparse
from contextlib import ExitStack
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType

import torch

from .host_weight_execution import HostSession, WeightBank, WeightExecution


def read_json(path):
    return json.loads(path.read_text())


class Recurrent:
    def __init__(self, checkpoint, panel):
        from experiments import lean_compact, recurrent_moe

        self.cache_type, self.ref = lean_compact.VisitCache, recurrent_moe
        self.panel = read_json(panel)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        config = {**self.panel["checkpoint"]["config"], "max_seq_len": self.panel["context"]}
        self.model = self.ref.RecurrentMoE(self.ref.Config(**config)).eval()
        self.model.load_state_dict(state["model"], strict=True)
        blocks = self.model.core
        uniform = [config["top"]] * (len(blocks) * len(blocks[0].routers))
        widths = state["adaptation"].get("layer_fanout", uniform)
        if (widths != self.panel["adaptation"].get("layer_fanout", uniform) or
                widths[:len(blocks)] * len(blocks[0].routers) != widths):
            raise ValueError("checkpoint fanout disagrees with shared block visits")
        for block, width in zip(blocks, widths[:len(blocks)], strict=True):
            block.top = width
        self.eos = {1}
        self.geometry = dict(layers=2 + len(widths), experts=config["experts"], top_k=max(widths))

    def full(self, row, execution=None):
        with ExitStack() as stack:
            if execution is not None:
                self.execution = execution
                self.track_experts(stack)
            return self.model(torch.tensor([row]), lexical=False, pkm=False)[0]

    def track_experts(self, stack):
        # The reference calls every expert with an empty batch when unselected.
        # Keep those empty calls in ATen, while excluding their unused weights.
        for block in (self.model.entry, *self.model.core, self.model.exit):
            stack.callback(block.register_forward_pre_hook(self.enter_visit).remove)
            stack.callback(block.register_forward_hook(self.exit_visit, always_call=True).remove)
        for block in self.model.core:
            for expert in block.experts:
                stack.callback(expert.register_forward_pre_hook(self.empty_entry).remove)
                stack.callback(expert.register_forward_hook(self.empty_exit, always_call=True).remove)

    def stream(self, stack):
        cache = stack.enter_context(self.cache_type(self.ref, self.model))
        self.track_experts(stack)

        def step(row, execution):
            self.execution = execution
            if execution.session and execution.session.state:
                cache.kv = [(key, value) for key, value, _ in execution.session.state]
                cache.lags = [lag for _, _, lag in execution.session.state]
            logits, _ = cache.forward([row], "cpu")
            routes = [path.tolist() for path in cache.routes]
            state = tuple((k, v, lag) for (k, v), lag in zip(cache.kv, cache.lags, strict=True))
            return logits, state, routes

        return step

    def enter_visit(self, module, args):
        self.execution.visit = self.execution.next_visit
        self.execution.next_visit += 1

    def exit_visit(self, module, args, output):
        self.execution.visit = None

    def empty_entry(self, module, args):
        self.execution.ignore_weights = args[0].numel() == 0

    def empty_exit(self, module, args, output):
        self.execution.ignore_weights = False


class Dense:
    def __init__(self, checkpoint, panel):
        # Load the publisher module directly from the pinned local snapshot.
        # Dynamic AutoModel loading would populate a second source cache.
        package = ModuleType("_tensor64_local_haidass")
        package.__path__ = [str(checkpoint)]
        sys.modules[package.__name__] = package
        ref = importlib.import_module(package.__name__ + ".modeling_haidass")
        config = ref.HaidassConfig.from_pretrained(checkpoint, local_files_only=True)
        self.model = ref.HaidassForCausalLM.from_pretrained(
            checkpoint, config=config, local_files_only=True, dtype=torch.float32).eval()
        self.panel = {"records": read_json(panel)}
        eos = read_json(checkpoint / "generation_config.json")["eos_token_id"]
        self.eos = {eos} if isinstance(eos, int) else set(eos)
        self.geometry = dict(layers=len(self.model.model.layers) * config.repeat_blocks, experts=0, top_k=0)

    def full(self, row, execution=None):
        return self.model(torch.tensor([row]), use_cache=False).logits

    def stream(self, stack):
        past = None

        def step(row, execution):
            nonlocal past
            if execution.session and execution.session.state:
                past = (*past[:2], execution.session.state, *past[3:])
            before = 0 if past is None else past[0].shape[1]
            logits = self.model(torch.tensor([row[before:]]), past_key_values=past,
                                logits_to_keep=1, use_cache=True)
            past = logits.past_key_values
            return logits.logits[:, -1], past[2], []

        return step


def snapshot_state(state, positions):
    owners = []
    for visit, tensors in enumerate(state):
        key, value, *lags = tensors
        if (key.shape != value.shape or key.shape[-2] != positions
                or key.dtype != value.dtype or len(lags) > 1
                or (lags and lags[0].shape[1] != min(positions, 2))):
            raise ValueError(f"invalid cache extent for visit {visit}")
        owners.append(tuple(t.untyped_storage().data_ptr() for t in tensors))
    # Key, value and history may be different views into one visit's tensor.
    if any(set(a) & set(b) for index, a in enumerate(owners) for b in owners[:index]):
        raise ValueError("cache backing shared across visits")
    return sum(t.nbytes for visit in state for t in visit)


def assert_same_state(actual, expected):
    for visit, reference in zip(actual, expected, strict=True):
        for tensor, target in zip(visit, reference, strict=True):
            torch.testing.assert_close(tensor, target, atol=0, rtol=0)


def state_contract(state, previous):
    visits = []
    for key, value, *history in state:
        visit = dict(positions_before=previous, key_shape=list(key.shape),
                     value_shape=list(value.shape), kv_dtype=str(key.dtype))
        if history:
            lag, = history
            visit.update(lag_shape=list(lag.shape), lag_dtype=str(lag.dtype))
        visits.append(visit)
    return visits


def rpc(request):
    print(json.dumps(request), flush=True)
    return json.loads(sys.stdin.readline())


@torch.inference_mode()
def compare(args, planner):
    model = (Recurrent if args.family == "recurrent" else Dense)(args.checkpoint, args.panel)
    records = [r for r in model.panel["records"] if r["id"] == args.case]
    record, = records
    prompt = record["prompt_ids"]
    bank = WeightBank(model.model)
    manifest = bank.manifest()
    with WeightExecution(bank) as forward_trace:
        full_logits = model.full(prompt, forward_trace)
    full_plan = planner(dict(image=args.family, calls=forward_trace.calls, weights=manifest,
                             routed=args.family == "recurrent", ram_base=args.ram_base, geometry=model.geometry))
    with WeightExecution(bank, calls=forward_trace.calls, plan=full_plan) as full_execution:
        full_placed = model.full(prompt, full_execution)
    torch.testing.assert_close(full_placed, full_logits, atol=0, rtol=0)
    if forward_trace.operators != full_execution.operators:
        raise ValueError("complete forward changed executed operators")
    output, decisions = [], []
    row = list(prompt)
    with ExitStack() as native_context:
        native = model.stream(native_context)
        # VisitCache changes the reference module's F facade in its context.
        # Use distinct native contexts for a comparison after collecting reference.
        observations = []
        for _ in range(args.max_new):
            with WeightExecution(bank) as capture:
                logits, state, routes = native(row, capture)
            token = int(logits.argmax(-1).item())
            state_bytes = snapshot_state(state, len(row))
            if observations:
                last_state = observations[-1][2]
                for current, prior in zip(state, last_state, strict=True):
                    key, value = current[:2]
                    past_key, past_value = prior[:2]
                    torch.testing.assert_close(key[..., :-1, :], past_key, atol=0, rtol=0)
                    torch.testing.assert_close(value[..., :-1, :], past_value, atol=0, rtol=0)
            observations.append((list(row), logits, state, routes, capture, state_bytes, token))
            output.append(token)
            if token in model.eos:
                break
            row.append(token)

    # Use the same ordinary PyTorch model and native incremental adapter.
    # Whole-prefix logits are a second, independent stateful-path check.
    max_prefix_error = 0.0
    for history, logits, _, _, _, _, token in observations:
        full = model.full(history)[:, -1]
        if full.argmax(-1).item() != token:
            raise ValueError("incremental token differs from ordinary whole-prefix forward")
        max_prefix_error = max(max_prefix_error, (full - logits).abs().max().item())

    with ExitStack() as planned_context:
        execute = model.stream(planned_context)
        previous = 0
        session = None
        for history, logits, state, routes, capture, state_bytes, token in observations:
            plan = planner(dict(image=args.family, calls=capture.calls, weights=manifest,
                                routed=args.family == "recurrent", ram_base=args.ram_base,
                                state_capacity=len(prompt) + args.max_new - 1,
                                geometry=model.geometry, state=state_contract(state, previous)))
            previous = len(history)
            if session is None:
                session = HostSession(bank, plan)
            with WeightExecution(bank, calls=capture.calls, plan=plan, session=session) as placed:
                actual, actual_state, actual_routes = execute(history, placed)
            torch.testing.assert_close(actual, logits, atol=0, rtol=0)
            if snapshot_state(actual_state, len(history)) != state_bytes:
                raise ValueError("native cache footprint mismatch")
            assert_same_state(actual_state, state)
            written = session.written
            published = session.publish(plan, actual_state)
            assert_same_state(published, state)
            if actual_routes != routes or placed.operators != capture.operators:
                raise ValueError("planned execution changed routes or executed operators")
            state_after = snapshot_state(published, len(history))
            if state_after != state_bytes:
                raise ValueError("state footprint mismatch")
            backing_uses, expert_visits = {}, {}
            for call in capture.calls:
                for owner in call["weights"]:
                    backing_uses[owner] = backing_uses.get(owner, 0) + 1
                    if ".experts." in owner:
                        expert_visits.setdefault(owner, set()).add(call["visit"])
            tied, = [name for name, aliases in bank.aliases.items() if len(aliases) > 1]
            decisions.append(dict(
                token=token, input_positions=len(history), attention_visits=len(state),
                cache_bytes=state_bytes, state_leases=plan["state_leases"], aten_ops=sum(capture.operators.values()),
                state_written=session.written - written, state_reserved=session.end - session.start,
                bound_calls=len(capture.calls), distinct_weight_backings=len(backing_uses),
                tied_uses=backing_uses[tied], tied_loads=sum(
                    name == tied for stage in plan["scheduled"] for name, _ in stage),
                route_visits=len(routes), planned_bytes=placed.copied, loads=placed.loads,
                cross_visit_expert_weights=sum(len(visits) > 1 for visits in expert_visits.values()),
                solver=plan["planner_status"], peak_live_weight_bytes=placed.peak_bytes,
            ))
    return dict(family=args.family, checkpoint=str(args.checkpoint), panel=str(args.panel),
                case=args.case, prompt_ids=len(prompt), outputs=output, ram_base=args.ram_base,
                stop="eos" if output[-1] in model.eos else "cap",
                complete_forward=dict(logits_shape=list(full_logits.shape),
                                      aten_ops=sum(forward_trace.operators.values()),
                                      bound_calls=len(forward_trace.calls),
                                      planned_bytes=full_execution.copied, loads=full_execution.loads,
                                      solver=full_plan["planner_status"]),
                full_prefix_max_abs=max_prefix_error, decisions=decisions)


def main(argv=None, *, remote=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("dense", "recurrent"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("case")
    parser.add_argument("--max-new", type=int, default=16)
    parser.add_argument("--ram-base", type=int, default=0)
    args = parser.parse_args(argv)
    if args.max_new < 1:
        parser.error("--max-new must be at least 1")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if remote:
        planner = rpc
    else:
        from .host_weight_plan import plan_weights
        planner = lambda request: plan_weights(**request)
    print(json.dumps({"result": compare(args, planner)}), flush=True)


if __name__ == "__main__":
    main()
