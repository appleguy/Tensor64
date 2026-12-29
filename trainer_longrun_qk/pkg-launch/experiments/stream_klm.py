"""Run native scorers near an available accelerator without staging exports or data."""
import argparse
from contextlib import contextmanager
import io
import json
import linecache
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import torch

STUDIO = "/Volumes/sNVM/workspaces/Tensor64"
BASE_SOURCE = "424a78ba6e3b0287ba7a61398961bfc6c948e10b"
PANEL = (STUDIO + "/codesign/l1-20261211/cycle-12b-20261212/specialists/"
         "answers-data-20261225/VISITOR32-FRESH-20261227.tsv")
RUNS = "/srv/wNVM/t64/s1-tokenizer-20261227"
TOKENIZER = Path("/mnt/d/t64/hf/hub/models--MinimaLabs--KLM-1.6/snapshots/"
                 "9290c15c1bcff3f72c23ed63d2d1305b6f1c46a6/tokenizer.json")
TOKENIZER_SHA = "ae751ad0bb6c5ace7056bddc8ed00246cf7477583f0ac6b8217fb5f61deac91a"
PACK = "428319ebc60e09e5fa75f615e3d05682ff0b68916b1a7c91de88ba61bbff9bcf"
ATTENTION_ARMS = ("s5-kv4", "s5-channel")
PROSE64 = "2ab5545e1fa8296b8195bc11004cb41f9dc9bfd345f312a2dcaf20d8858e3636"
REFINEMENTS = {"klm4k": "", "klm-continuation": "",
               **{name: name for name in ("s5-lex32", "s6-deep32", "s5-gdn2", *ATTENTION_ARMS)}}
SPECIALISTS = STUDIO + "/codesign/l1-20261211/cycle-12b-20261212/specialists/"
BROAD64 = SPECIALISTS + "answers-data-20261225/broad64-20261227/prompts.tsv"
BROAD_SHA = "feae57b39377328591fba1be622feb326451a7bceca81fc51fb6e8da3105c99c"
ATTENTION = {
    "support": ("engram/paired-span-reader-20261227/klm_support_attention128.py", (),
                "ac3f60ec6778f2064082086487007ffa4eaa6110f9896f480956bb384b807aa8"),
    "binding-0": ("answers-data-20261225/klm_attention_binding.py", ("0",),
                  "d347ada29fdaf40533ea96fc734bf0974b7ea97eed4faa5cda4c9d7ab4aa5c06"),
    "binding-1": ("answers-data-20261225/klm_attention_binding.py", ("1",),
                  "0f27995d645d1ae182f24e8b80d99d599dd50cb1e67ab266583c8b2efa2a08e1"),
}
MEMORY = {
    "pkm-507": ("engram-memrun-20261224/rows/mem", 229376),
    "pkm-507-mid": ("engram-memrun-20261224/rows/mem", 245760),
    "pkm-507-next": ("engram-memrun-20261224/rows/mem", 262144),
    "pkm-507-264192": ("engram-memrun-20261224/rows/mem", 264192),
    "pkm-507-266240": ("engram-memrun-20261224/rows/mem", 266240),
    "pkm-507-values-264192": ("engram-memrun-20261224/rows/mem/pkm-value-lr15625", 264192),
    "pkm-507-values-266240": ("engram-memrun-20261224/rows/mem/pkm-value-lr15625", 266240),
    "pkm-507-294912": ("engram-memrun-20261224/rows/mem", 294912),
    "pkm-p1c": ("p1c-trial-20261226/p1c", 32768),
}
MEMORY_RUNS = {
    "mem": "54dcf44fc6f0b511afb75ba2d7fa47adb7b6014d09821f07a2055da8855b7236",
    "p1c": "016cc907cb5f241185f72dd7ef9a0eab0e4bbd5ef7cc26f15b826485dbefacf0",
}
MEMORY_DATA = "6b244c75392bbad6614e7c668429989cb99bf4fd3c9ab189a41849bfcc17bb5c"
# The two trained programs have distinct lookup implementations. Stream the
# original L1 sources, including their matching GPU expert kernels, from WRX.
MEMORY_L1 = {
    "mem": ("engram-memrun-20261224/rows/mem/code/work/trainer_core/l1", {
        "recipe_flags": "7fa5b565f2c64f3b9a5073951e48e5853b6170d44c0321206a21b0137a3393bb",
        "pkm": "eaec89f89a3494c2fc11b723e63dcd5f88b802bee9859dab4bbced7ec4570fed",
        "model": "39816e34da8aaa5ccca25f7e04ce684b43dd58650cae2144e46bb136bd78695c",
        "ragged": "02dd51cd9ad60fb25693f160eec76b4d89b8a8565f70afcd3a29b6f153eef8cc",
    }),
    "p1c": ("p1c-trial-20261226/code/trainer_longrun_qk/work/trainer_core/l1", {
        "recipe_flags": "bb400d50fbc262e68fe7a11125490a064c35dbad8b26235f885ab4886ebc545d",
        "pkm": "f98fce4f8f27e8c3c67da00215a6edd917faeaabd280ee0fac44b6379649e1ca",
        "model": "a7987f387d69a5f2719027b3aa0c066cd983cee2e9fe9547ef1ac0d4151aaecb",
        "tiled": "ad799a566e2fd4138c9519b0b173dd512670493a6d55ce1c037888ff055cfc00",
    }),
}
COMPASS = {
    **MEMORY,
    "compass-parent": ("s1-slm-20261226/s1", 32768),
    "compass-a": ("s1-short-20261226/a", 34816),
    "compass-education": ("s1-short-20261226/educational-tail", 34816),
}
COMPASS_PACK = "4a77eb0c4d31f6fca01a480942438484694db945be1e8afbe2f6978d508a604d"
COMPASS_TOKENIZER = "7f2324a941e383dbc766e852b9be4a3c178a5e1184935401d55bac2b916672f9"
DOC128 = "/srv/wNVM/t64/score-4090-20261221/doc128.npy"
DOC128_SHA = "3f67dee2aa6fedf923e06b4f5386b83ccc386b5584873a0e318494180e21c8cb"
MIX = "d5d5340fa465adbd3fa6f04b44741cd2f661aeb6597eaa5a1f80926b91972999"
PANELS = {
    "primary": (1, 0, "a9cc05003f463381494bebe860b17a9083aa0c104b29bbc19351631362efc846"),
    "held": (2, 1, "171d3eb3762de04ddba1f157054c460ae9ae850e6dcae5d4efb54e1f146222e6"),
}
HELD = "2a7b504735ad943431eaac3c6460a2478623237dc84e891e73e0aff2205777fa"
LEXICAL = (STUDIO + "/codesign/l1-20261211/cycle-12b-20261212/specialists/"
           "engram/paired-span-reader-20261227/klm_lexical_w4.py")


def read(host, filename):
    if host == os.uname().nodename.split(".")[0]:
        return Path(filename).read_bytes()
    return subprocess.check_output(["ssh", "-oBatchMode=yes", "-oConnectTimeout=5",
                                    "-n", host, "cat", filename])


def verify(raw, expected):
    if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != expected:
        raise ValueError(f"Unexpected input, expected {expected}")
    return raw


def module(name, filename, sha, revision=BASE_SOURCE, *, host="studio"):
    # Use the same Python sources on both nodes. No repository mirror or export file.
    if Path(filename).is_absolute():  # external lexical codec
        raw = read(host, filename)
    else:
        raw = subprocess.check_output(["ssh", "-oBatchMode=yes", "-oConnectTimeout=5",
                                       "-n", "studio", "git", "-C", STUDIO + "/repo", "show",
                                       f"{revision}:trainer_longrun_qk/{filename}"])
    src = verify(raw, sha)
    obj = ModuleType(name)
    obj.__file__ = filename
    obj.__package__ = name.rpartition(".")[0]
    sys.modules[name] = obj
    if name == "l1.ragged":
        # Triton inspects Python source when wrapping its JIT functions.
        linecache.cache[filename] = (len(src), None, src.decode().splitlines(True), filename)
    exec(compile(src, filename, "exec"), obj.__dict__)
    return obj


def memory_family(arm):
    return "p1c" if arm == "pkm-p1c" else "mem"


def load_memory(l1, arm, device):
    root, modules = MEMORY_L1[memory_family(arm)]
    for name, sha in modules.items():
        if device != "cuda" and name in ("ragged", "tiled"):
            continue
        filename = f"/srv/wNVM/t64/{root}/{name}.py"
        setattr(l1, name, module("l1." + name, filename, sha, host="wrx80"))
    return l1.model


def validate(arm, step, expected, receipt, state):
    pack = COMPASS_PACK if arm in COMPASS else PACK
    data = MIX if arm == "compass-education" else pack
    if arm in MEMORY:
        family = memory_family(arm)
        if family == "mem":
            data = MEMORY_DATA
            value_mult = 0.15625 if arm.startswith("pkm-507-values-") else None
            if any(x.get("pkm_values_lr_mult") != value_mult for x in (receipt, state)):
                raise ValueError("Wrong 507 semantic value learning rate")
        if (state["run_id"] != MEMORY_RUNS[family]
                or tuple(state["model"]["pkm.values"].shape) != (262144, 510)
                or state["env"].get("T64_PKM") != "512"):
            raise ValueError("Unexpected product-key memory run or bank")
    if arm in COMPASS and (step != COMPASS[arm][1] or
            receipt["data_digest"] != data):
        raise ValueError("Wrong Compass stage or training stream")
    if arm == "pkm-507-mid":
        if not expected or state.get("recovery_sha256") != expected or "export_sha256" in receipt:
            raise ValueError("Expected the 507 rolling checkpoint")
    elif receipt["step"] != step or receipt["export_sha256"] != expected:
        raise ValueError("Wrong completed export")
    if (state["progress"][1] != step
            or any(receipt[k] != state[k] for k in ("run_id", "binding_sha", "graph_sha", "data_sha"))
            or state["data_sha"] != pack
            or state["env"].get("T64_DENSE_ARCH") != (None if arm in MEMORY else "s1")
            or state["env"].get("T64_S1_REFINEMENT", "") != REFINEMENTS.get(arm, "")):
        raise ValueError("Wrong matched checkpoint, step, architecture or data")


def english(lm):
    from tokenizers import Tokenizer
    scorer = module("english_score", "pkg-launch/experiments/english_score.py",
                    "75ea369bf0b5fd9fd99866d6d4c3e027ee2a3aad997bac93fda2bea7d76ebeac")
    data = "/srv/wNVM/t64"
    decoder = Tokenizer.from_str(verify(read("wrx80", data + "/quality-panel-20261222/tokenizer.json"),
        "7f2324a941e383dbc766e852b9be4a3c178a5e1184935401d55bac2b916672f9").decode())
    streams = {key: read("wrx80", data + f"/n1-float-slm-20261226/{key}.gen.txt").decode()
               for key in ("reword", "q98")}
    panels = {name: scorer.decoded_prompts(streams, decoder, selection)
              for name, selection in PANELS.items()}
    raw = verify(read("wrx80", RUNS + "/pack/held.jsonl"), HELD)
    records = [json.loads(line) for line in raw.splitlines()]
    prompts = [lm.tok_encode(text) for texts in panels.values() for text in texts]
    if len(records) != 128 or any(not p or len(p) + 40 > 128 for p in prompts):
        raise ValueError("Wrong held rows or oversized English prompts")
    return scorer, panels, records, prompts


def transfer_panels(scorer, panel):
    """The two binding orders reuse IDs, so keep the orders in separate files."""
    if panel == "visitor32":
        return {"transfer": (verify(read("studio", PANEL), scorer.VISITOR32), scorer.VISITOR32)}
    if panel in ("span", "span-front", "span-short", "prose64"):
        name, script, sha = {
            "span": ("span", "engram/paired-span-reader-20261227/klm_attention_fullspan.py", scorer.FULL_SPAN),
            "span-front": ("span", "engram/paired-span-reader-20261227/klm_attention_fullspan_front.py",
                           scorer.FRONT_SPAN),
            "span-short": ("span", "engram/paired-span-reader-20261227/klm_attention_fullspan_short.py",
                           scorer.SHORT_SPAN),
            "prose64": ("transfer", "answers-data-20261225/klm_english_transfer.py", PROSE64),
        }[panel]
        raw = subprocess.check_output(["ssh", "-oBatchMode=yes", "-oConnectTimeout=5",
                                       "-n", "studio", "python3", "-B", SPECIALISTS + script])
        return {name: (verify(raw, sha), sha)}
    parts = {}
    for name, (script, args, sha) in ATTENTION.items():
        raw = subprocess.check_output(["ssh", "-oBatchMode=yes", "-oConnectTimeout=5",
                                       "-n", "studio", "python3", "-B", SPECIALISTS + script, *args])
        parts[name] = (verify(raw, sha), sha)
    return parts


def resume_initial_lf(lm, records, *, cap=40, check_only=False):
    """Use one saved leading line break as whitespace. Charge it to the original budget."""
    pending = []
    for row in records:
        if (row["reason"], row["stop"], row["length"]) != ("lf", 201, 1):
            continue
        prefix = lm.tok_encode(row["prompt"])
        text = row["prompt"] + "\n"
        if (row["tokens"] or row["text"] or len(prefix) != row["prompt_tokens"]
                or len(prefix) + cap > 128 or lm.tok_encode(text) != prefix + [201]):
            raise ValueError("First-line continuation must exactly extend the saved IDs")
        pending.append((row, text))
    if pending and not check_only:
        replies = lm.first_line([text for _, text in pending], cap=cap-1)
        for (row, _), reply in zip(pending, replies, strict=True):
            tokens = [201, *reply["tokens"]]
            length = len(tokens) + int(reply["stop"] is not None)
            row.update(reply, tokens=tokens, length=length, text="\n" + reply["text"])
    return len(pending)


def s6_binding(lm, folder, args, run_id):
    for name, pin in (
        ("binding-0", "c3b9cf371e5f453779c189db247b9efb1c746501ee96d9639943735a0d781f8a"),
        ("binding-1", "6781d87fb7bdcf3af1f2dad3f8780703243099f57cdf9c56518f0245ccdcfdd8"),
    ):
        prior = json.loads(verify((folder / (name + ".json")).read_bytes(), pin))
        if (prior["run_id"] != run_id or prior["export_sha256"] != args.export_sha256
                or prior["panel_sha256"] != ATTENTION[name][2] or prior["cap"] != 40):
            raise ValueError("Wrong saved S6 output")
        resumed = resume_initial_lf(lm, prior["records"], check_only=args.check_cpu)
        print(name, resumed, "initial LF")
        if not args.check_cpu:
            save(args.out, name, dict(resumed_initial_lf=resumed, parent_output_sha256=pin), prior)


def span_choice(lm, payload, sha, measure):
    """Rank the same two plain keys for both questions, without generating any text."""
    rows = [json.loads(line) for line in payload.splitlines()]
    pairs = {}
    for i, row in enumerate(rows):
        group = row["base"], row["assignment"], row["order"]
        pairs.setdefault(group, []).append(i)
    texts = [row["prompt"] for row in rows]
    keys = [row["answer"] for row in rows]
    for i, j in pairs.values():
        if (keys[i] != rows[j]["foil"] or keys[j] != rows[i]["foil"]
                or {rows[i]["position"], rows[j]["position"]} not in ({"near", "far"}, {"earlier", "later"})
                or texts[i].partition("\nQuestion:")[0] != texts[j].partition("\nQuestion:")[0]):
            raise ValueError("Expected two questions about the same facts with opposite keys")
        for k in (i, j):
            if any(len(lm.tok_encode(texts[k] + " " + keys[n])) > 128 for n in (i, j)):
                raise ValueError("Choice exceeds the 128-position limit")
    records = []
    for item in measure(lm, texts, keys, list(pairs.values())):
        for n, idx in enumerate(item["ids"]):
            row, scores = rows[idx], item["logp"][n]
            records.append(dict(id=row["id"], position=row["position"],
                                own=scores[n], competing=scores[1-n]))
    return dict(panel_sha256=sha, scored=len(records), continuations=2*len(records), records=records)


@contextmanager
def all_layers_full(model):
    """Open the local window at evaluation only. Preserve causal and segment masks."""
    original = model.histories

    def full(segment, pos, window=0):
        return original(segment, pos)

    model.histories = full
    try:
        yield
    finally:
        model.histories = original


@contextmanager
def stored_kv(model, codec, quantizer):
    """Round the actual KV read, including the current row. Never mutate first_value."""
    if codec not in ("fp16", "kv8"):
        raise ValueError(codec)
    original = model.Attention._attend
    stats = dict(kv_codec=codec, kv_reads=0, kv_lanes=0)
    errors = None

    def read(layer, q, k, v, z, mask, gqa, qat=None):
        nonlocal errors
        if (qat is not None or not gqa or k.shape != v.shape or k.shape[1::2] != (2, 64)
                or q.shape[1] != 8 or k.dtype != v.dtype):
            raise ValueError("Expected the native S5 8Q/2KV read")
        if k.is_cuda and k.dtype != torch.bfloat16:
            raise ValueError("Expected BF16 KV before storage")

        def roundtrip(x):
            # Preserve the read's input dtype and layout, including transposed V.
            value = x.half() if codec == "fp16" else quantizer.fake_kv(x)
            return torch.empty_like(x).copy_(value)

        stored_k, stored_v = roundtrip(k), roundtrip(v)
        # Count all full-prefix evaluations including padded lanes, not unique writes.
        stats["kv_reads"] += 1
        stats["kv_lanes"] += k.numel()
        delta = torch.stack(((stored_k != k).sum(), (stored_v != v).sum(),
                             (~torch.isfinite(stored_k)).sum(), (~torch.isfinite(stored_v)).sum()))
        errors = delta if errors is None else errors + delta
        return original(layer, q, stored_k, stored_v, z, mask, gqa)

    model.Attention._attend = read
    try:
        yield stats
    finally:
        model.Attention._attend = original
    if errors is None:
        raise ValueError("No cache reads")
    dk, dv, bad_k, bad_v = errors.tolist()
    if bad_k or bad_v:
        raise ValueError("Nonfinite cache after storage")
    stats.update(k_changed=dk, v_changed=dv)


def save(folder, name, meta, result, *, default=None):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (name + ".json")).open("x") as output:
        json.dump(dict(**meta, **result), output, allow_nan=False, sort_keys=True, default=default)
        output.write("\n")


@torch.no_grad()
def round_channel_gates(net, qat):
    """Change only the 24 elementwise gate projections on the loaded CPU model."""
    weights = [b.attention.gate_weight for b in net.dense]
    if len(weights) != 24 or any(w.shape != (512, 512) or w.dtype != torch.float32 for w in weights):
        raise ValueError("Expected all 24 original S5 channel gate matrices")
    for weight in weights:
        weight.copy_(qat.fake_w4(weight))


def document_sums(logits, labels, mask):
    """Match score_docN.py. EOS is a subset of the live targets."""
    loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), labels.flatten(),
                                            reduction="none").view_as(labels).double() * mask
    eos = labels.eq(0)
    return (loss.sum(1), mask.sum(1), (loss * eos).sum(1), (mask * eos).sum(1))


@torch.no_grad()
def doc128(net, state, args, device):
    """Score the pinned original 8,192 windows in order. Save only per-window sums."""
    import numpy as np

    rows = np.load(io.BytesIO(verify(read("wrx80", DOC128), DOC128_SHA)), allow_pickle=False)
    if rows.shape != (8192, 5, 128) or rows[:, 4].sum() != 1048061:
        raise ValueError("Unexpected Doc128 panel")
    net.eval().to(device)
    micro = 1 if args.check_cpu else 32
    parts = []
    for offset in range(0, 1 if args.check_cpu else len(rows), micro):
        x, y, seg, pos, mask = torch.as_tensor(rows[offset:offset+micro], device=device, dtype=torch.long).unbind(1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = net(x, seg, pos)[0]
        parts.append(document_sums(logits, y, mask))
        del logits
    nll, count, end_nll, end_count = [torch.cat(a).cpu().numpy() for a in zip(*parts)]
    if not np.isfinite(nll).all():
        raise ValueError("Nonfinite document loss")
    if args.check_cpu:
        print(args.arm, "Doc128 CPU forward", rows.shape, int(count.sum()))
        return
    if count.sum() != 1048061 or end_count.sum() != 28:
        raise ValueError("Unexpected live or EOS count")
    meta = dict(arm=args.arm, run_id=state["run_id"], step=args.step,
                ckpt_sha256=args.export_sha256 or state["recovery_sha256"],
                set_sha256=DOC128_SHA, width=128, windows=len(rows), micro=micro, targets=int(count.sum()),
                eos_targets=int(end_count.sum()), mean_nll=float(nll.sum()/count.sum()),
                mean_nll_no_eos=float((nll-end_nll).sum()/(count-end_count).sum()),
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), precision="bf16",
                model_py=MEMORY_L1[memory_family(args.arm)][1]["model"])
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "doc128.npz").open("xb") as dest:
        np.savez(dest, nll=nll, targets=count, eos_nll=end_nll, eos_targets=end_count, meta=json.dumps(meta))
    print(json.dumps(meta))


def load_checkpoint(arm, step, export_sha256, device, *, context=512,
                    recovery=None, recovery_sha256=None):
    """Load the verified native model once for evaluation or an in-memory research fit."""
    from tokenizers import Tokenizer

    compass = arm in COMPASS
    root = f"/srv/wNVM/t64/{COMPASS[arm][0]}" if compass else f"{RUNS}/{arm}"
    stage = f"{root}/run/train{step}"
    if arm == "pkm-507-mid":
        receipt = json.loads(read("wrx80", root + "/run/train262144/identity.json"))["identity"]
        raw = recovery.read_bytes()
    else:
        receipt = json.loads(read("wrx80", stage + "/receipt.json"))
        raw = verify(read("wrx80", stage + "/export/model.pt"), export_sha256)
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    del raw
    validate(arm, step, export_sha256 or recovery_sha256, receipt, state)
    for key in tuple(os.environ):
        if key.startswith("T64_"):
            del os.environ[key]
    os.environ.update({k: v for k, v in state["env"].items() if k.startswith("T64_")})
    if context == 128 and arm in MEMORY:
        os.environ["T64_CONTEXT"] = "128"
    for flag in ("FLEX_ATTN", "COMPILE_ATTN", "COMPILE_ROUTE", "COMPILE_TAIL", "COMPILE_VISIT", "ROUTE_ALL"):
        os.environ["T64_" + flag] = "0"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    l1 = sys.modules["l1"] = ModuleType("l1")
    l1.__path__ = []
    if arm not in MEMORY:
        l1.recipe_flags = module("l1.recipe_flags", "work/trainer_core/l1/recipe_flags.py",
                                 "bb400d50fbc262e68fe7a11125490a064c35dbad8b26235f885ab4886ebc545d")
    if compass:
        if arm in MEMORY:
            model = load_memory(l1, arm, device)
        else:
            model = module("l1.model", "work/trainer_core/l1/model.py",
                           "51949f7c9d668c46437ef8cd97182bbc725b01c1417148e71fb851e4898be24c",
                           "7afaa51e2076cd403153ae88803134a1bf7c4c30")
        token_sha = COMPASS_TOKENIZER
        token_bytes = read("wrx80", "/srv/wNVM/t64/quality-panel-20261222/tokenizer.json")
        vocab = SimpleNamespace(size=2048, pad=2048, bos=None, eos=0, lf=199)
    else:
        if arm == "s5-gdn2":
            model = module("l1.model", "work/trainer_core/l1/model.py",
                           "148798096cfd200af94545db4b92ff97ab4313b69aa7a81924e747273846e24e",
                           "ac691e680abb26c074ba8a92358664cff98c3ef9")
        elif arm in ATTENTION_ARMS:
            model = module("l1.model", "work/trainer_core/l1/model.py",
                           "39286db5e837bce2ee46a3b2620132dceb667960c167daa85db9f1fe5fd43699",
                           "958fe953ce3b3e70d0431076333a9b034f029c57")
        else:
            model = module("l1.model", "work/trainer_core/l1/model.py",
                           "76438b632275593b953c4cb9094d80cbc58cc99069615153257affd1525ad6ab")
        token_sha = TOKENIZER_SHA
        token_bytes = read("flux", str(TOKENIZER))
        vocab = SimpleNamespace(size=4100, pad=0, bos=1, eos=2, lf=201)
    native = module("native_lm_eval", "pkg-launch/experiments/native_lm_eval.py",
                    "dee63ba5cb421fd4674de6086ebc282971b518e766a465123144d2679ed774d6",
                    "35f6b3c8866be2ca63b0721f698b01178d029a34")
    tok = Tokenizer.from_str(verify(token_bytes, token_sha).decode())
    if (model.CONTEXT != context or tok.get_vocab_size() != vocab.size
            or tok.decode([vocab.lf], skip_special_tokens=False) != "\n"):
        raise ValueError("Wrong native vocabulary or context")
    net = model.R1(gqa=True, grouped=device == "cuda", backend="torch")
    if getattr(model, "VOCAB", net.embedding.num_embeddings) != vocab.size:
        raise ValueError("Native head and vocabulary disagree")
    net.load_state_dict(state.pop("model"), strict=True)
    return net, tok, vocab, native, model, state, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=[*REFINEMENTS, *COMPASS])
    parser.add_argument("--step", required=True, type=int)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--export-sha256")
    source.add_argument("--recovery-sha256")
    parser.add_argument("--recovery", type=Path, help="Pipe from pkm_recovery.py --emit")
    parser.add_argument("--panel", choices=("arc", "broad64", "doc128", "visitor32", "prose64", "english", "attention",
                                            "span", "span-choice", "span-front", "span-short"),
                        default="visitor32")
    codec = parser.add_mutually_exclusive_group()
    codec.add_argument("--bare", action="store_true", help="Only the request and an LF on Broad64")
    codec.add_argument("--lexical-w4", action="store_true")
    codec.add_argument("--lexical-w8", action="store_true")
    codec.add_argument("--binding-suffix", type=Path, metavar="SAVED",
                       help="Resume only S6's initial LF on the two binding orders from 1043.")
    codec.add_argument("--span-cache", action="store_true",
                       help="Compare FP16 and scaled signed KV8 on mixed-window S5 FullSpan.")
    codec.add_argument("--gate-w4", action="store_true",
                       help="Round only S5 channel gate weights. Biases and KV are unchanged.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-cpu", action="store_true")
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()
    midpoint = args.arm == "pkm-507-mid"
    if (midpoint != bool(args.recovery_sha256) or midpoint != bool(args.recovery)
            or midpoint and (args.step != 245760 or args.panel not in ("broad64", "doc128"))):
        parser.error("Use the 507 recovery pipe only for midpoint Broad64 and Doc128")
    if args.bare and args.panel != "broad64":
        parser.error("--bare applies only to Broad64")
    if args.binding_suffix and (args.arm, args.step, args.panel) != ("s6-deep32", 8192, "attention"):
        parser.error("Use --binding-suffix with the 8192 S6 attention panel")
    if args.span_cache and (args.arm, args.step, args.panel) != ("s5-lex32", 8192, "span"):
        parser.error("Use --span-cache with the 8192 S5 FullSpan panel")
    if args.gate_w4 and args.arm != "s5-channel":
        parser.error("Gate-only W4 requires the unmodified s5-channel export")
    placement = args.panel in ("span-front", "span-short")
    span = placement or args.panel in ("span", "span-choice")
    compass = args.arm in COMPASS
    documents = args.panel == "doc128"
    if documents and args.arm not in MEMORY:
        parser.error("Doc128 needs a native Compass product-key memory arm")
    if compass and (args.panel not in ("visitor32", "broad64", "doc128") or args.bare or args.lexical_w4 or args.lexical_w8):
        parser.error("Use a standard Compass comparison")
    device = "cpu" if args.check_cpu else "cuda"
    net, tok, vocab, native, model, state, receipt = load_checkpoint(
        args.arm, args.step, args.export_sha256, device, context=128 if documents else 512,
        recovery=args.recovery, recovery_sha256=args.recovery_sha256)
    if documents:
        return doc128(net, state, args, device)
    token_sha = COMPASS_TOKENIZER if compass else TOKENIZER_SHA
    if args.gate_w4 or args.span_cache:
        qat = module("l1.qat", "work/trainer_core/l1/qat.py",
                     "9c78f349185b3e6ab1022a846c5ff5c24436dae1246506a777e2f9256d565a3c",
                     "ac691e680abb26c074ba8a92358664cff98c3ef9")
    if args.gate_w4:
        round_channel_gates(net, qat)
    if args.lexical_w4 or args.lexical_w8:
        if args.export_sha256 != "b08fbff3a8ccc536f7d2d49eb18d34369997f92d7657ad6569b186fbf9204655":
            raise ValueError("The width-64 codec test requires frozen 787")
        if args.lexical_w4:
            hook = module("klm_lexical_w4", LEXICAL,
                          "ebc9f10d42ba54aabf4a85d4f606c79c07240dd24be647e7242da9a0604ba49f")
        else:
            hook = module("klm_lexical_w8", LEXICAL.replace("_w4.py", "_w8.py"),
                          "a5926e3505e726306bf83558c9a6dd2db5a3be9d98ad64afe43418231490ed5a")
        hook.install(net)
    lm = native.NativeLM(net.to(device), tok, context=model.CONTEXT, device=device,
                         batch_size=16, vocab=vocab, tokenizer_id="tensor64-" + token_sha)
    if args.binding_suffix:
        return s6_binding(lm, args.binding_suffix, args, state["run_id"])
    if args.panel == "arc":
        if args.check_cpu:
            from lm_eval.api.instance import Instance
            question = "Question: Which word names a color?\nAnswer:"
            requests = [Instance("loglikelihood", {}, (question, item), i)
                        for i, item in enumerate((" red", " stone"))]
            scores = lm.loglikelihood(requests)
            if len(scores) != 2 or not torch.isfinite(torch.tensor([s[0] for s in scores])).all():
                raise ValueError("Expected two finite log likelihoods")
            print(args.arm, state["progress"], "ARC likelihood preflight", scores)
            return
    elif args.panel == "broad64":
        requests = native.broad_requests(verify(read("studio", BROAD64), BROAD_SHA), bare=args.bare)
        if args.check_cpu:
            prompts = [lm.tok_encode(prompt) for prompt in requests.values()]
    elif args.panel == "english":
        scorer, panels, records, prompts = english(lm)
    else:
        scorer = module("evidence_practice", "pkg-launch/experiments/evidence_practice.py",
                        "bb010d75facdec5fa6a96454e4619fa8e9ba68e39147aa326d412487d95fc4cd",
                        "411c8e9b54fbb3ede269443900a83e50abd3e8c4")
        parts = transfer_panels(scorer, "span" if args.panel == "span-choice" else args.panel)
        if args.panel == "span-choice" or placement:
            choice = module("fact_assignment", "pkg-launch/experiments/fact_assignment.py",
                            "fefdf39a8eed90856fcf41253f05822ef3c41e8ce3307a106e999d6bf757c527",
                            "e2ef0f1dce82a5b500120ea6d2c2541a5083d1ac")
        if args.check_cpu:
            prompts = []
            for part, sha in parts.values():
                rows = (scorer.visitor_prompts(part) if sha == scorer.VISITOR32
                        else [json.loads(line) for line in part.splitlines()])
                prompts.extend(lm.tok_encode(r["prompt"]) for r in rows)
    if args.check_cpu:
        if args.arm == "s5-gdn2":
            # The real packed delta kernel needs CUDA. Check the state and panel on CPU.
            if max(map(len, prompts)) + (1 if args.panel == "broad64" else 12 if span else 40) > 128:
                raise ValueError("Prompt too long")
            print(args.arm, state["progress"], "FLA loaded, no CPU forward", len(prompts), max(map(len, prompts)))
            return
        with torch.inference_mode():
            out = lm._logits([prompts[0]])
            if args.span_cache:
                for mode in ("fp16", "kv8"):
                    with stored_kv(model, mode, qat) as info:
                        x = lm._logits([prompts[0]])
                    if (info["kv_reads"] != 24 or x.equal(out) or
                            not torch.isfinite(x[..., vocab.eos:vocab.size]).all()):
                        raise ValueError("Expected only KV storage to change the 24 reads")
                    print(info)
                torch.testing.assert_close(out, lm._logits([prompts[0]]), rtol=0, atol=0)
            elif span and not placement:
                with all_layers_full(model):
                    opened = lm._logits([prompts[0]])
                torch.testing.assert_close(out[:, :96], opened[:, :96])
                if (out[:, 96:].equal(opened[:, 96:]) or
                        not torch.isfinite(opened[..., vocab.eos:vocab.size]).all()):
                    raise ValueError("Expected a finite change beyond the local window")
        cap = 1 if args.panel == "broad64" else 12 if span else 40
        # Compass includes EOS 0. KLM masks its two leading reserved rows.
        usable = out[..., vocab.eos:vocab.size]
        choices = out.argmax(-1)
        if (out.shape[-1] != net.embedding.num_embeddings or not torch.isfinite(usable).all()
                or not ((choices >= vocab.eos) & (choices < vocab.size)).all()
                or max(map(len, prompts)) + cap > 128):
            raise ValueError("Invalid logits or prompt length")
        print(args.arm, state["progress"], out.shape, len(prompts), max(map(len, prompts)))
        return
    meta = dict(run_id=state["run_id"], step=args.step, export_sha256=args.export_sha256,
                tokenizer_sha256=token_sha, manifest_sha256=state["data_sha"], precision="bf16")
    if compass:
        meta["data_digest"] = receipt["data_digest"]
    if args.arm in MEMORY:
        meta["memory_arm"] = args.arm
        meta["memory_reads"] = 2 if args.arm == "pkm-p1c" else 3
    if midpoint:
        del meta["export_sha256"]
        meta["recovery_sha256"] = state["recovery_sha256"]
    if args.gate_w4:
        meta["gate_codec"] = "w4-8x64-q15"
    if args.lexical_w4 or args.lexical_w8:
        meta["lexical_codec"] = "x5r-w4" if args.lexical_w4 else "n1-w8"
    if args.panel == "arc":
        # Use the native 512-token context and unchanged harness defaults.
        save(args.out, "full", {"tensor64": meta}, native.stock_arc(lm), default=str)
    elif args.panel == "broad64":
        if args.bare:
            meta["interface"] = "base_request_lf"
        save(args.out, "broad64-bare" if args.bare else "broad64",
             dict(meta, panel_sha256=BROAD_SHA), native.broad_answers(lm, requests))
    elif args.panel == "english":
        save(args.out, "bpb", meta, dict(held_sha256=HELD, **scorer.likelihood(lm, records)))
        for name, texts in panels.items():
            save(args.out, name, meta, dict(panel_sha256=PANELS[name][2], cap=40,
                                            answers=scorer.answers(lm, texts)))
    elif placement:
        # Only the original mixed window. The intervening-text controls are saved.
        part, sha = parts["span"]
        label = args.panel.removeprefix("span-")
        treatment = dict(meta, attention_window="mixed96", filler="front" if label == "front" else "removed")
        save(args.out, args.panel, treatment, scorer.transfer_answers(lm, part, sha, cap=12))
        save(args.out, "choice-" + label, treatment, span_choice(lm, part, sha, choice.measure))
    elif args.panel == "span-choice":
        save(args.out, "choice-mixed", dict(meta, attention_window="mixed96"),
             span_choice(lm, *parts["span"], choice.measure))
        with all_layers_full(model):
            save(args.out, "choice-full", dict(meta, attention_window="full"),
                 span_choice(lm, *parts["span"], choice.measure))
    elif args.span_cache:
        part, sha = parts["span"]
        for mode in ("fp16", "kv8"):
            with stored_kv(model, mode, qat) as info:
                result = scorer.transfer_answers(lm, part, sha, cap=12)
            if info["kv_reads"] % 24:
                raise ValueError("Incomplete cache pass")
            save(args.out, "span-" + mode, dict(meta, attention_window="mixed96", **info), result)
    elif args.panel == "span":
        part, sha = parts["span"]
        save(args.out, "span-mixed", dict(meta, attention_window="mixed96"),
             scorer.transfer_answers(lm, part, sha, cap=12))
        with all_layers_full(model):
            save(args.out, "span-full", dict(meta, attention_window="full"),
                 scorer.transfer_answers(lm, part, sha, cap=12))
    else:
        for name, (part, sha) in parts.items():
            save(args.out, name, meta, scorer.transfer_answers(lm, part, sha))


if __name__ == "__main__":
    main()
