"""Train T1 reply adapters or explicitly invoke a separate legacy evaluation."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

import torch
from tokenizers import Tokenizer

ENGINE = "05367a9b33d7b11d573de7694b66abc797bdb1c529664215fba9c4afa5c8000f"
PYRA = "1a76cdfdfd51f95b8e70a60d9e7df3074a92b0f654d0cd4b6c40d28c77edf711"
PANEL = "ab4b021a68b44cefc1e5b8afe81dd9c0deb3fbad408fdb3bc7c6ac5f5befea30"
NATIVE = "dee63ba5cb421fd4674de6086ebc282971b518e766a465123144d2679ed774d6"
CODEC = "e2be5ae6c488bf77acd68ab2444f4aec21b8ea840e602a7fdd9346b4d44b0ef0"
ENGLISH = "20023721c86a59dcc33e77d13346f504af9ac5f00b830a569c630709fd9f759f"
TRAINER = "721592e2212baf3d7baf585849b6866ccf33569920bab5b1a7503d0b2c8b5949"
UNIFORM_TRAINER = "42f92d45ed177974433af304bfa6bf570d3f99c9515de841669eed0ad9b22902"
QA2 = "daed17fa507f2d51a5e22896d3a863991f2f6a45fecf63504115f0aa7c5bf4c4"
PUBLIC_CHAT = "c71bdc0bbe2e591303f1780071749eff66447b4c146c88fa124ff7f8c0d399fa"
CHAT_PLAN = "t1-public-chat-qa2-v1"
PROMPT25_ARM = "qa2-prompt25"
PROMPT25_WEIGHT = .25
PROMPT25_COUNTS = dict(prompt_targets=25506, router_padding=21687, target_weight=33499.5,
                       last_update_prompt_targets=66, last_update_reply_targets=95)
CHAT_ARMS = {"public-chat": PUBLIC_CHAT, "matched-qa2": QA2, PROMPT25_ARM: QA2}
CHAT_COUNTS = (666, 27123, 84)
CLEAN_ARM = "clean-selection"
CLEAN_PLAN = "t1-public-chat-clean-v1"
CLEAN_REPLACEMENTS = 61
CHAT_ARC_PAIRING = "92860142a241c70edc314dca8c88d5900b48b7afe347fa2b6f136ac4018c96da"
QUARTER_ARM = "qa2-public-quarter"
QUARTER_PLAN = "t1-qa2-public-quarter-v1"
QUARTER_SIZE = 4
QUARTER_TARGETS = 6781
EIGHTH_PLAN = "t1-qa2-public-eighth-v1"
EIGHTH_ARMS = {"qa2-public-eighth-a": (0, 3390), "qa2-public-eighth-b": (1, 3391)}
EIGHTH_SWAPS = (30, 46, 75)
EIGHTH_STREAM = "c402c9d421617144640f17d3a438c80a58fc5d9848005177b8dee9805cd31cd5"
QUARTER_STREAM_ARMS = (QUARTER_ARM, *EIGHTH_ARMS)
WINDOW512_ARMS = ("qa2-window512", "chat-qa2-window512")
WINDOW512_PLAN = "t1-chat-qa2-window512-v1"
WINDOW512_TRAINER = "5a8b75ab3d6ea005a51073716176ca83aa122b15d42110ccd0cc25f9c677d5dd"
WINDOW512_CONTEXT = 512
CHAT1M_ARM = "chat1m-window512"
CHAT1M_PLAN = "t1-chat1m-window512-v1"
CHAT1M_TARGETS = 1_000_000
SWAP_ARM = "chat1m-qa2-window512"
SWAP_PLAN = "t1-chat1m-qa2-window512-v1"
SWAP_QA = (2638, 119984)
STRONG_ARM = "qa2-strong-window512"
STRONG_PLAN = "t1-qa2-strong-window512-v1"
STRONG_QA = (7636, 352403)
CONCISE_ARM = "qa2-concise-window512"
CONCISE_PLAN = "t1-qa2-concise-window512-v1"
PREFIX_BATCH = {STRONG_ARM: 12, CONCISE_ARM: 16}
PREFIX_UPDATES = 928
UL_ARM = "chat1m-qa2-ul-window512"
UL_PIN = "6e193664a8db32530948a92be26e58a6d50191eba45dd3edee3d9fafdb5baf37"
UL_OBJECTIVE = "answer-ce-plus-reply-trigram-unlikelihood-v1"
SWAP_FITS = (SWAP_ARM, UL_ARM)
WINDOW512_FITS = (*WINDOW512_ARMS, CHAT1M_ARM, *PREFIX_BATCH, *SWAP_FITS)
REPLY_PLANS = (dict.fromkeys(CHAT_ARMS, CHAT_PLAN)
               | {CLEAN_ARM: CLEAN_PLAN, QUARTER_ARM: QUARTER_PLAN}
               | dict.fromkeys(EIGHTH_ARMS, EIGHTH_PLAN)
               | dict.fromkeys(WINDOW512_ARMS, WINDOW512_PLAN)
               | {CHAT1M_ARM: CHAT1M_PLAN, STRONG_ARM: STRONG_PLAN, CONCISE_ARM: CONCISE_PLAN}
               | dict.fromkeys(SWAP_FITS, SWAP_PLAN))
QA2_ROWS = 8261
OPEN_THINK = "5ebef64e171704c81d2de9f1b8014fb3c807ace345ef0820e1f522ce2f4b8d9f"
WRX_LIB = "8b7f59d14ec263a95a49db9bb5d3239bf62ea1d1e52550db5e67e62754451d71"
CONTROL = {
    6144: "5c59810d6edd3bfacb76a93ebbefa47bc02050df873586feff4c3e95aae4f69b",
    8192: "0de5bfa05b4e8f77ad5499981995fac51d3b8eaead30c358a6e562e8a3b28e46",
    12288: "16e6ce130c39d5d7356d13caadd3fcea574b0cd078f0cfcd868866d8ab83b023",
    15872: "f5f187e5a31038febe0be7791ff7f9b047c17b197ca8810068ec6bb11d058aa1",
}
MIX_PARENTS = {
    12288: ("2954333547532260d7872e32926e73685b9ffb25",
            "e798141aa658633964d963d68da1fc79b5ce9fc48c2444b024e8a7ffe3c6689b",
            dict(branch="control", parent_branch="steady")),
    15872: ("54215f92bd387daba198502e7d86028caa246485",
            "a0d79963508ac42bf53905c33bdddb23bc6bb2f2c60fb66d99970ee6abe5efc5",
            dict(branch="span2048", parent_branch="control", train_span=2048)),
}
SPAN_STEP = 13824
SPAN_PARENTS = {
    "span128": ("61baa0d0b5fd8e26e1cf6300106e73c64ea55b81",
                "d5af87be88d2c4437fe55b70327e9740cf0b38af3497a3c86d0fdfe48ef00e78",
                dict(study="t1.mix.span128", branch="span128", parent_branch="control",
                     source_mix="compass", train_span=128, length=2048)),
    "span2048": ("deb77ba48c476531c2b480e56ef396fbf714303a",
                 "875fd111851e6f04e40d5c2e6a96e279aacea3fe3ac7f397d4c7f39a0adc0039",
                 dict(study="t1.mix.span2048", branch="span2048", parent_branch="control",
                      source_mix="compass", train_span=2048, length=2048)),
}
SPAN_BROAD = {
    "span2048": "88950043ae9c6adc53e2acae5803228badafadec9df8273b6fdc6581458fdbeb",
}


def check_mix_parent(state, step):
    recipe = state["recipe"]
    if step == SPAN_STEP:
        branch = recipe.get("branch")
        if branch not in SPAN_PARENTS:
            raise ValueError(f"Unexpected {step} parent branch {branch!r}")
        revision, source_pin, expected = SPAN_PARENTS[branch]
    else:
        revision, source_pin, metadata = MIX_PARENTS[step]
        expected = dict(study="t1.mix." + metadata["branch"], **metadata)
    if (state["step"] != step or state["revision"] != revision or state["source_sha256"] != source_pin
            or any(recipe.get(k) != v for k, v in expected.items())):
        raise ValueError(f"Unexpected {step} {expected['branch']} parent")


def check_span_parent(state, branch):
    check_mix_parent(state, SPAN_STEP)
    if state["recipe"]["branch"] != branch:
        raise ValueError(f"Checkpoint branch {state['recipe']['branch']} differs from --branch {branch}")


def paired_endpoint(step, arm, pairing):
    return ((step == 12288 and arm in REPLY_PLANS and (arm not in WINDOW512_FITS or arm in SWAP_FITS)) or
            (step == 15872 and arm in WINDOW512_FITS) or
            (step in (SPAN_STEP, 15872) and arm == "matched-qa2" and pairing == CHAT_ARC_PAIRING))


def digest(raw):
    return subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0]


def checked(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Unexpected input at {path}")
    return raw


def source(path, name, pin):
    mod = ModuleType(name)
    exec(compile(checked(path, pin), name, "exec"), mod.__dict__)
    return mod


def support(lm, rows, prompts, prefixes, preflight):
    requests, reasons = [], []
    for row, text, prefix in zip(rows, prompts, prefixes, strict=True):
        for option in row["choices"]:
            full = text + " " + option
            ids = lm.tok_encode(full)
            if ids[:len(prefix)] != prefix or not len(prefix) < len(ids) < 128:
                raise ValueError("Option changes the token boundary")
            requests.append((None, prefix, ids[len(prefix):]))
            if len(lm.tok_encode(full + "\nExplanation:")) >= 128:
                raise ValueError("No room for explanation")
    assert len(requests) == 129
    if preflight:
        print("Checked", len(requests), "choices")
        return
    scores = iter(lm._loglikelihood_tokens(requests))
    records = []
    for row, text in zip(rows, prompts, strict=True):
        logp = [next(scores)[0] for _ in row["choices"]]
        selected = max(range(len(logp)), key=logp.__getitem__)
        record = dict(id=row["id"], key=row["gold"], selected=selected, logp=logp)
        for label, index in (("chosen", selected), ("supplied", row["gold"])):
            if label == "supplied" and selected == index:
                record[label] = record["chosen"]
            else:
                record[label] = len(reasons)
                reasons.append(text + " " + row["choices"][index] + "\nExplanation:")
        records.append(record)
    replies = lm.first_line(reasons, total=128, skip_blank_lines=True)
    for text, answer in zip(reasons, replies, strict=True):
        answer["prompt_ids"] = lm.tok_encode(text)
        answer["generated"] = len(answer["tokens"]) + int(answer["stop"] is not None)
        assert len(answer["prompt_ids"]) + answer["generated"] <= 128
    counts = dict(n=len(records), correct=sum(r["selected"] == r["key"] for r in records),
                  requests=len(replies), generated=sum(a["generated"] for a in replies),
                  capped=sum(a["reason"] == "cap" for a in replies))
    return dict(records=records, counts=counts, explanations=replies)


def check_reply_input(arm, plan, pair_pin, clean_pin, *, quarter_pin=None, scoring=False):
    if plan != REPLY_PLANS.get(arm):
        raise ValueError("Paired child requires its matching arm and named reply input")
    if scoring and not pair_pin:
        raise ValueError("Paired scoring requires --reply-input-pin")
    if pair_pin is not None and (arm not in REPLY_PLANS or not re.fullmatch(r"[0-9a-f]{64}", pair_pin)):
        raise ValueError("--reply-input-pin requires a paired arm and a lowercase zhash")
    if arm == PROMPT25_ARM and (scoring or pair_pin is not None) and pair_pin != CHAT_ARC_PAIRING:
        raise ValueError("QA2 prompt25 requires the original 1424 pairing")
    if arm == CLEAN_ARM:
        if not clean_pin or not re.fullmatch(r"[0-9a-f]{64}", clean_pin):
            raise ValueError("Clean selection requires --clean-stream-pin with a lowercase zhash")
    elif clean_pin is not None:
        raise ValueError("--clean-stream-pin requires the clean-selection arm")
    if arm in QUARTER_STREAM_ARMS:
        if not quarter_pin or not re.fullmatch(r"[0-9a-f]{64}", quarter_pin):
            raise ValueError("QA2 quarter or eighth requires --quarter-stream-pin with a lowercase zhash")
        if arm in EIGHTH_ARMS and quarter_pin != EIGHTH_STREAM:
            raise ValueError("QA2 eighth requires the original 1454 quarter stream")
    elif quarter_pin is not None:
        raise ValueError("--quarter-stream-pin requires a QA2 quarter or eighth arm")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--step", type=int, choices=(*CONTROL, SPAN_STEP), required=True)
    cli.add_argument("--branch", choices=SPAN_PARENTS, help="Parent branch for step 13824")
    cli.add_argument("--fanout", type=int, choices=(2, 3, 4), default=4)
    cli.add_argument("--profile", choices=("early4", "late4"))
    study = cli.add_mutually_exclusive_group()
    study.add_argument("--support", action="store_true")
    study.add_argument("--compact", action="store_true")
    study.add_argument("--everyday", type=Path, help="Pinned common Everyday96 scorer")
    legacy_fit = ("short", "short-kd", "uniform", "uniform-kd", "full", "ot-short", "ot-base")
    study.add_argument("--fit", choices=(*legacy_fit, *REPLY_PLANS))
    cli.add_argument("--init", type=Path)
    study.add_argument("--child", type=Path)
    cli.add_argument("--adapted", type=Path, help="T1 reply checkpoint for Everyday")
    cli.add_argument("--qa", type=Path)
    cli.add_argument("--trainer", type=Path)
    cli.add_argument("--ul", type=Path, help="Pinned reply-local unlikelihood objective for the UL fit")
    cli.add_argument("--chat", type=Path, help="Selected public-chat JSONL stream for paired fits")
    cli.add_argument("--clean", type=Path, help="Clean-selection JSONL in original chat slot order")
    cli.add_argument("--clean-stream-pin", help="Expected zhash of the clean-selection JSONL")
    cli.add_argument("--quarter", type=Path, help="QA2-quarter public turns in ascending replacement-slot order")
    cli.add_argument("--quarter-stream-pin", help="Expected zhash of the quarter JSONL")
    cli.add_argument("--window512-manifest", type=Path, help="Selected 512-token data recipe")
    cli.add_argument("--reply-input", choices=dict.fromkeys(REPLY_PLANS.values()),
                     help="Named paired reply inputs")
    cli.add_argument("--reply-input-pin", help="Expected pairing zhash, required when scoring")
    cli.add_argument("--reply-arm", choices=REPLY_PLANS, help="Expected paired child arm when scoring")
    for key in ("codec", "ggml", "broad", "base"):
        cli.add_argument("--" + key, type=Path)
    for key in ("panel", "native"):
        cli.add_argument("--" + key, type=Path, help="Legacy evaluation only")
    for key in ("engine", "checkpoint", "tokenizer"):
        cli.add_argument("--" + key, type=Path, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--preflight", action="store_true")
    args = cli.parse_args()
    if args.fit:
        if args.panel or args.native:
            cli.error("Remove --panel and --native from training launchers")
    elif not (args.panel and args.native):
        cli.error("Evaluation requires --panel and --native")
    if (args.step == SPAN_STEP) != (args.branch is not None):
        cli.error("Step 13824 requires --branch. Other steps do not accept --branch.")
    if args.profile and (args.fanout != 3 or args.fit not in ("short", "short-kd")):
        cli.error("Layer profiles use the mean-three short recipe")
    if args.fanout != 4 and (args.step != 12288 or args.fit not in ("short", "short-kd")):
        cli.error("Reduced fanout uses the 12288 short fits")
    if args.compact and None in (args.codec, args.ggml, args.broad, args.base):
        cli.error("--compact requires --codec, --ggml, --broad and --base")
    if args.adapted and not args.everyday:
        cli.error("--adapted requires --everyday")
    mix_parent = args.step in MIX_PARENTS or args.step == SPAN_STEP
    if (args.fit or args.child or args.adapted) and args.step != 6144 and not mix_parent:
        cli.error("Reply comparison requires a supported parent")
    paired_arm = args.fit if args.fit in REPLY_PLANS else args.reply_arm
    if args.reply_arm and not (args.child or args.adapted):
        cli.error("--reply-arm requires --child or --adapted")
    try:
        check_reply_input(paired_arm, args.reply_input, args.reply_input_pin, args.clean_stream_pin,
                          quarter_pin=args.quarter_stream_pin, scoring=args.reply_arm is not None)
    except ValueError as exc:
        cli.error(str(exc))
    if bool(args.window512_manifest) != (args.fit in WINDOW512_FITS):
        cli.error("--window512-manifest is required only for the 512-token fits")
    if bool(args.ul) != (args.fit == UL_ARM):
        cli.error("--ul is required only for the unlikelihood fit")
    if args.fit in WINDOW512_FITS and not args.preflight and args.reply_input_pin is None:
        cli.error("512-token fit requires --reply-input-pin after data preflight")
    if bool(args.chat) != (args.fit in REPLY_PLANS):
        cli.error("--chat is required only for paired fits")
    if bool(args.clean) != (args.fit == CLEAN_ARM):
        cli.error("--clean is required only for clean-selection fits")
    if bool(args.quarter) != (args.fit in QUARTER_STREAM_ARMS):
        cli.error("--quarter is required only for QA2 quarter or eighth fits")
    if (paired_arm or args.step in (SPAN_STEP, 15872)) and not paired_endpoint(
            args.step, paired_arm, args.reply_input_pin):
        cli.error("Use a supported parent. Only the chat1m QA2 comparison also uses 512 tokens at step 12288.")
    if args.step == 12288 and args.fit not in (None, "short", "short-kd", "uniform", "uniform-kd", *REPLY_PLANS):
        cli.error("The 12288 comparison supports short, uniform and paired chat arms")
    if args.fit in ("uniform", "uniform-kd") and args.step != 12288:
        cli.error("Uniform comparison uses the 12288 parent")
    if args.fit == CHAT1M_ARM and args.qa is not None:
        cli.error("chat1m-window512 does not accept --qa")
    if args.fit and not (args.trainer and (args.qa or args.fit in (CLEAN_ARM, CHAT1M_ARM))):
        cli.error("--fit requires --trainer and the recipe's source stream")
    if (args.fit == "ot-short") != bool(args.init):
        cli.error("--init is required only for ot-short")
    engine = source(args.engine, "v6_throughput", ENGINE)
    tok = Tokenizer.from_str(checked(args.tokenizer, PYRA).decode())
    state = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    recipe = state["recipe"]
    if args.step == SPAN_STEP:
        check_span_parent(state, args.branch)
    elif mix_parent:
        check_mix_parent(state, args.step)
    elif recipe["study"] != "t1.pretraining.compass":
        raise ValueError("Wrong T1 pretraining study")
    if (state["step"] != args.step
            or recipe["name"] != "T1" or recipe["origin"] != "random"
            or recipe["engine"] != ENGINE or recipe["tokenizer"] != PYRA or recipe["vocab_size"] != 16384):
        raise ValueError("Wrong T1 checkpoint")
    device = "cpu" if args.preflight else "cuda"
    model = engine.build(False, device, vocab_size=16384, bos_token_id=None).eval()
    model.config.pad_token_id = 0
    model.load_state_dict(state["model"], strict=True)
    if args.fanout != 4:
        model.config.num_experts_per_tok = model.num_experts_per_tok = args.fanout
        widths = [args.fanout] * 12
        if args.profile:
            widths = [4] * 6 + [2] * 6
            if args.profile == "late4":
                widths.reverse()
        for layer, width in zip(model.model.layers, widths, strict=True):
            layer.mlp.gate.top_k = layer.mlp.top_k = width
    assert model.lm_head.weight is model.model.embed_tokens.weight
    if args.fit:
        adapt(args, state, model, tok, device)
    else:
        native = source(args.native, "native_lm_eval", NATIVE)
        evaluate(args, state, model, tok, native, device)


class ResponseModel(torch.nn.Module):
    """T1 layer-wise load balancing on non-padding positions only."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.widths = [layer.mlp.gate.top_k for layer in model.model.layers]

    def forward(self, x):
        out = self.model(x, use_cache=False, output_router_logits=True)
        probs = torch.stack(out.router_logits).reshape(12, -1, 24).float().softmax(-1)
        mask = x.reshape(1, -1, 1).ne(0).float()
        mask = mask / mask.sum()
        # Match each actual gate, including when the cut falls on tied logits.
        counts = torch.zeros_like(probs)
        for i, width in enumerate(self.widths):
            counts[i].scatter_(-1, probs[i].topk(width, dim=-1).indices, 1.)
        balance = ((counts * mask).sum(1) * (probs * mask).sum(1)).sum(-1).mean() * 24
        return out.logits, balance, None


TEACHER = dict(model="EmotionMachine/PyraLM-100M", revision="3e718b7d2d6ea32dbd0d7d8abbca540c0864ecf7",
               weights="76770738ad9aa8318a4b54aa2db2a82c11ef86a2fa2318228c0f203db58736a2",
               tokenizer=PYRA, temperature=1., weight=.3, vocab=16384, precision="fp32",
               capture="DistillKit OnlineSignalSource 59573b8b", control_job=1248)


def online_teacher(device):
    """Use the resident snapshot in memory. Only the student enters the optimizer."""
    from distillkit import signals
    from safetensors.torch import load

    checked(Path(signals.__file__), "c1ed0e54478e4a45f68baf240decfb73026fdbd4ef0cef6e9ea48c74b6855306")
    root = "/mnt/d/t64/hf/hub/models--EmotionMachine--PyraLM-100M/snapshots/" + TEACHER["revision"]

    def fetch(filename, pin):
        data = subprocess.check_output(["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                                        "flux", "cat", root + "/" + filename])
        if subprocess.check_output(["zhash", "-"], input=data).decode().split()[0] != pin:
            raise ValueError(f"Unexpected Pyra teacher file {filename}")
        return data

    cfg = json.loads(fetch("config.json", "0bbb51839d848d917b64e64345edffa57677a3c92740cc6dbf3533f50e2d9554"))
    assert [cfg[k] for k in ("pad_token_id", "eos_token_id", "vocab_size")] == [0, 1, 16384]
    package = "_t1_pyra"
    sys.modules[package] = ModuleType(package)
    for name, pin in (
        ("configuration_pyralm_next", "52eaed5ba408d68736b331fbbfd4440138c110a3978b710ed406162447a8dd8a"),
        ("attention", "6102a462c2ac4e1917910c01be9b84aa87d21354a5ec65ca36932ff684ca6e70"),
        ("modeling_pyralm_next", "6f35aaa0ba0bbea4e107d49ee765e264d72c8ba3556a4ef00c4e05c8ff9a64e8"),
    ):
        module = ModuleType(package + "." + name)
        # Streamed modules have no file for Transformers to inspect for kernel dispatch.
        filename = name + ".py"
        module.__package__ = package
        sys.modules[module.__name__] = module
        exec(compile(fetch(filename, pin), filename, "exec"), module.__dict__)
    model = module.PyraLMNextForCausalLM(module.PyraLMNextConfig.from_dict(cfg))
    weights = load(fetch("model.safetensors", TEACHER["weights"]))
    assert model.config.tie_word_embeddings and "lm_head.weight" not in weights
    model.tie_weights()
    assert model.lm_head.weight is model.model.embed_tokens.weight
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    model.load_state_dict(weights, strict=True)
    model.set_attention_backend("dense")
    return signals.OnlineSignalSource(model.float().eval().to(device), 16384, teacher_kwargs={"use_cache": False})


def reply_ce(logits, y, target):
    active = logits[y != -100].float()
    assert active.shape == target.shape and not target.requires_grad
    hard = torch.nn.functional.cross_entropy(active, y[y != -100])
    soft = torch.nn.functional.cross_entropy(active, target)
    return .7 * hard + .3 * soft, hard, soft


def teacher_step(net, optimizer, x, y, step, count, trainer, teacher, measurements):
    # Same schedule, precision, route penalty and clipping as e21d2578f lean_reply.update.
    assert count == 325
    progress = max(0, step - 16) / (count - 16)
    optimizer.param_groups[0]["lr"] = trainer.PEAK_LR * min(1, step / 16) * (.55 + .45 * math.cos(math.pi * progress))
    optimizer.zero_grad(set_to_none=True)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    with torch.no_grad():
        target = teacher.get_signal({"input_ids": x}).logits[y != -100].float().softmax(-1)
    end.record()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, aux, _ = net(x)
    loss, hard, soft = reply_ce(logits, y, target)
    (loss + .01 * aux).backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    measurements.append((start, end, torch.stack([hard.detach(), soft.detach()]), len(target)))
    return torch.stack([loss.detach(), aux.detach(), norm])


def match_chat_turns(chat, qa2):
    by_length = defaultdict(list)
    for row, (prompt, reply) in enumerate(qa2):
        by_length[len(reply)].append((row, len(prompt)))
    order = sorted(range(len(chat)), key=lambda i: (len(chat[i][1]), -len(chat[i][0])))
    selected = [0] * len(chat)
    for i in order:
        prompt, reply = chat[i]
        pool = by_length[len(reply)]
        if not pool:
            raise ValueError(f"Insufficient QA2 coverage at reply length {len(reply)}")
        slot = min(range(len(pool)), key=lambda j: (abs(pool[j][1] - len(prompt)), pool[j][0]))
        selected[i], _ = pool.pop(slot)
    return selected


def chat_identity(arm, pair_pin):
    turns, targets, updates = CHAT_COUNTS
    identity = dict(arm=arm, stream=CHAT_ARMS[arm], turns=turns, targets=targets,
                    updates=updates, trainer=TRAINER,
                    input_binding=dict(name=CHAT_PLAN, public_chat=PUBLIC_CHAT, qa2=QA2, pairing=pair_pin))
    if arm == PROMPT25_ARM:
        identity.update(PROMPT25_COUNTS, labels="weighted-prompt-answer-and-eos",
                        prompt_weight=PROMPT25_WEIGHT, reply_weight=1., pad_weight=0.,
                        loss_normalization="sum-of-weights-per-update")
    return identity


def clean_identity(stream_pin, pair_pin):
    turns, targets, updates = CHAT_COUNTS
    return dict(arm=CLEAN_ARM, stream=stream_pin, turns=turns, targets=targets,
                updates=updates, trainer=TRAINER,
                input_binding=dict(name=CLEAN_PLAN, public_chat=PUBLIC_CHAT, clean_stream=stream_pin,
                                   replacements=CLEAN_REPLACEMENTS, pairing=pair_pin))


def quarter_identity(stream_pin, pair_pin, arm=QUARTER_ARM):
    turns, targets, updates = CHAT_COUNTS
    if arm in EIGHTH_ARMS:
        _, public_targets = EIGHTH_ARMS[arm]
        replacements = turns // (2 * QUARTER_SIZE)
    else:
        public_targets = QUARTER_TARGETS
        replacements = turns // QUARTER_SIZE
    return dict(arm=arm, stream=stream_pin, turns=turns, targets=targets,
                public_targets=public_targets, qa2_targets=targets - public_targets,
                updates=updates, trainer=TRAINER,
                input_binding=dict(name=REPLY_PLANS[arm], public_chat=PUBLIC_CHAT, qa2=QA2,
                                   base_pairing=CHAT_ARC_PAIRING, quarter_stream=stream_pin,
                                   replacements=replacements, pairing=pair_pin))


def padded_positions(batches):
    return sum(len(batch) * max(len(prompt) + len(target) - 1 for prompt, target in batch)
               for batch in batches)


def prompt25_targets(x, y):
    reply = y.ne(-100)
    # The pinned collator reserves input ID 0 for padding.
    prompt = ~reply & x.ne(0)
    # The collator masks the prompt except where its last token predicts the first reply.
    labels = torch.where(prompt, x.roll(-1, dims=1), y)
    weights = reply.float() + PROMPT25_WEIGHT * prompt.float()
    return labels, weights


def prompt25_ce(logits, x, y):
    labels, weights = prompt25_targets(x, y)
    losses = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(),
                                               ignore_index=-100, reduction="none")
    return (losses * weights.flatten()).sum() / weights.sum()


def prompt25_step(net, optimizer, x, y, step, count, trainer):
    # Match the pinned lean_reply.update schedule, autocast, route term and clipping.
    warm = min(16, count)
    progress = max(0, step - warm) / max(1, count - warm)
    optimizer.param_groups[0]["lr"] = (trainer.PEAK_LR * min(1, step / warm)
                                       * (.55 + .45 * math.cos(math.pi * progress)))
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        logits, aux, _ = net(x)
        loss = prompt25_ce(logits, x, y)
        total = loss + .01 * aux
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return torch.stack([loss.detach(), aux.detach(), norm])


def check_prompt25_counts(train, update_targets, padding):
    prompts = [int((y.eq(-100) & x.ne(0)).sum()) for x, y in train]
    total = sum(prompts)
    counts = dict(prompt_targets=total, router_padding=padding,
                  target_weight=sum(update_targets) + PROMPT25_WEIGHT * total,
                  last_update_prompt_targets=prompts[-1], last_update_reply_targets=update_targets[-1])
    if counts != PROMPT25_COUNTS:
        raise ValueError(f"Unexpected QA2 prompt25 target counts: {counts}")


def chat_training_data(args, trainer, tok):
    def read_rows(path, pin):
        return [json.loads(line) for line in checked(path, pin).splitlines()]

    def encode(rows):
        return [trainer.encode_turn(tok, **row) for row in rows]

    def groups(turns):
        # Consecutive source slots share update boundaries across arms.
        return [turns[i:i + trainer.BATCH] for i in range(0, len(turns), trainer.BATCH)]

    def target_counts(batches):
        return [sum(len(reply) for _, reply in group) for group in batches]

    chat_rows = read_rows(args.chat, PUBLIC_CHAT)
    chat = encode(chat_rows)
    n, targets, updates = CHAT_COUNTS
    if len(chat) != n or sum(len(reply) for _, reply in chat) != targets:
        raise ValueError("Unexpected public-chat stream counts")
    if any(not 2 <= len(reply) <= 64 for _, reply in chat):
        raise ValueError("Unexpected paired source dimensions")
    chat_batches = groups(chat)
    chat_targets = target_counts(chat_batches)

    clean = args.fit == CLEAN_ARM
    if clean:
        clean_rows = read_rows(args.clean, args.clean_stream_pin)
        if len(clean_rows) != n:
            raise ValueError("Expected full clean-selection stream")
        slots = [i for i, (original, replacement) in enumerate(zip(chat_rows, clean_rows, strict=True))
                 if original != replacement]
        if len(slots) != CLEAN_REPLACEMENTS:
            raise ValueError("Expected 61 changed public-chat slots")
        control = encode(clean_rows)
        if any(len(old_reply) != len(new_reply) for (_, old_reply), (_, new_reply)
               in zip(chat, control, strict=True)):
            raise ValueError("Clean selection changed a slot's reply+EOS length")
        pairing = dict(clean_stream=args.clean_stream_pin, replacement_slots=slots, update_targets=chat_targets)
    else:
        qa2 = encode(read_rows(args.qa, QA2))
        if len(qa2) != QA2_ROWS:
            raise ValueError("Unexpected paired source dimensions")
        selected = match_chat_turns(chat, qa2)
        control = [qa2[i] for i in selected]
        pairing = dict(qa2_rows=selected, update_targets=chat_targets)
        if args.fit in QUARTER_STREAM_ARMS:
            qa2_pair_pin = trainer.digest(json.dumps(pairing, separators=(",", ":")).encode())
            if qa2_pair_pin != CHAT_ARC_PAIRING:
                raise ValueError("QA2 quarter requires the original 1424 pairing")
            public_rows = read_rows(args.quarter, args.quarter_stream_pin)
            slots = [row.pop("slot", None) for row in public_rows]
            if len(slots) != n // QUARTER_SIZE or any(
                type(slot) is not int or slot // QUARTER_SIZE != i for i, slot in enumerate(slots)
            ):
                raise ValueError("Expected one ordered replacement slot per complete QA2 quartet")
            public = encode(public_rows)
            if any(len(turn[1]) != len(control[slot][1]) for slot, turn in zip(slots, public, strict=True)):
                raise ValueError("QA2 quarter changed a slot's reply+EOS length")
            public_targets = sum(len(target) for _, target in public)
            if public_targets != QUARTER_TARGETS:
                raise ValueError("Expected 6781 supervised public targets in the QA2 quarter")
            if args.fit in EIGHTH_ARMS:
                offset, expected_targets = EIGHTH_ARMS[args.fit]
                # Two consecutive quartet donors belong to each complete batch.
                indices = [2 * i + (offset ^ (i in EIGHTH_SWAPS)) for i in range(len(slots) // 2)]
                slots = [slots[i] for i in indices]
                public = [public[i] for i in indices]
                if sum(len(target) for _, target in public) != expected_targets:
                    raise ValueError("Unexpected supervised public targets in the QA2 eighth arm")
            prompt_delta = sum(len(turn[0]) - len(control[slot][0])
                               for slot, turn in zip(slots, public, strict=True))
            base_padded = padded_positions(groups(control))
            for slot, turn in zip(slots, public, strict=True):
                control[slot] = turn
            pairing = dict(base_pairing=qa2_pair_pin, quarter_stream=args.quarter_stream_pin,
                           replacement_slots=slots, update_targets=chat_targets)

    control_batches = groups(control)
    if len(chat_targets) != updates or target_counts(control_batches) != chat_targets:
        raise ValueError("Paired update target counts differ")
    pair_pin = trainer.digest(json.dumps(pairing, separators=(",", ":")).encode())
    if args.fit == PROMPT25_ARM and pair_pin != CHAT_ARC_PAIRING:
        raise ValueError("QA2 prompt25 requires the original 1424 pairing")
    if args.reply_input_pin is not None and args.reply_input_pin != pair_pin:
        raise ValueError("Pairing differs from the expected zhash")

    batches = chat_batches if args.fit == "public-chat" else control_batches
    train = [trainer.collate(group) for group in batches]
    if [int(y.ne(-100).sum()) for _, y in train] != chat_targets:
        raise ValueError("Collated labels differ from the paired target counts")
    if clean:
        recipe = dict(clean_identity(args.clean_stream_pin, pair_pin), replacement_slots=slots)
    elif args.fit in QUARTER_STREAM_ARMS:
        recipe = dict(quarter_identity(args.quarter_stream_pin, pair_pin, args.fit),
                      replacement_slots=slots, prompt_tokens_delta=prompt_delta,
                      router_padding_delta=padded_positions(batches) - base_padded - prompt_delta)
    else:
        recipe = chat_identity(args.fit, pair_pin)
    recipe.update(update_targets=chat_targets, batch_size=trainer.BATCH, seed=trainer.SEED,
                  peak_lr=trainer.PEAK_LR, warmup=16, schedule="cosine-to-10pct",
                  optimizer="fresh-adamw", betas=[.9, .95], weight_decay=.1,
                  clip=1., balance=.01, context=128, passes=1, labels=recipe.get("labels", "answer-and-eos"),
                  router_padding=sum(x.numel() for x, _ in train)
                  - sum(len(p) + len(r) - 1 for group in batches for p, r in group))
    if args.fit == PROMPT25_ARM:
        check_prompt25_counts(train, chat_targets, recipe["router_padding"])
    return train, recipe


def swap_positions(lengths, count, targets):
    """Replace short complete answers while preserving both turns and total labels."""
    if not 0 < count < len(lengths):
        raise ValueError("Invalid QA2 replacement count")
    ordered = sorted((length, i) for i, length in enumerate(lengths))
    total = sum(n for n, _ in ordered[:count])
    for end in range(count, len(ordered) + 1):
        if total >= targets:
            group = ordered[end-count:end]
            if total > targets:
                if end == count:
                    break
                # The last shift overshot. Restore its outgoing turn in
                # exchange for a turn that removes exactly the excess.
                prior = ordered[end-count-1]
                remove = next((j for j, (n, _) in enumerate(group)
                               if n - prior[0] == total - targets), None)
                if remove is None:
                    break
                group[remove] = prior
            return sorted(i for _, i in group)
        if end < len(ordered):
            total += ordered[end][0] - ordered[end-count][0]
    raise ValueError("No whole-turn match in the short-answer window")


def window512_identity(arm, binding):
    if arm in PREFIX_BATCH:
        qa, chat = binding["shared"], binding["chat"]
        expected_chat = (PREFIX_BATCH[arm] * PREFIX_UPDATES - STRONG_QA[0],
                         CHAT1M_TARGETS - STRONG_QA[1])
        if (binding["name"] != REPLY_PLANS[arm] or binding["qa2"] != QA2
                or tuple(qa) != STRONG_QA or tuple(chat) != expected_chat):
            raise ValueError("Expected the stronger QA2 prefix and matching chat selection")
    elif arm == CHAT1M_ARM:
        if binding["name"] != CHAT1M_PLAN or binding["chat"][1] != CHAT1M_TARGETS:
            raise ValueError("Expected the one-million-target public chat binding")
        qa, chat = (0, 0), binding["chat"]
    elif arm in SWAP_FITS:
        qa, chat = binding["shared"], binding["chat"]
        if (binding["name"] != SWAP_PLAN or binding["qa2"] != QA2 or tuple(qa) != SWAP_QA
                or qa[1] + chat[1] != CHAT1M_TARGETS or qa[0] + chat[0] != 7424):
            raise ValueError("Expected the matched QA2 substitution")
    else:
        qa = binding["control"] if arm == WINDOW512_ARMS[0] else binding["shared"]
        chat = (0, 0) if arm == WINDOW512_ARMS[0] else binding["chat"]
    objective = dict(objective=UL_OBJECTIVE, objective_pin=UL_PIN, ul_weight=1.) if arm == UL_ARM else {}
    if arm in PREFIX_BATCH:
        objective.update(batch_size=PREFIX_BATCH[arm], updates=PREFIX_UPDATES)
    return dict(arm=arm, input_binding=binding, context=WINDOW512_CONTEXT, **objective,
                labels="answer-and-eos",
                trainer=WINDOW512_TRAINER, qa2_targets=qa[1], public_targets=chat[1],
                targets=qa[1] + chat[1], turns=qa[0] + chat[0])


def window512_pair_pin(seal):
    return digest(json.dumps(seal, sort_keys=True, separators=(",", ":")).encode())


def window512_training_data(args, trainer, tok):
    def complete(lines):
        turns = [trainer.encode_turn(tok, **json.loads(line)) for line in lines]
        if not turns or any(len(p) + len(r) > WINDOW512_CONTEXT for p, r in turns):
            raise ValueError("Expected complete turns within 512 tokens, including EOS")
        return turns

    manifest_raw = args.window512_manifest.read_bytes()
    manifest = json.loads(manifest_raw)
    public = manifest["chat"]
    if args.fit in PREFIX_BATCH:
        if args.step != 15872 or manifest.get("parent_step") != args.step or manifest.get("arm") != args.fit:
            raise ValueError("Expected the stronger QA2 selection for step 15872")
        chat = complete(checked(args.chat, public["stream_zhash"]).splitlines())
        qa = complete(checked(args.qa, QA2).splitlines()[:STRONG_QA[0]])
        if ([[len(p), len(r)] for p, r in chat] != [row[3:5] for row in public["rows"]]
                or public["targets"] != CHAT1M_TARGETS - STRONG_QA[1]):
            raise ValueError("Chat counts differ from the selection")
        if args.fit == CONCISE_ARM and any(len(p) + len(r) > 192 or not 48 <= len(r) <= 128
                                           for p, r in chat):
            raise ValueError("Expected complete concise chat turns")
        seal = dict(name=REPLY_PLANS[args.fit], manifest=digest(manifest_raw), public_chat=public["stream_zhash"],
                    qa2=QA2, shared=[len(qa), sum(len(r) for _, r in qa)],
                    chat=[len(chat), sum(len(r) for _, r in chat)])
        # Keep the step and reply-target budgets while varying turns per batch.
        original = trainer.BATCH
        try:
            trainer.BATCH = PREFIX_BATCH[args.fit]
            return window512_batches(args, trainer, qa + chat, seal)
        finally:
            trainer.BATCH = original
    if args.fit in (CHAT1M_ARM, *SWAP_FITS):
        # Both checkpoints use the exact selection originally made for 15872.
        # Parent identity is checked separately on checkpoint and child load.
        if (manifest.get("arm") != CHAT1M_ARM or manifest.get("parent_step") != 15872
                or not paired_endpoint(args.step, args.fit, None)):
            raise ValueError("Expected the original chat1m-window512 selection and a supported parent")
        public_raw = checked(args.chat, public["stream_zhash"])
        turns = complete(public_raw.splitlines())
        counts = [[len(p), len(r)] for p, r in turns]
        targets = sum(r for _, r in counts)
        if (counts != [row[3:5] for row in public["rows"]]
                or targets != public["targets"] or targets != CHAT1M_TARGETS):
            raise ValueError("Encoded turns disagree with the one-million-target selection")
        seal = dict(name=REPLY_PLANS[args.fit], manifest=digest(manifest_raw),
                    public_chat=public["stream_zhash"], chat=[len(turns), targets])
        if args.fit in SWAP_FITS:
            n, labels = SWAP_QA
            qa = complete(checked(args.qa, QA2).splitlines()[:n])
            positions = swap_positions([r for _, r in counts], n, labels)
            if (sum(len(r) for _, r in qa) != labels
                    or sum(counts[i][1] for i in positions) != labels):
                raise ValueError("QA2 substitution changed the label budget")
            for i, turn in zip(positions, qa, strict=True):
                turns[i] = turn
            seal.update(qa2=QA2, shared=[n, labels], positions=positions,
                        chat=[len(turns)-n, targets-labels])
        return window512_batches(args, trainer, turns, seal)

    qa = manifest["qa2"]
    lines = checked(args.qa, QA2).splitlines()
    n, shared_n = qa["control_rows"], qa["mixed_rows"]
    if qa["stream_zhash"] != QA2 or not 0 < shared_n < n <= len(lines):
        raise ValueError("Expected two selected prefixes of the pinned QA2 stream")
    control = complete(lines[:n])
    shared = control[:shared_n]
    control_targets = sum(len(r) for _, r in control)
    shared_targets = sum(len(r) for _, r in shared)
    public_raw = args.chat.read_bytes()
    chat = complete(public_raw.splitlines())
    chat_targets = sum(len(r) for _, r in chat)
    if (control_targets != qa["control_targets"] or shared_targets != qa["mixed_targets"]
            or len(chat) != len(public["rows"]) or chat_targets != public["targets"]):
        raise ValueError("Encoded turns disagree with the 512-token selection")
    whole_turn = max(len(r) for _, r in control + chat)
    if (abs(chat_targets + shared_targets - control_targets) > whole_turn
            or abs(chat_targets - shared_targets) > whole_turn):
        raise ValueError("Expected the same target budget and half public targets to whole-turn precision")
    seal = dict(name=WINDOW512_PLAN, manifest=digest(manifest_raw),
                qa2=QA2, public_chat=digest(public_raw),
                control=[n, control_targets], shared=[shared_n, shared_targets],
                chat=[len(chat), chat_targets])
    turns = control if args.fit == WINDOW512_ARMS[0] else shared + chat
    return window512_batches(args, trainer, turns, seal)


def window512_batches(args, trainer, turns, seal):
    pair_pin = window512_pair_pin(seal)
    if args.reply_input_pin is not None and args.reply_input_pin != pair_pin:
        raise ValueError("512-token reply input differs from the expected pairing")
    recipe = window512_identity(args.fit, dict(seal, pairing=pair_pin))
    train = trainer.batches(turns, context=WINDOW512_CONTEXT)
    if args.fit in PREFIX_BATCH and len(train) != recipe["updates"]:
        raise ValueError("Stronger QA2 mix changed the update budget")
    update_targets = [int(y.ne(-100).sum()) for _, y in train]
    if sum(update_targets) != recipe["targets"]:
        raise ValueError("512-token collator changed the complete-turn target count")
    recipe.update(updates=len(train), update_targets=update_targets,
                  batch_size=trainer.BATCH, seed=trainer.SEED, peak_lr=trainer.PEAK_LR,
                  warmup=min(16, len(train)), schedule="cosine-to-10pct", optimizer="fresh-adamw",
                  betas=[.9, .95], weight_decay=.1, clip=1., balance=.01, passes=1,
                  max_input_positions=max(x.shape[1] for x, _ in train),
                  router_padding=sum(x.numel() for x, _ in train)
                  - sum(len(p) + len(r) - 1 for p, r in turns))
    return train, recipe


def adapt(args, state, model, tok, device):
    uniform = args.fit in ("uniform", "uniform-kd")
    window512 = args.fit in WINDOW512_FITS
    trainer_pin = WINDOW512_TRAINER if window512 else (UNIFORM_TRAINER if uniform else TRAINER)
    trainer = source(args.trainer, "lean_reply", trainer_pin)
    ot = args.fit.startswith("ot-")
    if args.init:
        initial = load_child(args, state, SimpleNamespace(model=model), {}, args.init)
        assert initial["arm"] == "short"
    paired = args.fit in REPLY_PLANS
    if window512:
        train, recipe = window512_training_data(args, trainer, tok)
        if args.fit == UL_ARM:
            ul = source(args.ul, "t1_reply_ul", UL_PIN)
            stats = ul.install(trainer, train)
            if ul.OBJECTIVE != recipe["objective"] or stats["ul_weight"] != recipe["ul_weight"]:
                raise ValueError("Unlikelihood objective differs from the expected treatment")
            recipe.update(stats)
    elif paired:
        train, recipe = chat_training_data(args, trainer, tok)
    elif ot:
        raw = checked(args.qa, OPEN_THINK)
        # Both starts use the identical first chunk. The remaining turns stay unused.
        lines = raw.splitlines()
        assert len(lines) == 19437
        turns = [trainer.encode_turn(tok, **json.loads(line)) for line in lines[:4096]]
        assert all(len(r) <= 24 for p, r in turns)
        train = trainer.batches(turns)
        recipe = dict(stream=OPEN_THINK, source_range=[0, len(turns)], batch_size=trainer.BATCH,
                      seed=trainer.SEED, peak_lr=trainer.PEAK_LR, warmup=16, schedule="cosine-to-10pct",
                      optimizer="fresh-adamw", betas=[.9, .95], weight_decay=.1, clip=1., balance=.01,
                      context=128, passes=1, labels="answer-and-eos")
        if args.init:
            recipe.update(initial_checkpoint=str(args.init), initial_recipe=initial)
    else:
        raw = checked(args.qa, QA2)
        train, recipe = trainer.training_data(tok, raw, uniform=True) if uniform else trainer.training_data(tok, raw)
        if args.fit in ("short", "short-kd"):
            # Use complete turns only. Never teach EOS at an artificial cutoff.
            turns = [trainer.encode_turn(tok, **json.loads(line)) for line in raw.splitlines()]
            turns = [(p, r) for p, r in turns if len(r) <= 24]
            train = trainer.batches(turns)
    if args.fit != "full" and not (uniform or paired):
        recipe.update(turns=len(turns), targets=sum(len(r) for p, r in turns), updates=len(train),
                      router_padding=sum(x.numel() for x, _ in train)
                      - sum(len(p) + len(r) - 1 for p, r in turns))
    max_targets = 24 if args.fit in ("short", "short-kd", "ot-short", "ot-base") else None
    recipe.update(arm=args.fit, max_targets=64 if paired and not window512 else max_targets,
                  router="per-layer-unpadded", trainer=trainer_pin)
    parent = dict(step=args.step, revision=state["revision"], source=state["source_sha256"],
                  engine=ENGINE, tokenizer=PYRA, checkpoint=str(args.checkpoint))
    if args.fanout != 4:
        baseline = json.loads((args.checkpoint.parent.parent / "t1-12288-short-20261229/result.json").read_bytes())
        if baseline["parent"] != parent or baseline["adaptation"] != json.loads(json.dumps(dict(recipe, arm="short"))):
            raise ValueError("Parent or update recipe differs from 1330")
        recipe["fanout"] = args.fanout
        if args.profile:
            reference = args.checkpoint.parent.parent / "t1-12288-short-k3-20261229/result.json"
            fixed = json.loads(reference.read_bytes())
            if fixed["parent"] != parent or fixed["adaptation"] != json.loads(json.dumps(dict(recipe, arm="short"))):
                raise ValueError("The reference must match 1362 before redistributing its experts")
            recipe.update(profile=args.profile, layer_fanout=[l.mlp.gate.top_k for l in model.model.layers])
    print(recipe, flush=True)
    net = ResponseModel(model)
    kd = args.fit in ("short-kd", "uniform-kd")
    if kd:
        baseline_arm = "uniform" if uniform else "short"
        width_label = args.profile or f"k{args.fanout}"
        suffix = "" if args.fanout == 4 else f"-{width_label}"
        control = f"t1-12288-{baseline_arm}{suffix}-20261229"
        baseline_path = (Path(f"/srv/wNVM/t64/{control}/result.json") if args.step == 12288
                         else args.checkpoint.parent.parent / "t1-6144-short-20261228/result.json")
        if args.step != 12288 or not args.preflight or args.fanout != 4:
            baseline = json.loads(baseline_path.read_bytes())
            assert baseline["parent"] == parent and baseline["adaptation"] == dict(recipe, arm=baseline_arm)
        recipe["teacher"] = (dict(TEACHER, control_job=control)
                             if args.step == 12288 else TEACHER)
        start = time.monotonic()
        teacher = online_teacher(device)
        load_seconds = time.monotonic() - start
        measurements = []
    torch.manual_seed(recipe["seed"])
    if kd:
        def update(net, optimizer, x, y, step, count):
            return teacher_step(net, optimizer, x, y, step, count, trainer, teacher, measurements)
        trainer.update = update
    elif args.fit == PROMPT25_ARM:
        def update(net, optimizer, x, y, step, count):
            return prompt25_step(net, optimizer, x, y, step, count, trainer)
        trainer.update = update
    if args.preflight:
        if kd:
            x = torch.tensor([[71, 120, 801, 77, 0], [78, 58, 47, 98, 202]])
            y = torch.tensor([[-100, -100, 77, 1, -100], [-100, 47, 98, 202, 1]])
            target = teacher.get_signal({"input_ids": x}).logits[y != -100].float().softmax(-1)
            test = torch.zeros((*x.shape, 16384), requires_grad=True)
            reply_ce(test, y, target)[0].backward()
            assert not test.grad[y == -100].any() and (test.grad[..., 1][y == 1] < 0).all()
            print("Synthetic teacher targets", len(target), "parent step", args.step, flush=True)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            first = max(train, key=lambda batch: batch[0].shape[1]) if window512 else train[0]
            logits, aux, _ = net(first[0][:1])
            assert logits.shape[-1] == 16384 and torch.isfinite(aux)
        return
    args.output.mkdir(exist_ok=True)
    optimizer, logs = trainer.fit(net, train)
    if args.fit == UL_ARM:
        logs.update(ul.metrics())
        if len(logs["step_reply_ul"]) != recipe["updates"]:
            raise ValueError("Unlikelihood measurements do not cover the fit")
    if kd:
        assert len(measurements) == recipe["updates"]
        assert sum(n for _, _, _, n in measurements) == recipe["targets"]
        logs.update(teacher_load_seconds=load_seconds,
                    teacher_seconds=sum(a.elapsed_time(b) for a, b, _, _ in measurements) / 1000.,
                    step_hard_soft=torch.stack([pair for _, _, pair, _ in measurements]).tolist())
    assert len(logs["step_ce_aux_norm"]) == recipe["updates"]
    report = dict(parent=parent, adaptation=recipe)
    with (args.output / "reply.pt").open("xb") as f:
        torch.save(dict(report, model=model.state_dict(), optimizer=optimizer.state_dict()), f)
    with (args.output / "result.json").open("x") as f:
        json.dump(dict(report, training=logs), f, allow_nan=False)


def reader(native, model, tok, device):

    class Reader(native.NativeLM):
        def _logits(self, inputs):
            ids = torch.zeros((len(inputs), max(map(len, inputs))), dtype=torch.long, device=self.device)
            for i, seq in enumerate(inputs):
                ids[i, :len(seq)] = torch.as_tensor(seq, device=self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.model(ids, use_cache=False).logits

    return Reader(model, tok, context=128, device=device, batch_size=16,
                  vocab=SimpleNamespace(pad=0, eos=1, bos=2, size=16384))


@torch.inference_mode()
def evaluate(args, state, model, tok, native, device):
    if args.step == SPAN_STEP:
        check_span_parent(state, getattr(args, "branch", None))
    if args.child and (args.base is None or args.broad is None):
        raise ValueError("--child requires --base and --broad")
    lm = reader(native, model, tok, device)
    report = dict(step=args.step, checkpoint=str(args.checkpoint), revision=state["revision"],
                  engine=ENGINE, native=NATIVE, tokenizer=PYRA, context=128,
                  precision="BF16 autocast", batch=16)
    if args.everyday:
        if args.adapted:
            load_child(args, state, lm, report, args.adapted)
        everyday(args, lm, report)
        return
    rows = json.loads(checked(args.panel, PANEL))
    if len(rows) != 32 or len({r["id"] for r in rows}) != 32:
        raise ValueError("Unexpected ARC validation subset")
    prompts = ["Question: " + r["question"] + "\nAnswer:" for r in rows]
    ids = [lm.tok_encode(p) for p in prompts]
    if not all(0 < len(seq) < 128 for seq in ids):
        raise ValueError("Invalid prompt length")
    print(args.step, len(prompts), max(map(len, ids)), flush=True)
    report["panel"] = PANEL
    if args.child:
        child_eval(args, state, report, lm, rows, prompts, ids, tok)
        return
    if args.compact:
        compact(args, state, report, lm, rows, prompts, ids, tok)
        return
    if args.support:
        result = support(lm, rows, prompts, ids, args.preflight)
        if not args.preflight:
            write_report(args.output, dict(report, **result))
        return
    if args.preflight:
        return
    write_report(args.output, dict(report, **free(lm, rows, prompts, ids)))


def load_child(args, state, lm, report, path):
    child = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    recipe = child["adaptation"]
    arm = recipe["arm"]
    assert child["parent"] == dict(step=args.step, revision=state["revision"], source=state["source_sha256"],
                                   engine=ENGINE, tokenizer=PYRA, checkpoint=str(args.checkpoint))
    expected_arm = getattr(args, "reply_arm", None)
    if arm in REPLY_PLANS:
        if expected_arm != arm or not paired_endpoint(args.step, arm, args.reply_input_pin):
            raise ValueError("Paired child requires its matching arm and pinned reply input")
        clean_pin = getattr(args, "clean_stream_pin", None)
        quarter_pin = getattr(args, "quarter_stream_pin", None)
        check_reply_input(arm, args.reply_input, args.reply_input_pin, clean_pin,
                          quarter_pin=quarter_pin, scoring=True)
        if arm in WINDOW512_FITS:
            binding = recipe["input_binding"]
            seal = {key: value for key, value in binding.items() if key != "pairing"}
            if binding.get("pairing") != args.reply_input_pin or window512_pair_pin(seal) != args.reply_input_pin:
                raise ValueError("512-token child input differs from the expected pairing")
            expected = window512_identity(arm, binding)
            if arm != UL_ARM and any(key in recipe for key in ("objective_pin", "ul_weight")):
                raise ValueError("Unlikelihood treatment cannot be scored as the ordinary control")
        elif arm in QUARTER_STREAM_ARMS:
            expected = quarter_identity(quarter_pin, args.reply_input_pin, arm)
        elif arm == CLEAN_ARM:
            expected = clean_identity(clean_pin, args.reply_input_pin)
        else:
            expected = chat_identity(arm, args.reply_input_pin)
        if any(recipe.get(key) != value for key, value in expected.items()):
            raise ValueError("Paired child input differs from the pinned reply input")
    else:
        if expected_arm is not None and expected_arm != arm:
            raise ValueError("Unexpected reply arm for this checkpoint")
        assert recipe["trainer"] == (UNIFORM_TRAINER if arm in ("uniform", "uniform-kd") else TRAINER)
        expected_root = f"t1-12288-{arm}-20261229" if args.step == 12288 else f"t1-6144-{arm}-20261228"
        assert path.parent.name == expected_root
    if arm in ("ot-base", "ot-short"):
        assert recipe["stream"] == OPEN_THINK and recipe["source_range"] == [0, 4096]
        assert recipe["turns"] == 4096 and recipe["updates"] == 512
        assert (recipe.get("initial_recipe", {}).get("arm") == "short") == (arm == "ot-short")
    elif arm not in REPLY_PLANS:
        assert recipe["stream"] == QA2
        assert (recipe["turns"], recipe["targets"], recipe["updates"]) == {
            "uniform": (2596, 119714, 325), "uniform-kd": (2596, 119714, 325),
            "short": (2596, 34204, 325), "short-kd": (2596, 34204, 325), "full": (8261, 379141, 1033)}[arm]
        if arm in ("short-kd", "uniform-kd"):
            control_arm = "uniform" if arm == "uniform-kd" else "short"
            assert recipe["teacher"] == (dict(TEACHER, control_job=f"t1-12288-{control_arm}-20261229")
                                         if args.step == 12288 else TEACHER)
        elif "teacher" in recipe:
            raise ValueError("Unexpected teacher in hard-label checkpoint")
    opt = child["optimizer"]["state"]
    assert len(opt) == len(list(lm.model.parameters()))
    assert all(int(v["step"]) == recipe["updates"] for v in opt.values())
    lm.model.load_state_dict(child["model"], strict=True)
    assert lm.model.lm_head.weight is lm.model.model.embed_tokens.weight
    report.update(parent_step=args.step, step=recipe["updates"], adaptation=recipe, child=str(path))
    return recipe


def child_eval(args, state, report, lm, rows, prompts, ids, tok):
    if args.step == SPAN_STEP:
        comparator_pin = SPAN_BROAD.get(args.branch)
        if comparator_pin is None:
            raise ValueError(f"No pinned Broad64 comparator for {args.step} {args.branch}")
    else:
        comparator_pin = CONTROL[args.step]
    base = source(args.base, "broad64", "274a763b650d46c50762f13b03b5cd6421bc716a6d3e3ce47856be0ea493b9d5")
    original = json.loads(checked(args.broad, comparator_pin))
    if args.step in MIX_PARENTS or args.step == SPAN_STEP:
        if any(original["checkpoint"].get(key) != state[key] for key in ("step", "revision", "source_sha256")):
            raise ValueError("Broad64 control and checkpoint differ")
    else:
        assert original["checkpoint"] == base.checkpoint_identity(state)
    recipe = load_child(args, state, lm, report, args.child)
    if args.preflight:
        return

    def predict(batch):
        inputs = torch.tensor(batch, dtype=torch.long, device=lm.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return lm.model(inputs, use_cache=False, logits_to_keep=1).logits[:, -1].argmax(-1).tolist()

    broad = {r["id"]: r["prompt_ids"] for r in original["records"]}
    records = base.generate(tok, broad, predict)
    out = dict(checkpoint=original["checkpoint"], panel_sha256=base.PROMPTS, tokenizer_sha256=PYRA,
               precision="bf16", generated=len(records), context=128, records=records,
               policy=original["policy"], comparator_zhash=comparator_pin, adaptation=recipe)
    args.output.mkdir(exist_ok=True)
    with (args.output / "broad64.json").open("x") as f:
        json.dump(out, f, allow_nan=False)
    result = free(lm, rows, prompts, ids)
    result["counts"]["broad_caps"] = sum(r["end"] == "cap" for r in records)
    result["counts"]["broad_generated"] = sum(len(r["ids"]) for r in records)
    write_report(args.output, dict(report, **result))


def everyday(args, lm, report):
    scorer = source(args.everyday, "lean_arc", ENGLISH)
    rows, requests = scorer.everyday(args.panel, lm)
    prompts = [r["prompt"] for r in rows]
    for r in rows:
        r["tokens"] = [len(lm._encode_pair(r["prompt"], " " + text)[1]) for text in r["choices"]]
    assert max(len(lm.tok_encode(p)) for p in prompts) + 40 <= 128
    if args.preflight:
        print(args.step, len(rows), len(requests), "Everyday prompts and choices including swaps")
        return
    result = scorer.summarize(rows, lm._loglikelihood_tokens(requests), lm.first_line(prompts, cap=40))
    for form in ("plain", "example"):
        subset = [r for r in result["records"] if r["form"] == form]
        result["counts"].update({form + "_" + k: sum(r[k] for r in subset)
                                 for k in subset[0] if type(subset[0][k]) is bool or k == "generated"})
    write_report(args.output, dict(report, **result, split="Everyday", panel=scorer.EVERYDAY,
                                   scorer=ENGLISH, excluded=[273, 274], cap=40,
                                   normalization="tokens", ties="strict"))


def free(lm, rows, prompts, ids):
    answers = lm.first_line(prompts, total=128, skip_blank_lines=True)
    records = []
    for row, prefix, answer in zip(rows, ids, answers, strict=True):
        generated = len(answer["tokens"]) + int(answer["stop"] is not None)
        assert len(prefix) + generated <= 128
        records.append(dict(id=row["id"], prompt_ids=prefix, answer=answer, generated=generated,
                            capped=answer["reason"] == "cap"))
    counts = dict(n=len(records), generated=sum(r["generated"] for r in records),
                  capped=sum(r["capped"] for r in records),
                  blank=sum(not r["answer"]["text"].strip() for r in records))
    return dict(counts=counts, records=records)


def compact(args, state, report, lm, rows, prompts, ids, tok):
    """Score two tied formats from one master and a shared Q4_K body."""
    weights = source(args.codec, "compact_eval", CODEC)
    weights.LIB = WRX_LIB
    codec = weights.ReferenceCodec(args.ggml)
    base = source(args.base, "broad64", weights.EVAL)
    original = json.loads(checked(args.broad, CONTROL[args.step]))
    identity = base.checkpoint_identity(state)
    if identity != original["checkpoint"]:
        raise ValueError("Broad64 control and checkpoint differ")
    broad = {r["id"]: r["prompt_ids"] for r in original["records"]}
    assert list(broad) == [f"b{i:02d}" for i in range(1, 65)]
    _, tied = weights.selected(lm.model)
    if args.preflight:
        for kind in ("q6_k", "q4_k"):
            codec.roundtrip(torch.arange(768, dtype=torch.float32).reshape(1, -1), kind)
        support(lm, rows, prompts, ids, True)
        print("Checked Broad64 control, T1 matrices and both codecs")
        return

    def predict(batch):
        inputs = torch.tensor(batch, dtype=torch.long, device=lm.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = lm.model(inputs, use_cache=False, logits_to_keep=1).logits
        return logits[:, -1].argmax(-1).tolist()

    master = tied.detach().clone()
    arms, counts = {}, {}
    args.output.mkdir(exist_ok=True)
    for index, kind in enumerate(("q6_k", "q4_k")):
        quant = weights.transform(lm.model, codec, kind, body=index == 0, tied_master=master)
        records = base.generate(tok, broad, predict)
        result = dict(checkpoint=identity, panel_sha256=base.PROMPTS, tokenizer_sha256=PYRA,
                      precision="bf16", generated=len(records), context=128, records=records,
                      policy=original["policy"], comparator_zhash=CONTROL[args.step],
                      quantization=quant, compact_tied=kind.replace("_k", "_K"))
        with (args.output / f"{kind}-tied.json").open("x") as f:
            json.dump(result, f, allow_nan=False)
        arm = dict(quantization=quant, free=free(lm, rows, prompts, ids),
                   support=support(lm, rows, prompts, ids, False))
        arms[kind] = arm
        for label in ("free", "support"):
            for key, value in arm[label]["counts"].items():
                counts[f"{kind}_{label}_{key}"] = value
        counts[f"{kind}_broad_caps"] = sum(r["end"] == "cap" for r in records)
    write_report(args.output, dict(report, codec=CODEC, counts=counts, arms=arms))


def write_report(path, report):
    path.mkdir(exist_ok=True)
    with (path / "arc.json").open("x") as f:
        json.dump(report, f, allow_nan=False)
    print(report["counts"])


if __name__ == "__main__":
    main()
