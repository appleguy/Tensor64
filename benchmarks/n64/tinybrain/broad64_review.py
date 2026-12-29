"""Blind Broad64 generation traces and account for all 128 positions.

Each --round LAST_ARM=prefix names a completed round in the frozen --arm order.
The same stopped reply on the same item carries its earlier grade forward.
"""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import random
import subprocess

from visitor_review import affine
from weight_review import final

PANEL = "feae57b39377328591fba1be622feb326451a7bceca81fc51fb6e8da3105c99c"
RUBRICS = "5f3b77ce2d666b447743d5bba6dde015e8c3b24064283e082610e476477edb05"
TOKENIZER = "ae751ad0bb6c5ace7056bddc8ed00246cf7477583f0ac6b8217fb5f61deac91a"
PYRA = "1a76cdfdfd51f95b8e70a60d9e7df3074a92b0f654d0cd4b6c40d28c77edf711"
PYRA_BREAKS = (206, 682, 3511, 4834, 6899, 10426, 14142, 16142)
T1_COMPACT = {"q6_K": "q4k-q6k", "q4_K": "q4k-q4k"}
T1_MIX = {
    "t1-steady-10240": ("layer", "compass", 10240, "t1.compass.steady"),
    "t1-control-12288": ("layer", "compass", 12288, "t1.mix.control"),
    "t1-wiki8-12288": ("layer", "wiki8", 12288, "t1.mix.wiki8"),
    "t1-span2048-12800": ("layer", "compass", 12800, "t1.mix.span2048"),
    "t1-span2048-13312": ("layer", "compass", 13312, "t1.mix.span2048"),
    "t1-span2048-13824": ("layer", "compass", 13824, "t1.mix.span2048"),
    "t1-span2048-14336": ("layer", "compass", 14336, "t1.mix.span2048"),
    "t1-span2048-14848": ("layer", "compass", 14848, "t1.mix.span2048"),
    "t1-taper2048-13824": ("layer", "compass", 13824, "t1.mix.taper2048"),
    "t1-span128-12800": ("layer", "compass", 12800, "t1.mix.span128"),
    "t1-dose8-12800": ("layer", "wiki8", 12800, "t1.mix.dose8"),
    "t1-dose16-12800": ("layer", "wiki8+8", 12800, "t1.mix.dose16"),
}
HAIDASS_PAIR = {"haidass-16384-off": "off", "haidass-16384-on": "on"}
HAIDASS_COOL = {f"haidass-32768-cool-{arm}": arm for arm in ("off", "on")}
HAIDASS_EARLY = "haidass-32768-cool-early"
HAIDASS_COOL[HAIDASS_EARLY] = "off"
HAIDASS_QUARTER = "haidass-32768-cool-three-quarter"
HAIDASS_COOL[HAIDASS_QUARTER] = "off"
ON_24576 = "f0832f902220eb21433d7c384e6a80009b24709f5e22bc74eb9f1ea758c6414b"
MEMORY_CONTROLS = {f"haidass-32768-cool-{k}": k for k in ("bypass", "permuted")}
HAIDASS_COOL.update({k: "on" for k in MEMORY_CONTROLS})
HAIDASS_PAIR.update(HAIDASS_COOL)
HAIDASS_STEADY = {"haidass-32768-steady-off": "off", "haidass-32768-steady-bypass": "on"}
HAIDASS_PAIR.update(HAIDASS_STEADY)
MEMORY_CONTROLS["haidass-32768-steady-bypass"] = "bypass"
MEMORY_CONTROLS["haidass-16384-bypass"] = "bypass"
HAIDASS_PAIR["haidass-16384-bypass"] = "on"
REPLICAS = {f"haidass-32768-{schedule}-{arm}-replica": f"haidass-32768-{schedule}-{arm}"
            for schedule in ("cool", "steady") for arm in ("off", "bypass")}
LEAN_LAYOUTS = {"haidass": ("haidass", 8, 8), "v6": ("plain", 12, 4),
                "h12kv4": ("haidass", 12, 4), "h8kv4": ("haidass", 8, 4)}
LEAN_ARMS = {f"lean-{host}-{layout}": (host, layout)
             for host in ("flux", "wrx80") for layout in LEAN_LAYOUTS}
LEAN_LONG = {f"lean-{host}-{layout}-16384": (host, layout)
             for host in ("flux", "wrx80") for layout in ("haidass", "h12kv4")}
LEAN_LATE = {f"lean-{host}-{layout}-32768": (host, layout)
             for host, layout in LEAN_LONG.values() if (host, layout) != ("flux", "haidass")}
LEAN_ARMS.update(LEAN_LONG)
LEAN_ARMS.update(LEAN_LATE)
LEAN_COOL = "lean-flux-h12kv4-32768-cool"
LEAN_ARMS[LEAN_COOL] = ("flux", "h12kv4")
LEAN_REPLY = {name+"-qa2": name for name in LEAN_LONG}
LEAN_REPLY["lean-flux-h12kv4-32768-qa2"] = "lean-flux-h12kv4-32768"
LEAN_REPLY["lean-flux-h12kv4-32768-short"] = "lean-flux-h12kv4-32768"
LEAN_REPLY.update({name+"-short": name for name in LEAN_LONG if name.startswith("lean-flux-")})
LEAN_REPLY.update({name+"-uniform": name for name in ("lean-flux-h12kv4-16384", "lean-flux-h12kv4-32768")})
LEAN_REPLY.update({LEAN_COOL+"-"+kind: LEAN_COOL for kind in ("short", "uniform")})
LEAN_ARMS.update({name: LEAN_ARMS[base] for name, base in LEAN_REPLY.items()})
QA2 = "daed17fa507f2d51a5e22896d3a863991f2f6a45fecf63504115f0aa7c5bf4c4"
LEAN_COMPACT = {f"{name}-{suffix}": (name, kind)
                for name in (*LEAN_LONG, *LEAN_LATE) if name in LEAN_LATE or name.startswith("lean-flux-")
                for kind, suffix in T1_COMPACT.items()}
LEAN_COMPACT.update({f"{name}-{suffix}": (name, kind)
                     for name, parent in LEAN_REPLY.items()
                     if parent in LEAN_LONG and parent.startswith("lean-flux-") and not name.endswith("-uniform")
                     for kind, suffix in T1_COMPACT.items()})
LEAN_ARMS.update({name: LEAN_ARMS[base] for name, (base, _) in LEAN_COMPACT.items()})
HOST_REFERENCE = {"v6-native": "v6", "v6-packet": "v6-native",
                  "v8-q4-both-decode-3": "v8-q4-both",
                  "v6-body": "v6-packet", "v6-value": "v6-body", "v6-a12": "v6-body",
                  "v8-decode-3": "v6-native", "v8-decode-2": "v6-native",
                  "v8-q4-tied": "v6-native", "v8-q4-both": "v6-native", "v8-tbat": "v6-native",
                  "v8-tied-tbat": "v6-native"}
COMPASS_TOKENIZER = "7f2324a941e383dbc766e852b9be4a3c178a5e1184935401d55bac2b916672f9"
MEMORY = {"pkm-507": 229376, "pkm-507-mid": 245760, "pkm-507-next": 262144,
          "pkm-507-264192": 264192, "pkm-507-266240": 266240,
          "pkm-507-values-264192": 264192, "pkm-507-values-266240": 266240,
          "pkm-507-294912": 294912, "pkm-p1c": 32768}
MEMORY_EXPORT = {
    "pkm-507": "18bfbd0d967d42dbaa334736308b38749466caef0d6c1de9c0be13b6c97fd2ce",
    "pkm-p1c": "7cf3ea9967cb7aa1700cac422d0afde064ab3cf284470beff1a4f27d3505135e",
}
COMPASS = {"compass-parent": 32768, "compass-a": 34816, "compass-education": 34816, **MEMORY}
NATIVE_STEPS = {**COMPASS, "s5-short128": 16, "s1-12288": 12288}
S1_CONTINUATION = "703bf03b1109ece1492b72fb0a031a592be9ffa95b1ab5c958e3454cb9938c45"
S5_EXPORT = "c38beac2bca27ed08b3925b757b793e404afa353f282a90e049b9376dd843569"
SHORT_TURNS = "3f47fdc53c4a1f4c8c0901446d276734e08655e37e00bde62cb4dec40b02aeae"
CATEGORIES = ("practical", "knowledge", "explain", "commonsense", "instructions", "messages", "creative", "text")
HAIDASS_QA = ("haidass-base-qa", "haidass-instruct-qa")
PUBLIC = {"base": {2: "<eos>"}, "smol": {2: "<|im_end|>"},
          **{name: {0: "<|endoftext|>", 36801: "<|im_end|>"} for name in ("haidass", *HAIDASS_QA)}}


def read_panel(prompts, rubrics):
    def sheet(path, pin):
        raw = path.read_bytes()
        if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != pin:
            raise ValueError("Changed Broad64 sheet")
        return [s.split("\t") for s in raw.decode().splitlines()]
    rows = {}
    for i, ((k, prompt), (label, category, full, partial)) in enumerate(zip(
            sheet(prompts, PANEL), sheet(rubrics, RUBRICS), strict=True), 1):
        if k != label or k != f"b{i:02d}":
            raise ValueError("Prompt and rubric differ")
        rows[k] = dict(prompt=prompt, category=category, full=full, partial=partial)
    if Counter(r["category"] for r in rows.values()) != Counter({k: 8 for k in CATEGORIES}):
        raise ValueError("Expected eight requests per category")
    return rows


def check_count(r):
    p, n = r["prompt"], r["generated"]
    if (min(p, n) < 1 or p+n > 128 or (r["reason"] == "cap" and p+n != 128)
            or r["reasoning"] + r["header"] + (r["reason"] != "cap") > n):
        raise ValueError("Invalid generated or context count")
    return r


def decode(name, row):
    """Normalize terminal metadata. The cap is separate from the visible answer."""
    ids, prefix, text = row["ids"], row["prompt_ids"], row["text"]
    # Only the V6 reader has the byte boundaries to count tagged reasoning.
    if "<think>" in text or "</think>" in text:
        raise ValueError("Tagged reasoning needs a token-aware reader before blinding")
    base = name not in ("haidass", "smol")
    public = name in PUBLIC
    compass = name in COMPASS
    pyra = name.startswith("t1-") or name in HAIDASS_PAIR or name in LEAN_ARMS
    endings = PUBLIC[name] if public else {1 if pyra else 0 if compass else 2: "<eos>"}
    if not ids or any(t in endings for t in ids[:-1]):
        raise ValueError("Empty trajectory or early EOS")
    lo, hi = (0, 36864) if name in HAIDASS_QA else (0, 2048) if compass else (2, 4100)
    if pyra:
        lo, hi = 0, 16384
    if base and any(t < lo or t >= hi for t in ids):
        raise ValueError("Unassigned completion ID")
    reason = {"eos_or_eot": "eos", "context": "cap", "lf_after_content": "lf"}.get(row["end"], row["end"])
    if (reason not in ("eos", "lf", "cap") or (reason == "eos") != (ids[-1] in endings)
            or row["terminal_id"] != (None if reason == "cap" else ids[-1])):
        raise ValueError("Wrong terminal ID")
    if public and reason == "eos":
        end = endings[ids[-1]]
        if not text.endswith(end):
            raise ValueError("Missing decoded EOS")
        text = text.removesuffix(end)
    first_lf = None
    if name in HAIDASS_QA:
        # A Haidass token may end with one, two, or three LFs. Charge it once.
        first_lf = row.get("first_lf")
        if (first_lf is not None and not 1 <= first_lf <= len(ids)
                or "first_lf" in row and ("\n" in text) != (first_lf is not None)):
            raise ValueError("Wrong Haidass first LF")
        if reason == "lf":
            if not text.endswith("\n") or not text.strip():
                raise ValueError("Expected an LF after answer content")
            text = text.rstrip("\n")
        if "\n" in text.lstrip():
            raise ValueError("Generation continued beyond first substantive line")
    elif base:
        breaks = (199, 649, 1319, 1936, 1990) if compass else (201, 917)
        if pyra:
            breaks = PYRA_BREAKS
        first_lf = next((i for i, t in enumerate(ids, 1) if t in breaks), None)
        if row.get("first_lf", first_lf) != first_lf:
            raise ValueError("First LF index differs")
        if reason == "lf":
            if ids[-1] not in breaks or not text.strip():
                raise ValueError("Blank line credited as stop")
            if public:
                if not text.endswith("\n"):
                    raise ValueError("Expected terminal newline")
                text = text[:-1]
        if "\n" in text.lstrip():
            raise ValueError("Generation continued beyond first substantive line")
    elif reason == "lf":
        raise ValueError("Chat stops require the native turn end")
    header = 0
    if name in ("haidass", *HAIDASS_QA) and ids[:3] == [27179, 1938, 26]:
        if not text.startswith("Final answer:"):
            raise ValueError("Wrong Haidass header")
        text, header = text.removeprefix("Final answer:"), 3
    return check_count(dict(prompt=len(prefix), generated=len(ids), text=text.strip(), header=header,
                            reasoning=0, reason=reason, first_lf=first_lf,
                            terminal_id=row["terminal_id"]))


def check_lean(name, data, inputs):
    host, layout = LEAN_ARMS[name]
    state = data["checkpoint"]
    cfg = state["config"]
    variant, kind = LEAN_COMPACT.get(name, (name, None))
    base = LEAN_REPLY.get(variant, variant)
    if base == LEAN_COOL:
        if state.get("cooldown") != dict(start=16384, stop=32768, peak=.0008, end=0., shape="linear"):
            raise ValueError("Expected the grouped cooldown")
    elif "cooldown" in state:
        raise ValueError("Unexpected cooldown in steady arm")
    if variant in LEAN_REPLY:
        recipe = data.get("adaptation", {})
        short = variant.endswith("-short")
        group = "short" if short else "qa2"
        turns, targets, updates = (2596, 34204, 325) if short else (8261, 379141, 1033)
        if variant.endswith("-uniform"):
            group = "uniform"
            turns, targets, updates = 2596, 119714, 325
            if (recipe.get("selection") != "uniform-without-replacement" or recipe.get("population") != 8261
                    or recipe.get("short_overlap") != 815 or recipe.get("seed") != 181218
                    or recipe.get("indices_sha256") != "13d963cc4e38d7406c0c1224e13d571676d81854ea36946cd7fb93df4e076d31"):
                raise ValueError("Expected the fixed 325-update uniform sample")
        elif "selection" in recipe:
            raise ValueError("Unexpected sampled recipe")
        if (recipe.get("stream") != QA2 or recipe.get("targets") != targets
                or recipe.get("turns") != turns or recipe.get("updates") != updates
                or recipe.get("max_reply_including_eos") != (24 if short else None)
                or recipe.get("labels") != "answer-and-eos" or recipe.get("passes") != 1
                or state.get("reply_updates") != updates or not state.get("parent_result")
                or inputs.get(("parent", base), state["parent_result"]) != state["parent_result"]
                or inputs.get(("lean", group), recipe) != recipe):
            raise ValueError("Expected the matched answer-only pass")
    elif "adaptation" in data or "reply_updates" in state:
        raise ValueError("An adapted checkpoint cannot be a native control")
    step = 32768 if base in LEAN_LATE or base == LEAN_COOL else 16384 if base in LEAN_LONG else 4096
    arm = "off" if (step, host, layout) == (16384, "flux", "haidass") else layout
    # The compact QA2 writer labels the 1135 off child by layout.
    if variant in LEAN_REPLY and base == "lean-flux-haidass-16384" and kind is not None:
        arm = "haidass"
    if kind is not None:
        if (data.get("compact_body") != "q4_K" or data.get("compact_tied") != kind
                or data["body_compact_bytes"] != 33619968
                or data["tied_compact_bytes"] != {"q6_K": 6881280, "q4_K": 4718592}[kind]):
            raise ValueError("Wrong compact lean format")
    elif "compact_body" in data or "compact_tied" in data:
        raise ValueError("Expected native lean weights")
    common = {k: state[k] for k in ("train", "held", "cursor_after_4096", "optimizer",
                                    "model_sha", "pilot_sha", "stream_revision", "precision",
                                    "steps_per_batch", "train_length", "rows", "micro", "balance")}
    common["body"] = {k: v for k, v in cfg.items() if k not in ("attention", "q_heads", "kv_heads")}
    for boundary in (16384, 32768):
        if step < boundary:
            break
        key = f"cursor_after_{boundary}"
        common[key] = state.get(key)
        if not common[key]:
            raise ValueError("Missing lean continuation cursor")
    # The original 1131 and 1135 off checkpoints predate the host field.
    if (state["step"] != step or state["arm"] != arm or state.get("host", "flux") != host
            or state["seed"] != {"flux": 181218, "wrx80": 181219}[host]
            or state["pkm"] is not False or state["phrases"] is not False
            or (cfg["attention"], cfg["q_heads"], cfg["kv_heads"]) != LEAN_LAYOUTS[layout]
            or len(state["train"]) != step // 128 or len(set(state["train"])) != step // 128
            or data["panel_sha256"] != PANEL or data["tokenizer_sha256"] != PYRA
            or data["context"] != 128 or data["precision"] != "bf16"
            or data["generated"] != 64 or data["policy"] != "greedy-eos-or-lf-after-content"
            or inputs.setdefault(("lean", step), common) != common):
        raise ValueError("Mismatched lean attention comparison")
    if variant in LEAN_REPLY:
        inputs[("parent", base)] = state["parent_result"]
        inputs[("lean", group)] = recipe


def read_arm(name, source, rows, inputs):
    if name == "haidass-float":
        name = "haidass"
    bare = name.endswith("-bare")
    if bare:
        name = name.removesuffix("-bare")
        if name not in ("base", "s5"):
            raise ValueError("Expected the S5 or KLM Base framing comparison")
    if name == "v6" or name in HOST_REFERENCE:
        items = affine(source)
        for key, item in items.items():
            if inputs.setdefault(("v6", False, key), item["input_ids"]) != item["input_ids"]:
                raise ValueError("Mismatched V6 reader input IDs")
        output = {k: check_count(dict(prompt=r["prompt"], generated=r["generated"], text=final(r),
                                      reasoning=r["reasoning"], header=0,
                                      reason="eos" if r["stop"] else "cap", first_lf=None))
                  for k, r in items.items()}
    else:
        data = json.loads(source.read_bytes())
        if name in LEAN_ARMS:
            check_lean(name, data, inputs)
            data = data["records"]
        elif name in HAIDASS_PAIR or name in REPLICAS:
            replica = name in REPLICAS
            name = REPLICAS.get(name, name)
            state = data["checkpoint"]
            arm = HAIDASS_PAIR[name]
            control = MEMORY_CONTROLS.get(name)
            permutation = dict(seed=181218, rows=262144, fixed_points=0) if control == "permuted" else None
            if data.get("memory_control") != control or data.get("permutation") != permutation:
                raise ValueError("Wrong Haidass memory control")
            step = 32768 if name in HAIDASS_COOL or name in HAIDASS_STEADY else 16384
            common = {k: v for k, v in state.items() if k not in ("arm", "path", "pkm")}
            if replica:
                reference = inputs.get(("haidass-32768", "common"), {})
                if common.get("seed") != 181220 or reference.get("seed") != 181218:
                    raise ValueError("Expected independent initialization and original reference")
                # The remaining fields must agree with the original 256-batch run.
                common["seed"] = reference["seed"]
            elif common.get("seed") == 181220:
                raise ValueError("Replica cannot serve as original")
            if name == HAIDASS_QUARTER:
                if common.pop("pkm_until", None) != 24576 or common.pop("pkm_parent_zhash", None) != ON_24576:
                    raise ValueError("Wrong memory cutoff or 1277 midpoint")
            elif name == HAIDASS_EARLY:
                if common.pop("pkm_until", None) != 16384:
                    raise ValueError("Missing early memory cutoff")
            elif "pkm_until" in common:
                raise ValueError("Unexpected early memory cutoff")
            if step == 32768 and not state.get("cursor_after_32768"):
                raise ValueError("Missing Haidass endpoint cursor")
            if name in HAIDASS_COOL:
                # Compare the stream across schedules only after validating the declared schedule.
                if common.pop("cooldown", None) != dict(start=16384, stop=32768, peak=.0008, end=0., shape="linear"):
                    raise ValueError("Missing Haidass cooldown")
            elif "cooldown" in common:
                raise ValueError("Unexpected Haidass cooldown")
            if (state["step"] != step or state["arm"] != arm or state["pkm"] is not (arm == "on")
                    or state["config"]["attention"] != "haidass" or state["phrases"] is not False
                    or len(state["train"]) != step // 128 or len(set(state["train"])) != step // 128
                    or data["panel_sha256"] != PANEL or data["tokenizer_sha256"] != PYRA
                    or data["context"] != 128 or data["precision"] != "bf16"
                    or data["generated"] != 64 or data["policy"] != "greedy-eos-or-lf-after-content"
                    or inputs.setdefault((f"haidass-{step}", "common"), common) != common):
                raise ValueError("Mismatched Haidass memory comparison")
            data = data["records"]
        elif name.startswith("t1-"):
            checkpoint = data["checkpoint"]
            router, mix, step = (checkpoint[k] for k in ("router", "source_mix", "step"))
            expected = f"t1-{router}-{mix}-{step}"
            if "guidance" in data or data.get("diagnostic") == "t1.question.guidance":
                from broad64_t1_guidance import BLANK, CONTROL, EVALUATOR, SCALE
                if (expected not in ("t1-layer-compass-6144", "t1-layer-compass-8192")
                        or data.get("diagnostic") != "t1.question.guidance"
                        or data.get("scale") != SCALE or data.get("blank") != BLANK
                        or data.get("control_sha256") != CONTROL[step]
                        or data.get("evaluator_sha256") != EVALUATOR or "guidance" not in data):
                    raise ValueError("Wrong T1 question guidance comparison")
                expected += "-guided"
            if "compact_tied" in data:
                if (expected not in ("t1-layer-compass-4096", "t1-layer-compass-6144", "t1-layer-compass-8192")
                        or data["compact_tied"] not in T1_COMPACT):
                    raise ValueError("Wrong T1 compact weight comparison")
                expected += "-" + T1_COMPACT[data["compact_tied"]]
            if name in T1_MIX:
                valid = ((router, mix, step, checkpoint["study"]) == T1_MIX[name]
                         and "adaptation" not in data)
            else:
                valid = (router in ("pooled", "layer") and mix in ("compass", "wiki16")
                         and name == expected and checkpoint["study"] == f"t1.pretraining.{mix}")
            if (not valid
                    or data["panel_sha256"] != PANEL or data["tokenizer_sha256"] != PYRA
                    or data["context"] != 128 or data["generated"] != 64 or data["precision"] != "bf16"
                    or data["policy"] != "greedy-eos-or-lf-after-content"):
                raise ValueError("Wrong T1 checkpoint, panel or stop policy")
            data = data["records"]
        elif name not in PUBLIC:
            if (data.get("interface") == "base_request_lf") != bare:
                raise ValueError("Native request framing differs from the requested comparison")
            tokenizer = COMPASS_TOKENIZER if name in COMPASS else TOKENIZER
            if name in MEMORY or "memory_arm" in data:
                if (name not in MEMORY or data.get("memory_arm") != name
                        or data.get("memory_reads") != (2 if name == "pkm-p1c" else 3)
                        or name in MEMORY_EXPORT and data["export_sha256"] != MEMORY_EXPORT[name]):
                    raise ValueError("Wrong product-key memory checkpoint")
                if name == "pkm-507-mid" and ("export_sha256" in data
                                              or len(data.get("recovery_sha256", "")) != 64):
                    raise ValueError("Missing 507 midpoint checkpoint digest")
                if name != "pkm-507-mid" and ("recovery_sha256" in data
                                              or len(data.get("export_sha256", "")) != 64):
                    raise ValueError("Expected a completed memory export")
            short = name == "s5-short128"
            if short and (data.get("mode") != "treatment" or data.get("study") != "s5.english.short128"
                          or data.get("parent_export_sha256") != S5_EXPORT or data.get("parent_step") != 8192
                          or data.get("manifest_sha256") != SHORT_TURNS):
                raise ValueError("Expected answer training from the selected S5 parent and short turns")
            if not short and data.get("study") == "s5.english.short128":
                raise ValueError("Keep answer training separate from the original checkpoints")
            if name == "s1-12288" and data.get("export_sha256") != S1_CONTINUATION:
                raise ValueError("Expected the S1 KLM continuation export")
            if (data["panel_sha256"] != PANEL or data["tokenizer_sha256"] != tokenizer
                    or data["context"] != 128 or data["generated"] != 64
                    or data["step"] != NATIVE_STEPS.get(name, 8192) or data["precision"] != "bf16"
                    or data["policy"] != "greedy-eos-or-lf-after-content"):
                raise ValueError("Wrong native panel or stop policy")
            data = data["records"]
        output = {}
        for item in data:
            k = item["id"]
            if k in output or k not in rows:
                raise ValueError("Duplicate or unexpected ID")
            if name in PUBLIC:
                digest = subprocess.check_output(["zhash", "-"], input=rows[k]["prompt"].encode())
                if item["prompt_hash"] != digest.decode().split()[0]:
                    raise ValueError("Public model received a different request")
            prefix = item["prompt_ids"]
            if bare and prefix[-1] not in (201, 917):
                raise ValueError("The bare request must end with LF")
            if name.startswith("t1-") or name in HAIDASS_PAIR or name in LEAN_ARMS:
                interface = "pyra"
            elif name in HAIDASS_QA:
                interface = "haidass-qa"
            else:
                interface = name if name in ("haidass", "smol") else ("compass" if name in COMPASS else "klm")
            if inputs.setdefault((interface, bare, k), prefix) != prefix:
                raise ValueError("Mismatched input IDs within one interface and tokenizer")
            output[k] = decode(name, item)
    if output.keys() != rows.keys():
        raise ValueError("Incomplete Broad64 arm")
    return output


def alternatives(rows, arms, known):
    rng = random.Random(38023 + len(arms))
    for key in rows:
        unique = {}
        for arm, records in arms.items():
            item = records[key]
            signature = (key, item["reason"] == "cap", item["text"])
            if item["text"] and signature not in known:
                unique.setdefault(signature, []).append(arm)
        group = list(unique)
        rng.shuffle(group)
        if group:
            yield key, group


def apply_round(rows, arms, decisions, grades):
    batches = dict(alternatives(rows, arms, decisions))
    if grades.keys() != batches.keys():
        raise ValueError("Grade IDs do not match the shown alternatives")
    for key, group in batches.items():
        for signature, grade in zip(group, grades[key], strict=True):
            if grade not in "FPUE" or (grade == "F" and signature[1]):
                raise ValueError("Only stopped replies can earn full credit: " + key)
            decisions[signature] = grade


def sheet(rows, groups):
    output = io.StringIO()
    for key, group in groups:
        q = rows[key]
        print(key, q["category"], q["prompt"], q["full"], q["partial"], sep="\t", file=output)
        for i, (_, capped, text) in enumerate(group):
            print(chr(65+i), "cap" if capped else "stop", json.dumps(text, ensure_ascii=False),
                  sep="\t", file=output)
    return output.getvalue()


def verify_sheet(rows, arms, known, original):
    if sheet(rows, alternatives(rows, arms, known)).encode() != original:
        raise ValueError("Arm order or answers differ from the reviewed sheet")


def grade(key, item, decisions):
    return decisions[key, item["reason"] == "cap", item["text"]] if item["text"] else "E"


REVIEWERS = ("data", "engram")


def tally(cases, reviewer, keys):
    counts = Counter(cases[k]["grades"][reviewer] for k in keys)
    return dict(n=len(keys), complete=counts["F"], partial=counts["P"], unsupported=counts["U"],
                other=counts["E"], capped=sum(cases[k]["reason"] == "cap" for k in keys),
                empty=sum(not cases[k]["text"] for k in keys))


def report(rows, arms, decisions, control):
    """One vote per prompt, including misses. Counts for caps cut across grade codes."""
    if control not in arms or not rows:
        raise ValueError("Missing comparison arm or requests")
    results = {}
    for name, records in arms.items():
        reference = name.removesuffix("-bare") if name.endswith("-bare") else control
        if name == "s5-short128":
            reference = "s5"
        if name == "s1-12288":
            reference = "s1"
        if name == "haidass-float":
            reference = "haidass"
        if name in HAIDASS_QA:
            reference = "haidass-base-qa"
        if name == "compass-a":
            reference = "compass-parent"
        if name == "compass-education":
            reference = "compass-a"
        if name in MEMORY and name != "pkm-507":
            reference = "pkm-507"
        if name in HOST_REFERENCE:
            reference = HOST_REFERENCE[name]
        if name in LEAN_REPLY:
            reference = LEAN_REPLY[name]
        if name in LEAN_COMPACT and LEAN_COMPACT[name][0] in LEAN_REPLY:
            reference = LEAN_COMPACT[name][0]
        if reference not in arms:
            raise ValueError("Missing matched control " + reference)
        cases = {}
        for key in rows:
            grades = {w: grade(key, records[key], decisions[w]) for w in REVIEWERS}
            cases[key] = dict(records[key], grades=grades)
        counts = {k: sum(item[k] for item in cases.values())
                  for k in ("prompt", "generated", "reasoning", "header")}
        counts["positions"] = counts["prompt"] + counts["generated"]
        counts["endings"] = dict(Counter(item["reason"] for item in cases.values()))
        counts["leading_lf"] = sum(item["first_lf"] == 1 for item in cases.values())
        reviewers = {}
        for w in REVIEWERS:
            total = tally(cases, w, list(rows))
            categories = {c: tally(cases, w, [k for k, q in rows.items() if q["category"] == c])
                          for c in CATEGORIES}
            floor = min(part["complete"] for part in categories.values())
            gains, losses = [], []
            for k in rows:
                ref = grade(k, arms[reference][k], decisions[w]) == "F"
                current = cases[k]["grades"][w] == "F"
                if ref != current:
                    (gains if current else losses).append(k)
            reviewers[w] = dict(total, by_category=categories, gains=gains, losses=losses,
                                floor=floor, floor_categories=[c for c, part in categories.items()
                                                               if part["complete"] == floor],
                                equal_mean=total["complete"]/len(rows),
                                positions_per_complete=(counts["positions"]/total["complete"]
                                                        if total["complete"] else None))
        disagreements = [k for k, item in cases.items() if len(set(item["grades"].values())) > 1]
        results[name] = dict(reviewers=reviewers, counts=counts, cases=cases,
                             disagreements=disagreements, reference=reference)
    return dict(panel=PANEL, rubrics=RUBRICS, context=128, control=control, requests=rows, models=results)


def pairs(values):
    out = {}
    for arg in values:
        name, path = arg.split("=", 1)
        if not name or name in out:
            raise ValueError("Duplicate or missing arm")
        out[name] = Path(path)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prompts", type=Path)
    ap.add_argument("rubrics", type=Path)
    ap.add_argument("--arm", action="append", required=True, help="NAME=raw result in frozen order")
    ap.add_argument("--round", action="append", default=[], help="LAST_ARM=prefix for -data.json and -engram.json")
    ap.add_argument("--control", default="s5")
    ap.add_argument("--blind", action="store_true", help="Show ungraded replies only")
    args = ap.parse_args()
    rows = read_panel(args.prompts, args.rubrics)
    sources, rounds = pairs(args.arm), pairs(args.round)
    if not rounds.keys() <= sources.keys():
        ap.error("A review round references a missing arm")
    inputs, arms = {}, {}
    decisions = {w: {} for w in REVIEWERS}
    for name, source in sources.items():
        arms[name] = read_arm(name, source, rows, inputs)
        if name in rounds:
            verify_sheet(rows, arms, decisions["data"], Path(f"{rounds[name]}.tsv").read_bytes())
            for w in REVIEWERS:
                path = Path(f"{rounds[name]}-{w}.json")
                apply_round(rows, arms, decisions[w], json.loads(path.read_text()))
    unseen = dict(alternatives(rows, arms, decisions["data"]))
    if args.blind:
        print(sheet(rows, unseen.items()), end="")
    elif unseen:
        ap.error(f"{len(unseen)} requests have ungraded replies")
    else:
        print(json.dumps(report(rows, arms, decisions, args.control), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
