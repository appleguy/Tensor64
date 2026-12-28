"""Run the shared Visitor32 scorer on Flux without staging native exports or data."""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import torch
from tokenizers import Tokenizer

STUDIO = "/Volumes/sNVM/workspaces/Tensor64"
TRAIN = STUDIO + "/repo/trainer_longrun_qk"
PANEL = (STUDIO + "/codesign/l1-20261211/cycle-12b-20261212/specialists/"
         "answers-data-20261225/VISITOR32-FRESH-20261227.tsv")
RUNS = "/srv/wNVM/t64/s1-tokenizer-20261227"
TOKENIZER = Path("/mnt/d/t64/hf/hub/models--MinimaLabs--KLM-1.6/snapshots/"
                 "9290c15c1bcff3f72c23ed63d2d1305b6f1c46a6/tokenizer.json")
TOKENIZER_SHA = "ae751ad0bb6c5ace7056bddc8ed00246cf7477583f0ac6b8217fb5f61deac91a"
PACK = "428319ebc60e09e5fa75f615e3d05682ff0b68916b1a7c91de88ba61bbff9bcf"
REFINEMENTS = {"klm4k": "", "s5-lex32": "s5-lex32", "s6-deep32": "s6-deep32"}


def read(host, filename):
    return subprocess.check_output(["ssh", "-oBatchMode=yes", "-oConnectTimeout=5",
                                    "-n", host, "cat", filename])


def verify(raw, expected):
    if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != expected:
        raise ValueError(f"Unexpected input, expected {expected}")
    return raw


def module(name, filename, sha):
    # Use the same Python sources on both nodes. No repository mirror or export file.
    src = verify(read("studio", TRAIN + "/" + filename), sha)
    obj = ModuleType(name)
    obj.__file__ = filename
    obj.__package__ = name.rpartition(".")[0]
    sys.modules[name] = obj
    exec(compile(src, filename, "exec"), obj.__dict__)
    return obj


def validate(arm, step, expected, receipt, state):
    if (receipt["step"] != step or state["progress"][1] != step
            or receipt["export_sha256"] != expected
            or any(receipt[k] != state[k] for k in ("run_id", "binding_sha", "graph_sha", "data_sha"))
            or state["data_sha"] != PACK or state["env"].get("T64_DENSE_ARCH") != "s1"
            or state["env"].get("T64_S1_REFINEMENT", "") != REFINEMENTS[arm]):
        raise ValueError("Wrong matched checkpoint, step, architecture or data")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=REFINEMENTS)
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--export-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-cpu", action="store_true")
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()
    stage = f"{RUNS}/{args.arm}/run/train{args.step}"
    receipt = json.loads(read("wrx80", stage + "/receipt.json"))
    raw = verify(read("wrx80", stage + "/export/model.pt"), args.export_sha256)
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    del raw
    validate(args.arm, args.step, args.export_sha256, receipt, state)
    for key in tuple(os.environ):
        if key.startswith("T64_"):
            del os.environ[key]
    os.environ.update({k: v for k, v in state["env"].items() if k.startswith("T64_")})
    for flag in ("FLEX_ATTN", "COMPILE_ATTN", "COMPILE_ROUTE", "COMPILE_TAIL", "COMPILE_VISIT", "ROUTE_ALL"):
        os.environ["T64_" + flag] = "0"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    l1 = sys.modules["l1"] = ModuleType("l1")
    l1.__path__ = []
    l1.recipe_flags = module("l1.recipe_flags", "work/trainer_core/l1/recipe_flags.py",
                             "bb400d50fbc262e68fe7a11125490a064c35dbad8b26235f885ab4886ebc545d")
    model = module("l1.model", "work/trainer_core/l1/model.py",
                   "76438b632275593b953c4cb9094d80cbc58cc99069615153257affd1525ad6ab")
    native = module("native_lm_eval", "pkg-launch/experiments/native_lm_eval.py",
                    "bf69d27d30de3dcae733a57fd1fb8a5b16c361efae6838aad576d361faaf8037")
    scorer = module("evidence_practice", "pkg-launch/experiments/evidence_practice.py",
                    "fab00e1e3c5f6119e17b54413d49bf5135c7812f41adebd77066791090556b4d")
    tok = Tokenizer.from_str(verify(TOKENIZER.read_bytes(), TOKENIZER_SHA).decode())
    vocab = SimpleNamespace(size=4100, pad=0, bos=1, eos=2, lf=201)
    if (model.CONTEXT != 512 or model.VOCAB != vocab.size or tok.get_vocab_size() != vocab.size
            or tok.decode([vocab.lf], skip_special_tokens=False) != "\n"):
        raise ValueError("Expected matched KLM map")
    device = "cpu" if args.check_cpu else "cuda"
    net = model.R1(gqa=True, grouped=device == "cuda", backend="torch")
    net.load_state_dict(state.pop("model"), strict=True)
    lm = native.NativeLM(net.to(device), tok, context=model.CONTEXT, device=device,
                         batch_size=16, vocab=vocab, tokenizer_id="tensor64-" + TOKENIZER_SHA)
    panel = verify(read("studio", PANEL), scorer.VISITOR32)
    if args.check_cpu:
        prompts = [lm.tok_encode(r["prompt"]) for r in scorer.visitor_prompts(panel)]
        with torch.inference_mode():
            out = lm._logits([prompts[0]])
        # Native logits retain the aligned table width. Only IDs 2..4099 are assignable.
        usable = out[..., 2:vocab.size]
        choices = out.argmax(-1)
        if (out.shape[-1] != net.embedding.num_embeddings or not torch.isfinite(usable).all()
                or not ((choices >= 2) & (choices < vocab.size)).all()
                or max(map(len, prompts)) + 40 > 128):
            raise ValueError("Invalid logits or prompt length")
        print(args.arm, state["progress"], out.shape, len(prompts), max(map(len, prompts)))
        return
    result = scorer.transfer_answers(lm, panel, scorer.VISITOR32)
    result.update(run_id=state["run_id"], step=args.step, export_sha256=args.export_sha256,
                  tokenizer_sha256=TOKENIZER_SHA, manifest_sha256=PACK, precision="bf16")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "transfer.json").open("x") as output:
        json.dump(result, output, allow_nan=False, sort_keys=True)
        output.write("\n")


if __name__ == "__main__":
    main()
