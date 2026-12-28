"""S5 short-answer study on GPU0. All training rows and the fitted weights stay in RAM."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from types import ModuleType

import numpy as np
import torch

SOURCE = "dc37e389bc81a6c7dd2c31999c2ffd7858a853af"
LOADER = "4c7817cedaac619546280c3c84e5775ba89989d916d5261e10b9a93d4da7f6fe"
PARENT = "c38beac2bca27ed08b3925b757b793e404afa353f282a90e049b9376dd843569"
PARENT_RUN = "3e20dc44870e49aabecea361c84da76c"
TURNS = "3f47fdc53c4a1f4c8c0901446d276734e08655e37e00bde62cb4dec40b02aeae"
DRIVER = "/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/specialists/answers-data-20261225/select_s5_no_robots.py"
BATCH = 8
UPDATES = 16
LR = 0.00016


def runtime():
    """Use the original S5 loader and its corresponding L1 training implementation."""
    source = subprocess.check_output(["ssh", "-oBatchMode=yes", "-oConnectTimeout=5", "-n", "studio",
        "git", "-C", "/Volumes/sNVM/workspaces/Tensor64/repo", "show",
        SOURCE + ":trainer_longrun_qk/pkg-launch/experiments/stream_klm.py"])
    if subprocess.check_output(["zhash", "-"], input=source).decode().split()[0] != LOADER:
        raise ValueError("Native loader does not match the selected revision")
    runner = ModuleType("stream_klm")
    exec(compile(source, "stream_klm.py", "exec"), vars(runner))
    return runner


def trainer(runner):
    pins = {"data": "df239377120690add3dbb380d48d59b352f9000f841c7c18a476d9212203698f",
            "qat": "9c78f349185b3e6ab1022a846c5ff5c24436dae1246506a777e2f9256d565a3c",
            "train": "b824a9effc80b0b9e265a9e925dd50963ce7bd930d7a2bc2992f32b7a57c7946"}
    for name, sha in pins.items():
        module = runner.module("l1." + name, "work/trainer_core/l1/" + name + ".py", sha)
    if module.optimizer_name() != "muon" or module.RF.ENGRAM_HOST:
        raise ValueError("Expected native S5 Muon and a device-resident lexical table")
    return module


def encode(rows, tokenizer):
    """Pack independent 128-position rows. Only answer tokens and EOS are targets."""
    planes = np.zeros((len(rows), 5, 128), dtype=np.int16)
    planes[:, 2] = -1
    for row, (x, y, segment, pos, mask) in zip(rows, planes, strict=True):
        prompt, reply = row["prompt"], row["reply"]
        if (not prompt.startswith("Question: ") or not prompt.endswith("\nAnswer:")
                or not reply.startswith(" ") or not reply.strip()
                or len(reply.splitlines()) != 1 or reply != reply.rstrip()):
            raise ValueError("Expected a single-turn answer")
        prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
        ids = tokenizer.encode(prompt + reply, add_special_tokens=False).ids
        p, n = len(prefix), len(ids)
        if (not p or ids[:p] != prefix or not 1 <= n - p <= 63 or n + 1 > 128
                or any(t < 3 or t >= 4100 for t in ids)
                or tokenizer.decode(ids, skip_special_tokens=False) != prompt + reply):
            raise ValueError("Invalid KLM turn boundary, length or content")
        x[:n] = ids
        y[:n] = ids[1:] + [2]
        segment[:n] = 0
        pos[:n] = np.arange(n)
        mask[p-1:n] = 1
    return planes


def turns(runner, tokenizer):
    raw = subprocess.check_output(["ssh", "-oBatchMode=yes", "-oConnectTimeout=5", "-n", "studio",
                                   "python3", "-B", DRIVER, "emit"])
    rows = [json.loads(line) for line in runner.verify(raw, TURNS).splitlines()]
    if len(rows) != UPDATES * BATCH or len({r["prompt"] for r in rows}) != len(rows):
        raise ValueError("Expected 128 distinct questions in fixed order")
    data = encode(rows, tokenizer)
    if int(data[:, 4].sum()) != 5304:
        raise ValueError("Unexpected reply target count")
    return data


def synthetic():
    """Two full batches at maximum shape to include the optimizer's steady-state buffers."""
    data = np.zeros((BATCH * 2, 5, 128), dtype=np.int16)
    x, y, segment, pos, mask = data.transpose(1, 0, 2)
    x[:, :127] = np.random.default_rng(181218).integers(3, 4100, size=(len(data), 127))
    y[:, :126] = x[:, 1:127]
    y[:, 126] = 2
    segment[:, 127] = -1
    pos[:, :127] = np.arange(127)
    mask[:, 63:127] = 1
    return data


def fit(net, train, data, device):
    net.train()
    table = net.engram.rows.weight.requires_grad_(False)
    before = table._version
    dense, sparse, params = train.optimizers(net)
    del sparse  # The stored rows remain live inputs but receive no gradient or state updates.
    if any(p is table for g in dense.param_groups for p in g["params"]):
        raise ValueError("Stored rows must be separate from the dense optimizer")
    steps = []
    for start in range(0, len(data), BATCH):
        batch = data[start:start+BATCH]
        row = train.train_step(net, dense, None, params, batch, BATCH, len(steps)+1, device, lr=LR)
        if row["grad_norm"] <= 0 or row["valid_targets"] != int(batch[:, 4].sum()):
            raise ValueError("Missing answer gradient or bad target accounting")
        steps.append(row)
    net.zero_grad(set_to_none=True)
    net.eval()
    if table._version != before:
        raise ValueError("Stored rows changed")
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "treatment"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    check = args.mode == "preflight"
    if any((args.out / f"{file}.json").exists() for file in ("preflight", "receipt", "broad64")):
        parser.error("Existing results in output directory")
    torch.manual_seed(181218)
    runner = runtime()
    net, tok, vocab, native, model, state, _ = runner.load_checkpoint("s5-lex32", 8192, PARENT, "cuda")
    train = trainer(runner)
    data = synthetic() if check else turns(runner, tok)
    device = torch.device("cuda")
    net.to(device)
    torch.cuda.synchronize()
    start = time.monotonic()
    steps = fit(net, train, data, device)
    torch.cuda.synchronize()
    meta = dict(parent_export_sha256=PARENT, parent_run_id=state["run_id"], parent_step=8192,
                parent_mlflow_run_id=PARENT_RUN, step=len(steps), tokenizer_sha256=runner.TOKENIZER_SHA,
                precision="bf16", study="s5.english.short128", mode=args.mode,
                manifest_sha256=None if check else TURNS, scope="internal study only, no export")
    facts = dict(fit_seconds=time.monotonic()-start, peak_allocated=torch.cuda.max_memory_allocated(),
                 peak_reserved=torch.cuda.max_memory_reserved(), device=torch.cuda.get_device_name(),
                 rows=len(data), batch=BATCH, targets=int(data[:, 4].sum()), eos_targets=len(data),
                 optimizer="Muon+AdamW", lr=LR, lexical_rows_frozen=True, steps=steps)
    runner.save(args.out, "preflight" if check else "receipt", meta, facts)
    print(args.mode, facts["peak_allocated"], len(steps), facts["targets"], flush=True)
    if check:
        return
    # Evaluation enters only after the last update and receives no grade anchors.
    lm = native.NativeLM(net, tok, context=model.CONTEXT, device="cuda", batch_size=16,
                         vocab=vocab, tokenizer_id="tensor64-" + runner.TOKENIZER_SHA)
    panel = runner.verify(runner.read("studio", runner.BROAD64), runner.BROAD_SHA)
    answers = native.broad_answers(lm, native.broad_requests(panel))
    runner.save(args.out, "broad64", dict(meta, panel_sha256=runner.BROAD_SHA), answers)


if __name__ == "__main__":
    main()
