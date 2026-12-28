# CPU console pack

Every console test and deployment uses [128 tokens total](../../../SPEC.md#current-product-contract).
The CPU workflow sets `ctx=128` and `T64_CONTEXT=128` for the console pack,
even if the checkpoint trained on 512 positions. The final N1 exporter reads
`config.context` from the quantized pack and requires 128. Other context
sizes are PC only. Keep the original training recipe and scores intact.

Count the fully formatted input with each model's tokenizer. Include BOS
if present, control tokens and any retained turns.
An input of `P` tokens leaves `128 - P` for reasoning, reply and any emitted
stop. A 128-token input leaves no reply slot. Report a budget cutoff
separately from a natural stop. Compare the same complete questions and
distinguish [host evaluation](../experiments/native_lm_eval.md) from physical results.

For throughput, accumulate committed output across independent prompts
with a reset between them. Count displayed reasoning as output. Include
reset and prompt processing time, and exclude prompt tokens from output.

Run this workflow from the study directory with an export `model.pt`, the pinned trainer source that produced it, and saved 128-token web and QA calibration rows. Use an output directory dedicated to this study and checkpoint.

```sh
snakemake --snakefile PATH_TO_PACKAGE/workflow/console_pack.smk \
  --configfile console.yaml --cores 8 --scheduler greedy --dry-run
snakemake --snakefile PATH_TO_PACKAGE/workflow/console_pack.smk \
  --configfile console.yaml --cores 8 --scheduler greedy
```

In this example `console.yaml`, paths are relative to the working directory.

```yaml
checkpoint: model.pt
resolved: resolved.json
model_tree: path/to/pinned/trainer/source
python: path/to/cpu-environment/bin/python
output_dir: console-pack
web:
  path: web.npy
  row_start: 0
qa:
  path: qa.npy
  row_start: 0
```

The default target writes `weights.npz`, resolved `run-meta.json`, mixed `calib.npz`, `gptq_act.t64pack`, and `quant_meta.json`. Add `export_console` to the command to also write `model.npz` and its JSON manifest through the repository's `trainer_core.l1.export_n1` entry point. Set `export_revision` to record the revision running that final export. The W4 pack carries tiled matrices. The final NPZ also includes the trained head gate as W8 codes, scales, and biases when the checkpoint has it.

The model is loaded on CPU in the trainer's Torch reference path. Shape, routing, and Engram settings come from the saved export and optional resolved JSON. A legacy export without saved expert gain needs a resolved JSON with an `env` mapping. For a trained head gate the model settings must include `T64_ATTN_GATE=head` and its `T64_ATTN_GATE_START` value, `fresh` or `graft`. The source tree must support the checkpoint's model. Calibration inputs have shape `[rows, channels, 128]`. The first four channels are token, label, segment and position. Extra channels are ignored.

The default runs 128 rows per source and accumulates the exact selective mix. Web supplies all moments except attention and expert down, which come from QA. Set `calibration: full` to compute both complete archives before applying the same mix. Omit `qa` for web-only full moments in `calib_web.npz`. Defaults are `rows: 128`, `batch: 8`, `threads: 8`, `workers: 8` and `hblend: 1`. Set `hblend: 0` for the earlier unblended scale objective. Use Snakemake's `--notemp` to keep the paired intermediate archives for comparison.

File digests use `zhash` on PATH. To compare two packs at different paths, compare the JSON header and tensor payload separately. The header embeds `source.run_meta` and `source.checkpoint_file`, so relocating either changes the pack digest. Calibration metadata also records runtime paths and environment settings.

## Dependencies

Use the shared Snakemake coordinator and the console CPU Python environment. The package was checked with Snakemake 9.16.3 and Python 3.13.18, NumPy 2.5.5 and PyTorch 2.14.1. The configured `python` defaults to the coordinator's interpreter. Install any additional imports required by the pinned trainer tree in that environment.

The greedy scheduler runs this local DAG without an integer-programming solver. Use it on arm64 macOS if the coordinator's default solver ships an incompatible executable.

The workflow follows Snakemake rule dependencies and uses PyTorch CPU checkpoint loading. The console pack retains the project's existing activation-weighted W4 layout and GPTQ rounding. [Snakemake rules](https://snakemake.readthedocs.io/en/v9.16.3/snakefiles/rules.html) · [PyTorch checkpoint loading](https://docs.pytorch.org/docs/2.14/generated/torch.load.html) · [GPTQ](https://arxiv.org/abs/2210.17323)

Author · Codex GPT-6 · thread 01a2ae8b-fc0b-7262-86ba-2709ce22ba3e
