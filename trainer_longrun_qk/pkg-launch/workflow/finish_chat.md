# Finished model to chat

Keep the 40-piece host reply comparison separate from the
[console comparison](console_pack.md). Every console test and deployment
has 128 tokens total for prompt and generation. Other windows are PC only.

Use `finish_chat.smk` to compare the two finished parents, record the selected save and drive the first separate chat pass. Use [chat.smk](chat.md) for the held score after each pass and for pass two.

## Compare the finished saves

On the console-score coordinator, create a study directory with `main/` and `facts/`. In each, place `receipt.json` and `export/model.pt` from its 490,000-step save. Set the existing `N1_ANSWERS` and `N1_PACK_HOME` installation variables. This compares both saves on the same held panel and partner questions and the fixed 98 everyday questions. `comparison.json` gives the rates and own-minus-swapped percentage points by held set and includes the everyday results and reply paths from `answers.sh`. Matching linked console scores are reused.

```sh
snakemake -s "$PACKAGE/workflow/finish_chat.smk" --directory "$COMPARE" --cores 1 --config stage=compare
```

Keep main unless review shows better free-answer transfer from facts with everyday answers intact. Compare hits and self-ending 40-piece replies on the same everyday questions and inspect wrong bare names. Consider the three-phrasing and ordinary-loss evidence alongside the panel's word-hit counts. Put the resulting choice in `choice.json` with `winner` (`main` or `facts`), `exports` (the `main` and `facts` export hashes from `comparison.json`) and `reason`. Run the same command with `stage=select`. Copy its `winner.json` to the training study directory.

## Train the selected parent

Place one `finish.json` alongside `winner.json` in the training study directory.

| Field | Value |
|---|---|
| `parents` | `main` and `facts` mappings with absolute `run` (holds `arm/` and `code/`) and `save` (holds `receipt.json` and `export/model.pt`) paths on the training site, plus optional integer `expected_step` (defaults to 490000) |
| `known_home` | Installed scorer directory with `knows.sh` and the two Friday fact files under `friday/` |
| `panel` | Fixed `held/items.json` on the training site |
| `lr` | Positive chat rate |
| `pack` | Settings listed below |

For earlier checkpoints, use a separate comparison and study from the scheduled finish. In the comparison directory put the same `parents.<label>.expected_step` values in `finish.json`; only the training site needs the `run` and `save` paths. Reference the existing exports and receipts in place. Run the same compare and select commands. Here `main` and `facts` are labels for the two parent slots. Review their linked fixed held and everyday evidence before recording the choice. The selected step, training run ID, export hash and linked MLflow ID carry into the handoff. Pass one starts from the selected weights with a fresh optimizer and chat cursor zero. The positive rate in `finish.json` is constant across both chat passes; pass two resumes the first chat save.

The `pack` fields are absolute paths on the Flux pack host for `python`, `source` (holds the installed `code`, `pylib` and `in/ultra-rows.jsonl`), `candidates` (holds `in` and `out`), `megatron` (installed pylib) and `scratch` (under `N1_SHARED_ROOT`), plus `rows` (the requested pack budget in 512-token rows) and `general` (a list of approved `general-*.jsonl` basenames). The training node uses batch-mode SSH to run the CPU packer on Flux. It reads the scores and Friday statements on the shared mount and links the resulting pack into the study. The pack manifest records `facts_by_join`, actual token shares and identity exposures. Game labels and answer lists are normalized by the packer. Friday keys join by ID.

For a new study with a receipt-aware packer, set `pack.source_receipts` to a list of `{"label": "human chat", "kind": "producer_manifest", "path": "/path/visible/on/flux/manifest.json"}` entries. Labels must match the packer's input labels. Use an empty list when no producer receipt is available. This setting also passes `known.json` when its resolved path is on the shared mount. Leave the setting absent for older packers. New chat runs record receipt identities under the MLflow training input. A producer reference matches input content digests. A known-fact reference matches the ordered input paths in the scoring receipt and includes the digest of that receipt.

Set `N1_TRAIN_PYTHON` as for the chat study. Use one 4090 allocation with `--comment=t64-mlflow:Tensor64-n1-chat` on Slurm installations that use the Tensor64 MLflow task prolog. After the selected save is available and authorized for scoring, run the following command in the allocation.

```sh
snakemake -s "$PACKAGE/workflow/finish_chat.smk" --directory "$STUDY" --cores 1 --config stage=pass1
```

`stage=known` stops after the scoring receipt and `stage=pack` stops after the resolved `study.json`. A successful known score is linked to the selected parent's MLflow run. The first chat pass records its own linked training run and save. `chat.smk stage=publish` records the held score and the fixed everyday score. Compare the everyday results against the selected parent and skip pass two if replies collapse. If they hold up, run `chat.smk stage=pass2` in the same training study directory and publish its save the same way.

Author · Tensor64 training lead · Codex GPT-6 · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a
