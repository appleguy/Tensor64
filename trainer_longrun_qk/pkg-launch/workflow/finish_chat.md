# Finished model to chat

Use `finish_chat.smk` to compare the two finished parents, record the selected save and drive the first separate chat pass. Use [chat.smk](chat.md) for the held score after each pass and for pass two.

## Compare the finished saves

On the console-score coordinator, create a study directory with `main/` and `facts/`. In each, place `receipt.json` and `export/model.pt` from its 490,000-step save. Set the existing `N1_ANSWERS` and `N1_PACK_HOME` installation variables. This compares both saves on the same panel and partner questions. `comparison.json` gives the rates and own-minus-swapped percentage points by set, with untaught answers reported separately. It links the reports for reviewing actual answers.

```sh
snakemake -s "$PACKAGE/workflow/finish_chat.smk" --directory "$COMPARE" --cores 1 --config stage=compare
```

Keep main unless review shows better free-answer transfer from facts with everyday answers intact. Review changes in written answers and consider the existing three-phrasing and ordinary-loss evidence separately from the panel's word-hit counts. Put the resulting choice in `choice.json` with `winner` (`main` or `facts`), `exports` (the `main` and `facts` export hashes from `comparison.json`) and `reason`. Run the same command with `stage=select`. Copy its `winner.json` to the training study directory.

## Train the selected parent

Place one `finish.json` alongside `winner.json` in the training study directory.

| Field | Value |
|---|---|
| `parents` | `main` and `facts` mappings with absolute `run` (holds `arm/` and `code/`) and `save` (holds `receipt.json` and `export/model.pt`) paths on the training site |
| `known_home` | Installed scorer directory with `knows.sh` and the two Friday fact files under `friday/` |
| `panel` | Fixed `held/items.json` on the training site |
| `lr` | Positive chat rate |
| `pack` | Settings listed below |

The `pack` fields are absolute paths on the Flux pack host for `python`, `source` (holds the installed `code`, `pylib` and `in/ultra-rows.jsonl`), `candidates` (holds `in` and `out`), `megatron` (installed pylib) and `scratch` (study staging root), plus `rows` (the requested pack budget in 512-token rows) and `general` (a list of approved `general-*.jsonl` basenames). The training node needs batch-mode SSH and SCP to Flux. The rule copies the two score files and the two Friday statement files to a fresh staging directory there, runs the existing CPU packer, then copies the manifest and both training arrays back. The pack manifest records `facts_by_join`, actual token shares and identity exposures. Game labels and answer lists are normalized by the packer. Friday keys join by ID.

Set `N1_TRAIN_PYTHON` as for the chat study. Use one 4090 allocation with `--comment=t64-mlflow:Tensor64-n1-chat` on Slurm installations that use the Tensor64 MLflow task prolog. After the selected save is available and authorized for scoring, run the following command in the allocation.

```sh
snakemake -s "$PACKAGE/workflow/finish_chat.smk" --directory "$STUDY" --cores 1 --config stage=pass1
```

`stage=known` stops after the scoring receipt and `stage=pack` stops after the resolved `study.json`. A successful known score is linked to the selected parent's MLflow run. The first chat pass records its own linked training run and save. Publish and score that save through `chat.smk stage=publish`. If everyday answers hold up, run `chat.smk stage=pass2` in the same training study directory and publish its save the same way. Use the held panel and partners for both. Keep the original parent available for comparison.

Author · Tensor64 training lead · Codex GPT-6 · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a
